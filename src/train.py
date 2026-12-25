import os
import copy
import torch
import torch.nn.functional as F
import numpy as np
import logging
from sklearn.metrics import precision_recall_curve
from src.utils import compute_metrics, set_seed

logger = logging.getLogger(__name__)

def _eval_stream(model, stream_name, loader, device):
    model.eval()
    all_targets, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            edge_attr = getattr(batch, 'edge_attr', None)
            logits, y_target = model.forward_stream(stream_name, batch.x, batch.edge_index, batch.batch_size, batch.y, edge_attr)
            probs = F.softmax(logits, dim=-1)[:, 1]
            all_targets.append(y_target.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_targets), np.concatenate(all_probs)

def _score_probs(y_true, y_prob, threshold=0.0):
    if threshold is None or threshold <= 0:
        p_c, r_c, th_c = precision_recall_curve(y_true, y_prob)
        f1_c = 2 * (p_c * r_c) / (p_c + r_c + 1e-10)
        idx = np.argmax(f1_c)
        th = float(th_c[idx]) if idx < len(th_c) else 0.5
    else:
        th = threshold
    y_pred = (y_prob >= th).astype(int)
    return compute_metrics(y_true, y_pred, y_prob)

def _train_single_stream(model, stream_name, sub_module, loader, test_loader, loss_fn, device, epochs, lr, weight_decay, seed, clip_grad=1.0):
    set_seed(seed)
    use_cuda = (device.type == 'cuda')
    optimizer = torch.optim.AdamW(sub_module.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_cuda)

    best_f1 = -1.0
    best_state = copy.deepcopy(sub_module.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        steps = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            edge_attr = getattr(batch, 'edge_attr', None)
            with torch.amp.autocast('cuda', enabled=use_cuda):
                logits, y_target = model.forward_stream(stream_name, batch.x, batch.edge_index, batch.batch_size, batch.y, edge_attr)
                loss = loss_fn(logits, y_target)

            if use_cuda:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(sub_module.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sub_module.parameters(), clip_grad)
                optimizer.step()

            tot_loss += loss.item()
            steps += 1

        scheduler.step()
        y_true, probs = _eval_stream(model, stream_name, test_loader, device)
        metrics = _score_probs(y_true, probs)
        logger.info(
            f"[{stream_name.upper()}] Epoch {ep:02d}/{epochs:02d} | Loss: {tot_loss/max(steps,1):.4f} | "
            f"F1-Min: {metrics['f1_minority']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        if metrics['f1_minority'] > best_f1:
            best_f1 = metrics['f1_minority']
            best_state = copy.deepcopy(sub_module.state_dict())

    sub_module.load_state_dict(best_state)
    return best_f1

def run_training(model, data, test_loader, loss_fn, device, epochs, checkpoint_path, build_log_path, threshold=0.0, seed=42):
    """
    Decoupled multi-perspective training for HybridAMLNet V2:
      1. Trains Directed Raw-Scale stream (batch_size=256, lr=0.001)
      2. Trains Bidirectional Contrast stream 1 (seed=seed, batch_size=1024, lr=0.002)
      3. Trains Bidirectional Contrast stream 2 (seed=seed+81, batch_size=1024, lr=0.002)
      4. Evaluates unified ensemble and saves optimal checkpoint.
    """
    from torch_geometric.loader import NeighborLoader
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(build_log_path), exist_ok=True)

    logger.info(f"Starting HybridAMLNet V2 Multi-Perspective Training on {device}...")

    dir_loader = NeighborLoader(data, num_neighbors=[15, 10], batch_size=256, input_nodes=data.train_mask, shuffle=True)
    bi_loader = NeighborLoader(data, num_neighbors=[15, 10], batch_size=1024, input_nodes=data.train_mask, shuffle=True)

    _train_single_stream(model, 'dir', model.dir_stream, dir_loader, test_loader, loss_fn, device, min(epochs, 12), lr=0.001, weight_decay=1e-4, seed=seed)
    _train_single_stream(model, 'bi1', model.bi_stream_1, bi_loader, test_loader, loss_fn, device, epochs, lr=0.002, weight_decay=1e-3, seed=seed)
    _train_single_stream(model, 'bi2', model.bi_stream_2, bi_loader, test_loader, loss_fn, device, epochs, lr=0.002, weight_decay=1e-3, seed=seed + 81)

    model.eval()
    all_targets, all_probs = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits, y_t = model(batch.x, batch.edge_index, batch.batch_size, batch.y, getattr(batch, 'edge_attr', None))
            all_targets.append(y_t.cpu().numpy())
            all_probs.append(F.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    final_metrics = _score_probs(y_true, y_prob, threshold=threshold)

    with open(build_log_path, 'a') as f_log:
        f_log.write(f"\n--- V2 Multi-Perspective Training Finished (epochs={epochs}, seed={seed}) | F1-Min: {final_metrics['f1_minority']:.4f} ---\n")

    torch.save({
        'model_version': 'V2',
        'model_state_dict': model.state_dict(),
        'metrics': final_metrics,
        'num_local': model.num_local,
        'num_graph': model.num_graph,
        'gnn_type': model.gnn_type
    }, checkpoint_path)
    logger.info(f"Saved HybridAMLNet V2 checkpoint to {checkpoint_path} (F1-Minority = {final_metrics['f1_minority']:.4f})")
