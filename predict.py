import argparse
import json
import logging
import os
import sys
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np

from src.data_loader import get_data_loaders
from src.model import HybridAMLNet
from src.utils import set_seed
from torch_geometric.loader import NeighborLoader

logger = logging.getLogger("AML_Predict")

def setup_logger():
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', '%H:%M:%S')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

def get_risk_level(prob):
    if prob >= 0.74:
        return "CRITICAL (Laundering / Ransomware)"
    elif prob >= 0.50:
        return "HIGH (Suspicious Layering)"
    elif prob >= 0.30:
        return "MEDIUM (Compliance Review)"
    else:
        return "LOW (Normal Licit Commerce)"

def resolve_threshold(cli_threshold, metrics_path='outputs/metrics_summary.json'):
    if cli_threshold > 0:
        return cli_threshold
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r') as f:
                return float(json.load(f).get('decision_threshold', 0.74))
        except Exception:
            pass
    return 0.74

def main():
    parser = argparse.ArgumentParser(description="HybridAMLNet V2 — Real-World Bitcoin Transaction Screening Engine")
    parser.add_argument('--checkpoint', type=str, default='outputs/best_model.pt',
                        help="Path to trained HybridAMLNet V2 checkpoint")
    parser.add_argument('--mode', type=str, choices=['test', 'unknown', 'all'], default='test',
                        help="Target transactions: 'test', 'unknown', or 'all'")
    parser.add_argument('--threshold', type=float, default=0.0,
                        help="Decision cutoff probability (0.0 = automatically load calibrated V2 threshold)")
    parser.add_argument('--output_csv', type=str, default='outputs/real_predictions.csv',
                        help="Path to save the generated predictions CSV")
    parser.add_argument('--device', type=str, default='auto',
                        help="Device: auto, cuda, or cpu")
    parser.add_argument('--top_k', type=int, default=15,
                        help="Number of flagged transactions to preview in terminal")
    args = parser.parse_args()

    setup_logger()
    set_seed(42)
    logger.info("Initializing HybridAMLNet V2 Bitcoin Transaction Screening Engine...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    logger.info(f"Execution hardware: {device}")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Trained model checkpoint not found at {args.checkpoint}.")

    threshold = resolve_threshold(args.threshold)
    logger.info(f"Using calibrated decision threshold: {threshold:.4f}")

    logger.info("Loading Elliptic Bitcoin Blockchain Graph and constructing V2 features...")
    _, _, num_local, num_graph, data = get_data_loaders(batch_size=256)

    raw_classes_path = 'data/raw/elliptic_txs_classes.csv'
    if not os.path.exists(raw_classes_path):
        raise FileNotFoundError(f"Raw transaction classes file not found at {raw_classes_path}")

    df_classes = pd.read_csv(raw_classes_path)
    all_tx_ids = df_classes['txId'].values
    raw_classes = df_classes['class'].values

    if args.mode == 'test':
        target_indices = data.test_mask.nonzero(as_tuple=True)[0]
        logger.info(f"Mode 'test': Screening {len(target_indices):,} held-out future Bitcoin transactions...")
    elif args.mode == 'unknown':
        unknown_mask = torch.tensor(raw_classes == 'unknown', dtype=torch.bool)
        target_indices = unknown_mask.nonzero(as_tuple=True)[0]
        logger.info(f"Mode 'unknown': Screening {len(target_indices):,} unlabeled real Bitcoin transactions...")
    else:
        target_indices = torch.arange(data.num_nodes)
        logger.info(f"Mode 'all': Screening all {len(target_indices):,} Bitcoin transactions...")

    inference_loader = NeighborLoader(
        data,
        num_neighbors=[15, 10],
        batch_size=512,
        input_nodes=target_indices,
        shuffle=False
    )

    logger.info("Loading trained HybridAMLNet V2 weights from checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    gnn_type = checkpoint.get('gnn_type', 'GATv2')
    model = HybridAMLNet(num_local=num_local, num_graph=num_graph, gnn_type=gnn_type).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    logger.info("Running multi-perspective graph-tabular inference...")
    all_probs, all_preds = [], []

    with torch.no_grad():
        for batch in inference_loader:
            batch = batch.to(device)
            edge_attr = getattr(batch, 'edge_attr', None)
            logits, _ = model(batch.x, batch.edge_index, batch.batch_size, edge_attr=edge_attr)
            probs = F.softmax(logits, dim=-1)[:, 1]
            preds = (probs >= threshold).long()
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    target_idx_np = target_indices.cpu().numpy()

    records = []
    for i, node_idx in enumerate(target_idx_np):
        tx_id = int(all_tx_ids[node_idx])
        raw_cls = raw_classes[node_idx]
        prob = float(all_probs[i])
        pred_label = int(all_preds[i])

        if raw_cls == '1':
            ground_truth = "Illicit (Fraud)"
        elif raw_cls == '2':
            ground_truth = "Licit (Normal)"
        else:
            ground_truth = "Unknown (Unlabeled)"

        pred_text = "ILLICIT [FLAGGED]" if pred_label == 1 else "LICIT [CLEARED]"
        risk = get_risk_level(prob)

        if raw_cls == '1' and pred_label == 1:
            audit = "DETECTED_FRAUD (True Positive)"
        elif raw_cls == '2' and pred_label == 0:
            audit = "CLEARED_NORMAL (True Negative)"
        elif raw_cls == '2' and pred_label == 1:
            audit = "FALSE_ALARM (False Positive)"
        elif raw_cls == '1' and pred_label == 0:
            audit = "MISSED_FRAUD (False Negative)"
        else:
            audit = "ZERO_DAY_DISCOVERY" if pred_label == 1 else "BENIGN_UNCERTAIN"

        records.append({
            "Transaction_ID": tx_id,
            "Node_Index": int(node_idx),
            "Fraud_Probability": round(prob, 4),
            "Prediction": pred_text,
            "Risk_Level": risk,
            "Ground_Truth": ground_truth,
            "Audit_Status": audit
        })

    df_results = pd.DataFrame(records)
    os.makedirs(os.path.dirname(args.output_csv) if os.path.dirname(args.output_csv) else '.', exist_ok=True)
    df_results.to_csv(args.output_csv, index=False)
    logger.info(f"Saved complete prediction records to: {args.output_csv}")

    total_screened = len(df_results)
    flagged_illicit = len(df_results[df_results['Prediction'] == "ILLICIT [FLAGGED]"])
    cleared_licit = total_screened - flagged_illicit

    print("\n" + "="*85)
    print("         HYBRIDAMLNET V2 — BITCOIN TRANSACTION INFERENCE AUDIT SUMMARY")
    print("="*85)
    print(f" Total Real Transactions Screened    : {total_screened:,}")
    print(f" Flagged as Suspicious / Illicit    : {flagged_illicit:,} ({(flagged_illicit/total_screened)*100:.2f}%)")
    print(f" Cleared as Normal Commercial Licit : {cleared_licit:,} ({(cleared_licit/total_screened)*100:.2f}%)")
    print(f" Calibrated Cutoff Probability       : {threshold:.4f}")
    print("="*85)

    df_flagged = df_results.sort_values(by="Fraud_Probability", ascending=False).head(args.top_k)
    print(f"\nTOP {args.top_k} HIGHEST-CONFIDENCE ILLICIT TRANSACTIONS IDENTIFIED BY MODEL:")
    print("-" * 110)
    print(f"{'TxID (Bitcoin)':<16} | {'Fraud Prob':<10} | {'Prediction':<18} | {'Risk Level':<32} | {'Ground Truth':<18}")
    print("-" * 110)
    for _, row in df_flagged.iterrows():
        print(f"{row['Transaction_ID']:<16} | {row['Fraud_Probability']*100:>6.2f}%   | {row['Prediction']:<18} | {row['Risk_Level']:<32} | {row['Ground_Truth']:<18}")
    print("-" * 110)

if __name__ == '__main__':
    main()
