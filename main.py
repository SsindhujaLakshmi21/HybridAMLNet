import argparse
import logging
import os
import sys
import torch

from src.data_loader import get_data_loaders
from src.model import HybridAMLNet
from src.utils import FocalLoss, WeightedBCELoss, set_seed
from src.train import run_training
from src.evaluate import run_evaluation

def setup_logger(log_file='outputs/build_log.txt'):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        fh = logging.FileHandler(log_file, mode='a')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger

def main():
    parser = argparse.ArgumentParser(
        description="HybridAMLNet V2 — Production Training & Evaluation Pipeline"
    )
    parser.add_argument('--loss_fn', type=str, choices=['focal', 'bce'], default='focal',
                        help="Loss function: focal (Focal Loss) or bce (Weighted BCE)")
    parser.add_argument('--gnn_layer', type=str, choices=['SAGE', 'GATv2'], default='GATv2',
                        help="GNN layer type for directed backbone: GATv2 or SAGE")
    parser.add_argument('--epochs', type=int, default=15,
                        help="Number of training epochs per bidirectional perspective")
    parser.add_argument('--batch_size', type=int, default=256,
                        help="Batch size for NeighborLoader")
    parser.add_argument('--device', type=str, default='auto',
                        help="Device to use: auto, cuda, or cpu")
    parser.add_argument('--root_dir', type=str, default='data',
                        help="Root directory for dataset")
    parser.add_argument('--focal_alpha', type=float, default=0.75,
                        help="Alpha parameter for Focal Loss (weight on minority illicit class)")
    parser.add_argument('--threshold', type=float, default=0.0,
                        help="Decision probability cutoff (0.0 = auto-calibrated optimal F1 threshold)")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument('--eval_only', action='store_true',
                        help="Skip training and evaluate the existing outputs/best_model.pt checkpoint")
    args = parser.parse_args()

    logger = setup_logger()
    set_seed(args.seed)
    logger.info("Initializing HybridAMLNet V2 Pipeline...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    logger.info(f"Target execution device: {device}")

    logger.info("Loading Elliptic Bitcoin dataset and constructing V2 dual-perspective graph...")
    _, test_loader, num_local, num_graph, data = get_data_loaders(
        root_dir=args.root_dir,
        batch_size=args.batch_size
    )
    logger.info(f"V2 Graph ready: nodes={data.num_nodes:,}, edges={data.num_edges:,}, features={data.x.shape[1]}.")

    model = HybridAMLNet(
        num_local=num_local,
        num_graph=num_graph,
        gnn_type=args.gnn_layer
    ).to(device)

    checkpoint_path = 'outputs/best_model.pt'
    build_log_path = 'outputs/build_log.txt'

    if not args.eval_only:
        loss_fn = FocalLoss(gamma=2.0, alpha=args.focal_alpha) if args.loss_fn == 'focal' else WeightedBCELoss(pos_weight=10.0)
        run_training(
            model=model,
            data=data,
            test_loader=test_loader,
            loss_fn=loss_fn,
            device=device,
            epochs=args.epochs,
            checkpoint_path=checkpoint_path,
            build_log_path=build_log_path,
            threshold=args.threshold,
            seed=args.seed
        )
    else:
        logger.info("Evaluation-only mode enabled: preserving existing outputs/best_model.pt.")

    logger.info("Evaluating optimal checkpoint on temporal test split (time-steps 35–49)...")
    metrics = run_evaluation(
        hybrid_model=model,
        test_loader=test_loader,
        device=device,
        checkpoint_path=checkpoint_path,
        threshold=args.threshold
    )

    logger.info("=== HybridAMLNet V2 Pipeline Completed Successfully! ===")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

if __name__ == '__main__':
    main()
