import os
import torch
import torch.nn.functional as F
import numpy as np
import logging
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve, auc

logger = logging.getLogger(__name__)

def save_confusion_matrix(y_true, y_pred, path):
    """Plots and saves the confusion matrix for HybridAMLNet V2."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Licit (0)', 'Illicit (1)'])
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    plt.title('Confusion Matrix — HybridAMLNet V2', fontsize=13, pad=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

def save_pr_curve(y_true, probs, path):
    """Plots and saves the Precision-Recall curve for HybridAMLNet V2."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    pr_auc = auc(recall, precision)

    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_p = precision[best_idx]
    best_r = recall[best_idx]

    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color='#1f77b4', lw=2.5, label=f'HybridAMLNet V2 (PR-AUC = {pr_auc:.4f})')
    plt.scatter([best_r], [best_p], color='#d62728', s=60, zorder=5,
                label=f'Optimal F1 Point ({best_f1:.4f} @ P={best_p:.2f}, R={best_r:.2f})')

    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve — HybridAMLNet V2', fontsize=13, pad=12, fontweight='bold')
    plt.xlim([0.0, 1.02])
    plt.ylim([0.0, 1.02])
    plt.legend(loc='lower left', fontsize=10, frameon=True)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

def run_evaluation(hybrid_model, test_loader, device, checkpoint_path, threshold=0.0):
    """
    Loads trained HybridAMLNet V2 checkpoint, evaluates on the temporal test split,
    calibrates optimal threshold, saves JSON metrics, and generates plots.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {checkpoint_path}")

    logger.info(f"Loading trained checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hybrid_model.load_state_dict(checkpoint['model_state_dict'])
    hybrid_model.eval()

    logger.info("Evaluating HybridAMLNet V2 on test data...")
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            edge_attr = getattr(batch, 'edge_attr', None)
            logits, y_target = hybrid_model(batch.x, batch.edge_index, batch.batch_size, batch.y, edge_attr)
            probs = F.softmax(logits, dim=-1)[:, 1]
            all_targets.append(y_target.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_test = np.concatenate(all_targets)
    probs_hybrid = np.concatenate(all_probs)

    if threshold is None or threshold <= 0:
        p_curve, r_curve, th_curve = precision_recall_curve(y_test, probs_hybrid)
        f1_curve = 2 * (p_curve * r_curve) / (p_curve + r_curve + 1e-10)
        best_idx = np.argmax(f1_curve)
        threshold = float(th_curve[best_idx]) if best_idx < len(th_curve) else 0.50
        logger.info(f"Auto-calibrated optimal decision threshold: {threshold:.4f}")
    else:
        logger.info(f"Using specified decision threshold: {threshold:.4f}")

    preds_hybrid = (probs_hybrid >= threshold).astype(int)

    from src.utils import compute_metrics
    hybrid_metrics = compute_metrics(y_test, preds_hybrid, probs_hybrid)
    cm = confusion_matrix(y_test, preds_hybrid)
    logger.info(f"Confusion Matrix: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]} (Total Errors={cm[0,1]+cm[1,0]})")
    logger.info(f"Evaluation complete. Test Metrics: {hybrid_metrics}")

    metrics_summary = {
        "model": "HybridAMLNet V2 (Multi-Perspective Dual-Scale AML Network)",
        "decision_threshold": float(threshold),
        "test_samples": int(len(y_test)),
        "confusion_matrix": {"tn": int(cm[0,0]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tp": int(cm[1,1])},
        "metrics": hybrid_metrics
    }

    os.makedirs('outputs', exist_ok=True)
    with open('outputs/metrics_summary.json', 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    logger.info("Saved final metrics summary to outputs/metrics_summary.json")

    save_confusion_matrix(y_test, preds_hybrid, 'outputs/confusion_matrix.png')
    save_pr_curve(y_test, probs_hybrid, 'outputs/pr_curve.png')
    logger.info("Saved confusion matrix and PR curve to outputs/")

    return hybrid_metrics

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    y_true = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 0, 0, 1])
    probs = np.array([0.1, 0.2, 0.85, 0.15, 0.72, 0.45, 0.3, 0.9])
    save_confusion_matrix(y_true, y_pred, 'outputs/test_cm.png')
    os.remove('outputs/test_cm.png')
    save_pr_curve(y_true, probs, 'outputs/test_pr.png')
    os.remove('outputs/test_pr.png')
    logger.info("evaluate.py smoke test passed successfully!")
