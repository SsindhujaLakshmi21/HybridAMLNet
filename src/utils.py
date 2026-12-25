import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_curve, auc, roc_auc_score, accuracy_score

logger = logging.getLogger(__name__)

def set_seed(seed=42):
    """Fixes random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        """
        Focal Loss for multiclass classification.
        alpha: balance factor for class 1 (illicit). class 0 (licit) balance is 1 - alpha.
        gamma: focusing parameter to down-weight easy examples.
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=-1)
        p_t = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        logp_t = F.log_softmax(logits, dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        loss = -alpha_t * ((1.0 - p_t) ** self.gamma) * logp_t
        return loss.mean()

class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight=10.0):
        """Weighted Binary Cross Entropy Loss using BCEWithLogitsLoss."""
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        y_one_hot = F.one_hot(targets, num_classes=2).float()
        weight_tensor = torch.tensor([1.0, self.pos_weight], device=logits.device)
        loss = F.binary_cross_entropy_with_logits(logits, y_one_hot, pos_weight=weight_tensor)
        return loss

def compute_metrics(y_true, y_pred, y_prob):
    """
    Computes standard binary and multi-class classification metrics:
    Accuracy, Macro F1, Minority (Illicit) F1, Precision, Recall, PR-AUC, and ROC-AUC.
    """
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_minority = f1_score(y_true, y_pred, average='binary', pos_label=1, zero_division=0)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

    p, r, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r, p)

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc_auc = 0.0

    return {
        'accuracy': float(accuracy),
        'f1_macro': float(f1_macro),
        'f1_minority': float(f1_minority),
        'precision': float(precision),
        'recall': float(recall),
        'pr_auc': float(pr_auc),
        'roc_auc': float(roc_auc)
    }

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    logger.info("Running utils.py smoke test...")
    set_seed(42)
    logits = torch.tensor([[2.0, -1.0], [-2.0, 3.0]], dtype=torch.float)
    targets = torch.tensor([0, 1], dtype=torch.long)
    assert FocalLoss()(logits, targets).item() > 0
    assert WeightedBCELoss()(logits, targets).item() > 0
    metrics = compute_metrics(
        np.array([0, 1, 0, 1, 1, 0]),
        np.array([0, 1, 0, 0, 1, 1]),
        np.array([0.1, 0.9, 0.2, 0.3, 0.85, 0.7])
    )
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
    logger.info("utils.py smoke test passed successfully!")
