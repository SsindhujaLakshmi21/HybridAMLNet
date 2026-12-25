import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from torch_geometric.nn import SAGEConv, GATv2Conv

logger = logging.getLogger(__name__)


def apply_graph_smote(e_fused_target, y_target, oversample_factor=2):
    """
    Multi-sample inline Graph-SMOTE on minority target node embeddings
    with random convex interpolation and Gaussian jitter.
    """
    minority_indices = (y_target == 1).nonzero(as_tuple=True)[0]
    num_minority = len(minority_indices)
    if num_minority < 2 or oversample_factor <= 0:
        return e_fused_target, y_target

    minority_embeddings = e_fused_target[minority_indices]
    dist_matrix = torch.cdist(minority_embeddings, minority_embeddings, p=2)
    dist_matrix.fill_diagonal_(float('inf'))
    nn_indices_in_minority = torch.argmin(dist_matrix, dim=1)
    nn_indices = minority_indices[nn_indices_in_minority]

    syn_list = []
    for _ in range(oversample_factor):
        lambdas = torch.rand(num_minority, 1, device=e_fused_target.device) * 0.8 + 0.1
        noise = torch.randn_like(minority_embeddings) * 0.01
        syn = minority_embeddings + lambdas * (e_fused_target[nn_indices] - minority_embeddings) + noise
        syn_list.append(syn)

    all_syn = torch.cat(syn_list, dim=0)
    augmented_embeddings = torch.cat([e_fused_target, all_syn], dim=0)
    synthetic_labels = torch.ones(len(all_syn), dtype=y_target.dtype, device=y_target.device)
    augmented_labels = torch.cat([y_target, synthetic_labels], dim=0)
    return augmented_embeddings, augmented_labels


class DirectedAMLStream(nn.Module):
    """
    Perspective 1: Directed Raw-Scale GATv2 + Tabular Residual Highway.
    Maintains high Recall and ROC-AUC on incoming transaction topology.
    """
    def __init__(self, num_local=94, num_graph=71, gnn_type='GATv2', hidden_dim=128):
        super().__init__()
        self.num_local = num_local
        self.num_graph = num_graph
        self.total_features = num_local + num_graph
        self.gnn_type = gnn_type.upper()

        self.tab_fc1 = nn.Linear(num_local, hidden_dim)
        self.tab_ln1 = nn.LayerNorm(hidden_dim)
        self.tab_fc2 = nn.Linear(hidden_dim, 64)
        self.tab_ln2 = nn.LayerNorm(64)
        self.tab_dropout = nn.Dropout(0.25)

        if self.gnn_type == 'GATV2':
            self.conv1 = GATv2Conv(self.total_features, 64, heads=2, concat=True)
            self.gnn_ln1 = nn.LayerNorm(128)
            self.conv2 = GATv2Conv(128, 64, heads=1, concat=False)
            self.gnn_ln2 = nn.LayerNorm(64)
        else:
            self.conv1 = SAGEConv(self.total_features, hidden_dim)
            self.gnn_ln1 = nn.LayerNorm(hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, 64)
            self.gnn_ln2 = nn.LayerNorm(64)

        self.gnn_dropout = nn.Dropout(0.25)
        self.res_proj = nn.Linear(num_local, 64)
        self.W_f = nn.Linear(128, 64)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 2)
        )

    def forward(self, x, edge_index, batch_size, y=None):
        x_local = x[:, :self.num_local]
        t = F.relu(self.tab_ln1(self.tab_fc1(x_local)))
        t = self.tab_dropout(t)
        e_tab = F.relu(self.tab_ln2(self.tab_fc2(t)))

        g = F.relu(self.gnn_ln1(self.conv1(x, edge_index)))
        g = self.gnn_dropout(g)
        e_graph = F.relu(self.gnn_ln2(self.conv2(g, edge_index)))

        alpha = torch.sigmoid(self.W_f(torch.cat([e_tab, e_graph], dim=-1)))
        e_fused = (alpha * e_tab + (1.0 - alpha) * e_graph) + 0.3 * self.res_proj(x_local)

        e_fused_target = e_fused[:batch_size]
        y_target = y[:batch_size] if y is not None else None
        if self.training and y_target is not None:
            e_fused_target, y_target = apply_graph_smote(e_fused_target, y_target, oversample_factor=2)

        return self.classifier(e_fused_target), y_target


class PeriodicEmbeddings(nn.Module):
    """Learnable Fourier numerical embeddings for sharp tabular decision boundaries."""
    def __init__(self, num_features, n_bins=4, sigma=0.3):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(num_features, n_bins) * sigma)

    def forward(self, x):
        v = 2.0 * math.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        return torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)


class BidirectionalContrastStream(nn.Module):
    """
    Perspective 2: Bidirectional Edge-Aware GATv2 (edge_dim=2) over asinh-normalized
    & structural contrast features + Periodic Numerical Tabular Embeddings + 1-hop Skip.
    Eliminates borderline False Positives (0,1) while capturing downstream dispersion.
    """
    def __init__(self, num_local=94, num_graph=261, hidden_dim=128):
        super().__init__()
        self.num_local = num_local
        self.num_graph = num_graph
        self.total_features = num_local + num_graph

        self.periodic = PeriodicEmbeddings(num_local, n_bins=4, sigma=0.3)
        self.tab_fc1 = nn.Linear(num_local + num_local * 8, hidden_dim)
        self.tab_ln1 = nn.LayerNorm(hidden_dim)
        self.tab_fc2 = nn.Linear(hidden_dim, 64)
        self.tab_ln2 = nn.LayerNorm(64)
        self.tab_drop = nn.Dropout(0.30)

        self.conv1 = GATv2Conv(self.total_features, 64, heads=2, concat=True, edge_dim=2, dropout=0.15)
        self.gnn_ln1 = nn.LayerNorm(128)
        self.conv2 = GATv2Conv(128, 64, heads=1, concat=False, edge_dim=2, dropout=0.15)
        self.gnn_ln2 = nn.LayerNorm(64)
        self.gnn_skip = nn.Linear(128, 64)
        self.gnn_drop = nn.Dropout(0.30)

        self.res_proj = nn.Linear(num_local, 64)
        self.res_drop = nn.Dropout(0.20)
        self.W_f = nn.Linear(128, 64)
        self.fusion_ln = nn.LayerNorm(64)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 2)
        )

    def forward(self, x, edge_index, batch_size, y=None, edge_attr=None):
        g1 = F.gelu(self.gnn_ln1(self.conv1(x, edge_index, edge_attr=edge_attr)))
        g2 = self.gnn_ln2(self.conv2(self.gnn_drop(g1), edge_index, edge_attr=edge_attr))
        e_graph = F.gelu(g2[:batch_size] + self.gnn_skip(g1[:batch_size]))

        x_local = x[:batch_size, :self.num_local]
        t_in = torch.cat([x_local, self.periodic(x_local)], dim=-1)
        t = F.gelu(self.tab_ln1(self.tab_fc1(t_in)))
        e_tab = F.gelu(self.tab_ln2(self.tab_fc2(self.tab_drop(t))))

        alpha = torch.sigmoid(self.W_f(torch.cat([e_tab, e_graph], dim=-1)))
        e_fused = alpha * e_tab + (1.0 - alpha) * e_graph
        e_target = self.fusion_ln(e_fused + 0.30 * self.res_drop(self.res_proj(x_local)))

        y_target = y[:batch_size] if y is not None else None
        if self.training and y_target is not None:
            e_target, y_target = apply_graph_smote(e_target, y_target, oversample_factor=2)

        return self.classifier(e_target), y_target


class HybridAMLNet(nn.Module):
    """
    HybridAMLNet V2 — Multi-Perspective Dual-Scale AML Detection Architecture.
    Unites:
      1. dir_stream: Directed Raw-Scale GATv2 + Tabular Highway (high Recall / ROC-AUC)
      2. bi_stream_1 & bi_stream_2: Diverse Bidirectional Edge-Aware GATv2 + Periodic
         Tabular Contrast streams (high Precision / low False Positives)
    """
    def __init__(self, num_local=94, num_graph=426, gnn_type='GATv2', hidden_dim=128):
        super().__init__()
        self.num_local = num_local
        self.num_graph = num_graph
        self.gnn_type = gnn_type.upper()

        self.dir_stream = DirectedAMLStream(num_local=94, num_graph=71, gnn_type=gnn_type, hidden_dim=hidden_dim)
        self.bi_stream_1 = BidirectionalContrastStream(num_local=94, num_graph=261, hidden_dim=hidden_dim)
        self.bi_stream_2 = BidirectionalContrastStream(num_local=94, num_graph=261, hidden_dim=hidden_dim)

    def _split_inputs(self, x, edge_index, edge_attr):
        if x.shape[1] == 520:
            x_raw = x[:, :165]
            x_bi = x[:, 165:]
        else:
            x_raw = x[:, :165]
            x_bi = x[:, :165]

        if edge_attr is not None:
            fwd_mask = edge_attr[:, 0] > 0.5
            edge_dir = edge_index[:, fwd_mask]
        else:
            edge_dir = edge_index
            edge_attr = torch.tensor([[1.0, 0.0]], device=x.device).repeat(edge_index.size(1), 1)
        return x_raw, x_bi, edge_dir, edge_attr

    def forward_stream(self, stream_name, x, edge_index, batch_size, y=None, edge_attr=None):
        x_raw, x_bi, edge_dir, edge_attr = self._split_inputs(x, edge_index, edge_attr)
        if stream_name == 'dir':
            return self.dir_stream(x_raw, edge_dir, batch_size, y)
        elif stream_name == 'bi1':
            return self.bi_stream_1(x_bi, edge_index, batch_size, y, edge_attr)
        elif stream_name == 'bi2':
            return self.bi_stream_2(x_bi, edge_index, batch_size, y, edge_attr)
        else:
            raise ValueError(f"Unknown stream: {stream_name}")

    def forward(self, x, edge_index, batch_size, y=None, edge_attr=None):
        """
        Unified V2 inference forward pass: blends calibrated probabilities across
        all three architectural perspectives and returns log-probabilities so
        F.softmax(logits, dim=-1) recovers the exact ensemble probability.
        """
        x_raw, x_bi, edge_dir, edge_attr = self._split_inputs(x, edge_index, edge_attr)

        l_dir, y_target = self.dir_stream(x_raw, edge_dir, batch_size, y)
        l_bi1, _ = self.bi_stream_1(x_bi, edge_index, batch_size, y, edge_attr)
        l_bi2, _ = self.bi_stream_2(x_bi, edge_index, batch_size, y, edge_attr)

        p_blend = (
            F.softmax(l_dir, dim=-1) +
            F.softmax(l_bi1, dim=-1) +
            F.softmax(l_bi2, dim=-1)
        ) / 3.0

        log_probs = torch.log(p_blend.clamp(min=1e-7))
        return log_probs, y_target


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    logger.info("Running V2 model.py smoke test...")
    x = torch.randn(20, 520)
    y = torch.randint(0, 2, (20,))
    edge_index = torch.randint(0, 20, (2, 40))
    edge_attr = torch.cat([torch.tensor([[1.0, 0.0]]).repeat(20, 1), torch.tensor([[0.0, 1.0]]).repeat(20, 1)], dim=0)

    model = HybridAMLNet()
    model.train()
    for name in ('dir', 'bi1', 'bi2'):
        logits, yt = model.forward_stream(name, x, edge_index, 8, y, edge_attr)
        logits.sum().backward()
        assert logits.shape[0] == yt.shape[0]

    model.eval()
    with torch.no_grad():
        lp, _ = model(x, edge_index, 8, edge_attr=edge_attr)
        probs = F.softmax(lp, dim=-1)
        assert lp.shape == (8, 2)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)
    logger.info("V2 model.py smoke test passed successfully!")
