import os
import torch
import logging
from torch_geometric.datasets import EllipticBitcoinDataset
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import degree

logger = logging.getLogger(__name__)

def enrich_graph_features(data):
    """
    Constructs leakage-free V2 Dual-Perspective graph features and bidirectional edge attributes:
    - x_raw (165): Original z-scored Elliptic features (for Directed Raw-Scale Stream)
    - x_norm (165): Hyperbolic sine compressed features to tame extreme tail outliers
    - deg (2): log1p(in_degree), log1p(out_degree)
    - in_diff (94), out_diff (94): Temporally invariant 1-hop local anomaly contrasts
    - edge_index / edge_attr: Bidirectional edges with [1,0] incoming and [0,1] outgoing flow tags
    """
    data_v2 = data.clone()
    x_raw = data_v2.x
    x_norm = torch.asinh(x_raw)
    src, dst = data_v2.edge_index

    deg_in = degree(dst, num_nodes=data_v2.num_nodes, dtype=torch.float)
    deg_out = degree(src, num_nodes=data_v2.num_nodes, dtype=torch.float)
    in_deg = torch.log1p(deg_in).unsqueeze(1)
    out_deg = torch.log1p(deg_out).unsqueeze(1)

    x_loc = x_norm[:, :94]
    in_sum = torch.zeros_like(x_loc)
    in_sum.index_add_(0, dst, x_loc[src])
    in_mean = in_sum / deg_in.clamp(min=1.0).unsqueeze(1)

    out_sum = torch.zeros_like(x_loc)
    out_sum.index_add_(0, src, x_loc[dst])
    out_mean = out_sum / deg_out.clamp(min=1.0).unsqueeze(1)

    in_diff = x_loc - in_mean
    out_diff = x_loc - out_mean

    # Pack [x_raw (165), x_norm (165), in_deg (1), out_deg (1), in_diff (94), out_diff (94)] -> 520
    data_v2.x = torch.cat([x_raw, x_norm, in_deg, out_deg, in_diff, out_diff], dim=1)

    num_edges = src.size(0)
    rev_edge_index = torch.stack([dst, src], dim=0)
    data_v2.edge_index = torch.cat([data_v2.edge_index, rev_edge_index], dim=1)
    fwd_attr = torch.tensor([[1.0, 0.0]], dtype=torch.float).repeat(num_edges, 1)
    rev_attr = torch.tensor([[0.0, 1.0]], dtype=torch.float).repeat(num_edges, 1)
    data_v2.edge_attr = torch.cat([fwd_attr, rev_attr], dim=0)

    return data_v2

def get_feature_split(total_features):
    """Returns local tabular dimension (94) and relational/enriched dimension."""
    num_local = 94 if total_features >= 165 else round(94 / 165 * total_features)
    num_graph = total_features - num_local
    return num_local, num_graph

def get_data_loaders(root_dir='data', batch_size=256, num_neighbors=None):
    """
    Loads EllipticBitcoinDataset, builds V2 dual-perspective graph features,
    and returns temporal train/test NeighborLoaders.
    """
    if num_neighbors is None:
        num_neighbors = [15, 10]

    try:
        os.makedirs(root_dir, exist_ok=True)
        dataset = EllipticBitcoinDataset(root=root_dir)
        raw_data = dataset[0]
    except Exception as e:
        logger.error(f"Failed to load or download EllipticBitcoinDataset: {e}")
        raise e

    data = enrich_graph_features(raw_data)
    num_local, num_graph = get_feature_split(data.x.shape[1])

    train_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        input_nodes=data.train_mask,
        shuffle=True
    )

    test_loader = NeighborLoader(
        data,
        num_neighbors=[15, 10],
        batch_size=512,
        input_nodes=data.test_mask,
        shuffle=False
    )

    return train_loader, test_loader, num_local, num_graph, data

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    logger.info("Running V2 data_loader.py smoke test...")
    train_loader, test_loader, num_local, num_graph, data = get_data_loaders(root_dir='data')
    logger.info(f"Loaded V2 graph: nodes={data.num_nodes}, bidirectional_edges={data.num_edges}, x={data.x.shape}")
    for batch in train_loader:
        logger.info(f"Batch: x={batch.x.shape}, edge_index={batch.edge_index.shape}, edge_attr={batch.edge_attr.shape}")
        target_labels = batch.y[:batch.batch_size]
        assert (target_labels == 2).sum().item() == 0, "Unknown nodes found in training targets!"
        break
    logger.info("data_loader.py smoke test passed successfully!")
