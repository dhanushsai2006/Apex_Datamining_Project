"""Self-contained GNN encoders in plain PyTorch (no torch-geometric needed).

Three architectures are available - GCN, GAT and GraphSAGE - and all are
trained the *unsupervised* way: a 2-layer encoder produces node embeddings and
is optimised so that the dot product of two connected hashtags is high while
the dot product of a random non-adjacent pair is low (link-prediction /
Graph-Auto-Encoder objective).  The resulting embeddings are then clustered,
which is exactly what Problem Statement 2.2 asks for.
"""

from __future__ import annotations

import math
import random

import warnings

import numpy as np
import torch
from torch import nn

warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")


# --------------------------------------------------------------------------- #
# node features
# --------------------------------------------------------------------------- #
def build_node_features(graph, nodes) -> np.ndarray:
    """Structural + attribute features for each hashtag node.

    Columns: log tweet-count, log degree, log weighted degree, PageRank,
    clustering coefficient, k-core number, average neighbour weight,
    tag length, digit ratio.
    """
    import networkx as nx
    from sklearn.preprocessing import StandardScaler

    pagerank = nx.pagerank(graph, weight="weight") if graph.number_of_edges() else {n: 0.0 for n in nodes}
    clustering = nx.clustering(graph, weight="weight") if graph.number_of_edges() else {n: 0.0 for n in nodes}
    core = nx.core_number(graph) if graph.number_of_edges() else {n: 0 for n in nodes}

    rows = []
    for node in nodes:
        degree = graph.degree(node)
        strength = graph.degree(node, weight="weight")
        label = str(node)
        rows.append(
            [
                math.log1p(graph.nodes[node].get("tweet_count", 0)),
                math.log1p(degree),
                math.log1p(strength),
                pagerank.get(node, 0.0),
                clustering.get(node, 0.0),
                float(core.get(node, 0)),
                strength / degree if degree else 0.0,
                math.log1p(len(label)),
                sum(character.isdigit() for character in label) / max(len(label), 1),
            ]
        )
    features = np.asarray(rows, dtype=np.float32)
    return StandardScaler().fit_transform(features).astype(np.float32)


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #
def _scatter_softmax(values: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    """Softmax of `values` grouped by destination node `index`."""
    maximum = torch.full((size,) + values.shape[1:], float("-inf"), device=values.device)
    maximum = maximum.scatter_reduce(0, index.view(-1, *([1] * (values.dim() - 1))).expand_as(values),
                                     values, reduce="amax", include_self=True)
    maximum = torch.nan_to_num(maximum, neginf=0.0)
    shifted = (values - maximum[index]).exp()
    total = torch.zeros_like(maximum).index_add_(0, index, shifted)
    return shifted / (total[index] + 1e-16)


class GCNLayer(nn.Module):
    """H' = D^-1/2 (A + I) D^-1/2 H W  (Kipf & Welling)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adjacency, edge_index=None):
        return torch.sparse.mm(adjacency, self.linear(x))


class SAGELayer(nn.Module):
    """H' = W1 H + W2 (mean of neighbours)  (Hamilton et al.)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neighbour_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, adjacency, edge_index=None):
        return self.self_linear(x) + self.neighbour_linear(torch.sparse.mm(adjacency, x))


class GATLayer(nn.Module):
    """Multi-head graph attention with sparse edge-wise softmax (Velickovic et al.)."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, concat: bool = True):
        super().__init__()
        self.heads, self.out_dim, self.concat = heads, out_dim, concat
        self.linear = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.attention_src = nn.Parameter(torch.empty(1, heads, out_dim))
        self.attention_dst = nn.Parameter(torch.empty(1, heads, out_dim))
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.xavier_uniform_(self.attention_src)
        nn.init.xavier_uniform_(self.attention_dst)

    def forward(self, x, adjacency, edge_index):
        node_count = x.shape[0]
        hidden = self.linear(x).view(node_count, self.heads, self.out_dim)
        destination, source = edge_index[0], edge_index[1]
        logits = torch.nn.functional.leaky_relu(
            (hidden[source] * self.attention_src).sum(-1) + (hidden[destination] * self.attention_dst).sum(-1),
            negative_slope=0.2,
        )
        alpha = _scatter_softmax(logits, destination, node_count).unsqueeze(-1)
        output = torch.zeros_like(hidden).index_add_(0, destination, alpha * hidden[source])
        return output.reshape(node_count, -1) if self.concat else output.mean(dim=1)


class Encoder(nn.Module):
    """2-layer encoder. Optionally concatenates a trainable node-ID embedding to
    the structural features - on graphs with weak attributes this is what lets
    the model tell two degree-1 hashtags apart (standard GAE practice)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, kind: str,
                 heads: int = 4, node_count: int = 0, id_dim: int = 0):
        super().__init__()
        self.kind = kind
        self.identity = nn.Embedding(node_count, id_dim) if (id_dim and node_count) else None
        if self.identity is not None:
            nn.init.normal_(self.identity.weight, std=0.1)
            in_dim = in_dim + id_dim
        if kind == "gat":
            self.first = GATLayer(in_dim, hidden_dim, heads=heads, concat=True)
            self.second = GATLayer(hidden_dim * heads, out_dim, heads=heads, concat=False)
        else:
            layer = GCNLayer if kind == "gcn" else SAGELayer
            self.first = layer(in_dim, hidden_dim)
            self.second = layer(hidden_dim, out_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, adjacency, edge_index):
        if self.identity is not None:
            x = torch.cat([x, self.identity.weight], dim=1)
        hidden = torch.relu(self.first(x, adjacency, edge_index))
        return self.second(self.dropout(hidden), adjacency, edge_index)


# --------------------------------------------------------------------------- #
# graph tensors
# --------------------------------------------------------------------------- #
def _graph_tensors(graph, nodes, kind: str):
    index_of = {node: index for index, node in enumerate(nodes)}
    node_count = len(nodes)

    rows, cols, weights = [], [], []
    for left, right, data in graph.edges(data=True):
        a, b = index_of[left], index_of[right]
        weight = float(data.get("weight", 1.0))
        rows += [a, b]
        cols += [b, a]
        weights += [weight, weight]
    rows += list(range(node_count))                 # self-loops
    cols += list(range(node_count))
    weights += [1.0] * node_count

    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    values = torch.tensor(weights, dtype=torch.float32)

    degree = torch.zeros(node_count).index_add_(0, edge_index[0], values).clamp(min=1e-9)
    if kind == "gcn":                               # symmetric normalisation
        inverse = degree.pow(-0.5)
        values = values * inverse[edge_index[0]] * inverse[edge_index[1]]
    else:                                           # row (mean) normalisation
        values = values / degree[edge_index[0]]

    adjacency = torch.sparse_coo_tensor(edge_index, values, (node_count, node_count)).coalesce()
    return adjacency, edge_index


def train_embeddings(
    graph,
    features: np.ndarray,
    nodes: list,
    *,
    kind: str = "gcn",
    hidden_dim: int = 64,
    embedding_dim: int = 32,
    epochs: int = 100,
    learning_rate: float = 0.01,
    id_dim: int = 32,
    max_train_edges: int = 200_000,
    seed: int = 42,
    verbose: bool = True,
):
    """Train the encoder and return (embeddings, training history)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    node_count = len(nodes)
    adjacency, edge_index = _graph_tensors(graph, nodes, kind)
    x = torch.from_numpy(features)

    index_of = {node: index for index, node in enumerate(nodes)}
    positive_pairs = [
        (min(index_of[a], index_of[b]), max(index_of[a], index_of[b]))
        for a, b in graph.edges
        if a != b
    ]
    if len(positive_pairs) > max_train_edges:
        positive_pairs = random.sample(positive_pairs, max_train_edges)
    if not positive_pairs:
        return np.zeros((node_count, embedding_dim), dtype=np.float32), []

    positive_set = set(positive_pairs)
    positive = torch.tensor(positive_pairs, dtype=torch.long)

    model = Encoder(features.shape[1], hidden_dim, embedding_dim, kind,
                    node_count=node_count, id_dim=id_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    criterion = nn.BCEWithLogitsLoss()
    history = []

    model.train()
    for epoch in range(1, epochs + 1):
        negatives = _sample_negatives(len(positive_pairs), node_count, positive_set)
        optimiser.zero_grad()
        embeddings = model(x, adjacency, edge_index)
        positive_scores = (embeddings[positive[:, 0]] * embeddings[positive[:, 1]]).sum(1)
        negative_scores = (embeddings[negatives[:, 0]] * embeddings[negatives[:, 1]]).sum(1)
        logits = torch.cat([positive_scores, negative_scores])
        labels = torch.cat([torch.ones_like(positive_scores), torch.zeros_like(negative_scores)])
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimiser.step()

        accuracy = ((logits > 0).float() == labels).float().mean().item()
        history.append({"epoch": epoch, "loss": float(loss.item()), "edge_accuracy": accuracy})
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
            print(f"    epoch {epoch:>4}/{epochs}  loss={loss.item():.4f}  edge-acc={accuracy:.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        embeddings = model(x, adjacency, edge_index).cpu().numpy()
    return embeddings.astype(np.float32), history


def _sample_negatives(count: int, node_count: int, positive_set: set) -> torch.Tensor:
    pairs, attempts, limit = set(), 0, count * 30
    while len(pairs) < count and attempts < limit:
        left = random.randrange(node_count)
        right = random.randrange(node_count)
        if left != right:
            pair = (min(left, right), max(left, right))
            if pair not in positive_set:
                pairs.add(pair)
        attempts += 1
    if not pairs:
        pairs = {(0, min(1, node_count - 1))}
    return torch.tensor(sorted(pairs), dtype=torch.long)
