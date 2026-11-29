"""Cluster-evaluation metrics for Problem Statement 2.3.

Two families are reported, because a fair comparison needs both:

* topological (uses the graph only)  - modularity, average conductance,
  internal-edge ratio, number and size of communities;
* embedding based (uses the GNN vector space) - silhouette,
  Calinski-Harabasz, Davies-Bouldin;
* agreement between the two partitions - Adjusted Rand Index, NMI,
  Adjusted Mutual Information, V-measure.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)


def labels_to_communities(labels: dict) -> list[set]:
    groups: dict[int, set] = defaultdict(set)
    for node, label in labels.items():
        if label >= 0:
            groups[label].add(node)
    return [group for group in groups.values() if group]


def average_conductance(graph: nx.Graph, communities: list[set]) -> float:
    """Mean conductance over communities; lower is better (tighter clusters)."""
    scores = []
    total_volume = 2 * graph.size(weight="weight")
    for community in communities:
        if not community or len(community) == graph.number_of_nodes():
            continue
        volume = sum(dict(graph.degree(community, weight="weight")).values())
        cut = nx.cut_size(graph, community, weight="weight")
        denominator = min(volume, total_volume - volume)
        if denominator > 0:
            scores.append(cut / denominator)
    return float(np.mean(scores)) if scores else float("nan")


def internal_edge_ratio(graph: nx.Graph, labels: dict) -> float:
    """Share of edge weight that stays inside a community; higher is better."""
    inside = total = 0.0
    for left, right, data in graph.edges(data=True):
        weight = float(data.get("weight", 1.0))
        total += weight
        if labels.get(left, -1) == labels.get(right, -2):
            inside += weight
    return inside / total if total else float("nan")


def topological_metrics(graph: nx.Graph, labels: dict, name: str) -> dict:
    communities = labels_to_communities(labels)
    sizes = sorted((len(community) for community in communities), reverse=True)
    return {
        "method": name,
        "communities": len(communities),
        "modularity": nx.community.modularity(graph, communities, weight="weight") if communities else float("nan"),
        "avg_conductance": average_conductance(graph, communities),
        "internal_edge_ratio": internal_edge_ratio(graph, labels),
        "largest_community": sizes[0] if sizes else 0,
        "median_community": int(np.median(sizes)) if sizes else 0,
        "singletons": sum(1 for size in sizes if size == 1),
    }


def embedding_metrics(embeddings: np.ndarray, labels: list, seed: int = 42) -> dict:
    unique = len(set(labels))
    if embeddings is None or not 1 < unique < len(labels):
        return {"silhouette": float("nan"), "calinski_harabasz": float("nan"), "davies_bouldin": float("nan")}
    sample = min(5000, len(labels))
    return {
        "silhouette": float(silhouette_score(embeddings, labels, sample_size=sample, random_state=seed)),
        "calinski_harabasz": float(calinski_harabasz_score(embeddings, labels)),
        "davies_bouldin": float(davies_bouldin_score(embeddings, labels)),
    }


def agreement_metrics(labels_a: list, labels_b: list) -> dict:
    return {
        "adjusted_rand_index": float(adjusted_rand_score(labels_a, labels_b)),
        "normalized_mutual_info": float(normalized_mutual_info_score(labels_a, labels_b)),
        "adjusted_mutual_info": float(adjusted_mutual_info_score(labels_a, labels_b)),
        "v_measure": float(v_measure_score(labels_a, labels_b)),
    }
