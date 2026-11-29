"""Problem Statement 2 - Hashtag co-occurrence network & community detection.

2.1  Louvain community detection on the weighted co-occurrence graph.
2.2  Node embeddings from a GNN (GCN / GAT / GraphSAGE) + KMeans clustering.
2.3  Comparison of both partitions with topological and embedding metrics.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from . import evaluation, exports, gnn, graphs, viz


def louvain_partition(graph: nx.Graph, resolution: float, seed: int) -> dict:
    if graph.number_of_edges() == 0:
        return {node: index for index, node in enumerate(graph)}
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=resolution, seed=seed
    )
    return {node: label for label, group in enumerate(communities) for node in group}


def restarts(node_count: int) -> int:
    """KMeans restarts. 10 is right for a few thousand nodes and wasteful for
    hundreds of thousands, where each fit is already expensive."""
    if node_count > 200_000:
        return 2
    if node_count > 50_000:
        return 4
    return 10


def sweep_k(embeddings: np.ndarray, graph, nodes, candidates: list[int], seed: int) -> pd.DataFrame:
    """Score several values of k so the choice is justified, not arbitrary."""
    from sklearn.metrics import silhouette_score

    n_init = restarts(len(nodes))
    rows = []
    for k in candidates:
        labels = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit_predict(embeddings)
        score = silhouette_score(embeddings, labels, sample_size=min(5000, len(labels)), random_state=seed)
        communities = evaluation.labels_to_communities(dict(zip(nodes, map(int, labels))))
        modularity = nx.community.modularity(graph, communities, weight="weight")
        rows.append({"k": k, "silhouette": float(score), "modularity": float(modularity)})
        print(f"    k={k:<4} silhouette={score:.4f}  modularity={modularity:.4f}", flush=True)
    return pd.DataFrame(rows)


def top_tags_per_community(graph, labels: dict, counts: dict, limit: int = 8) -> pd.DataFrame:
    rows = []
    groups: dict[int, list] = {}
    for node, label in labels.items():
        groups.setdefault(label, []).append(node)
    for label, members in sorted(groups.items(), key=lambda item: -len(item[1])):
        members.sort(key=lambda tag: counts.get(tag, 0), reverse=True)
        rows.append(
            {
                "community": label,
                "size": len(members),
                "total_tweets": sum(counts.get(tag, 0) for tag in members),
                "top_hashtags": ", ".join("#" + tag for tag in members[:limit]),
            }
        )
    return pd.DataFrame(rows)


def run(connection, output_dir: Path, args) -> dict:
    print("\n" + "=" * 70)
    print("PROBLEM STATEMENT 2 - Hashtag co-occurrence & community detection")
    print("=" * 70)

    graph = graphs.build_hashtag_graph(
        connection,
        top_tags=args.max_hashtags,
        min_tag_count=args.min_tag_count,
        min_edge_weight=args.min_cooccurrence,
        largest_component=args.largest_component,
    )
    summary = graphs.describe(graph)
    if not args.max_hashtags:
        print("Using every hashtag in the corpus (no --max-hashtags cap).")
    print(
        f"Hashtag network: {summary['nodes']:,} hashtags, {summary['edges']:,} co-occurrence edges, "
        f"density={summary['density']:.2e}"
    )
    if summary["nodes"] < 3 or summary["edges"] == 0:
        print("Hashtag graph too small - skipping PS2. Loosen --min-tag-count / --min-cooccurrence.")
        return {"skipped": True}

    nodes = sorted(graph.nodes)
    counts = {node: graph.nodes[node].get("tweet_count", 0) for node in nodes}

    # ---------------- 2.1 Louvain ----------------
    print("\n[2.1] Louvain community detection (modularity optimisation) ...")
    louvain_labels = louvain_partition(graph, args.resolution, args.seed)
    louvain_stats = evaluation.topological_metrics(graph, louvain_labels, "Louvain")
    print(
        f"  {louvain_stats['communities']:,} communities, "
        f"modularity={louvain_stats['modularity']:.4f}, "
        f"largest={louvain_stats['largest_community']:,} hashtags"
    )

    # ---------------- 2.2 GNN embeddings + clustering ----------------
    print(f"\n[2.2] {args.gnn.upper()} node embeddings + KMeans ...")
    features = gnn.build_node_features(graph, nodes)
    print(f"  feature matrix: {features.shape[0]:,} x {features.shape[1]} "
          f"(count, degree, strength, pagerank, clustering, core, avg-weight, length, digits)")
    embeddings, history = gnn.train_embeddings(
        graph,
        features,
        nodes,
        kind=args.gnn,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        epochs=args.gnn_epochs,
        learning_rate=args.learning_rate,
        id_dim=args.id_embedding_dim,
        seed=args.seed,
    )

    # Dot-product training makes the space directional, so clustering on
    # L2-normalised vectors (= spherical KMeans / cosine distance) is the
    # right call and markedly improves cluster quality.
    space = normalize(embeddings) if args.normalize_embeddings else embeddings

    upper = max(2, min(args.max_k, len(nodes) - 1))
    candidates = sorted({
        max(2, min(upper, value))
        for value in (
            louvain_stats["communities"],
            int(round(np.sqrt(len(nodes) / 2))),
            int(round(np.sqrt(len(nodes)))),
            upper // 2, upper, 4, 8, 16, 32,
        )
    })
    print("  sweeping k:")
    sweep = sweep_k(space, graph, nodes, candidates, args.seed)

    if args.k_clusters:
        best_k = args.k_clusters
        reason = "fixed by --k-clusters"
    elif args.k_mode == "silhouette":
        best_k = int(sweep.loc[sweep["silhouette"].idxmax(), "k"])
        reason = "best silhouette"
    elif args.k_mode == "modularity":
        best_k = int(sweep.loc[sweep["modularity"].idxmax(), "k"])
        reason = "best modularity"
    else:
        best_k = max(2, min(upper, louvain_stats["communities"]))
        reason = "matched to the Louvain community count for a like-for-like comparison"
    print(f"  -> k = {best_k} ({reason})")

    gnn_array = KMeans(n_clusters=best_k, random_state=args.seed,
                       n_init=restarts(len(nodes))).fit_predict(space)
    gnn_labels = dict(zip(nodes, map(int, gnn_array)))
    gnn_stats = evaluation.topological_metrics(graph, gnn_labels, f"{args.gnn.upper()} + KMeans")
    print(f"  {gnn_stats['communities']} clusters, modularity={gnn_stats['modularity']:.4f}")

    # ---------------- 2.3 comparison ----------------
    print("\n[2.3] Comparing the two partitions ...")
    louvain_list = [louvain_labels[node] for node in nodes]
    gnn_list = [gnn_labels[node] for node in nodes]
    louvain_row = {**louvain_stats, **evaluation.embedding_metrics(space, louvain_list, args.seed)}
    gnn_row = {**gnn_stats, **evaluation.embedding_metrics(space, gnn_list, args.seed)}
    agreement = evaluation.agreement_metrics(louvain_list, gnn_list)

    comparison = pd.DataFrame([louvain_row, gnn_row])
    for key, value in agreement.items():
        comparison[key] = value

    # ---------------- outputs ----------------
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "hashtag": nodes,
            "tweet_count": [counts[node] for node in nodes],
            "degree": [graph.degree(node) for node in nodes],
            "weighted_degree": [graph.degree(node, weight="weight") for node in nodes],
            "louvain_community": louvain_list,
            "gnn_community": gnn_list,
        }
    )
    # The raw embedding matrix goes to .npy, not into the CSV: 64 float columns
    # over a full-corpus hashtag set makes a CSV hundreds of megabytes wide.
    if args.embeddings_in_csv:
        for dimension in range(embeddings.shape[1]):
            frame[f"emb_{dimension}"] = embeddings[:, dimension]
    frame.sort_values("tweet_count", ascending=False).to_csv(
        output_dir / "hashtag_communities.csv", index=False
    )
    comparison.to_csv(output_dir / "hashtag_community_comparison.csv", index=False)
    np.save(output_dir / "hashtag_embeddings.npy", embeddings)
    if len(history):
        pd.DataFrame(history).to_csv(output_dir / "gnn_training_log.csv", index=False)
    if len(sweep):
        sweep.to_csv(output_dir / "kmeans_k_selection.csv", index=False)

    louvain_top = top_tags_per_community(graph, louvain_labels, counts)
    louvain_top.to_csv(output_dir / "louvain_community_profiles.csv", index=False)
    top_tags_per_community(graph, gnn_labels, counts).to_csv(
        output_dir / "gnn_community_profiles.csv", index=False
    )

    nx.set_node_attributes(graph, louvain_labels, "louvain_community")
    nx.set_node_attributes(graph, gnn_labels, "gnn_community")
    if args.write_full_graphml:
        print("  writing the complete hashtag GraphML (this can be very large) ...", flush=True)
        nx.write_graphml(graph, output_dir / "hashtag_network.graphml")
    core = graphs.top_subgraph(graph, counts, args.viz_nodes)
    nx.write_graphml(core, output_dir / f"hashtag_network_top{args.viz_nodes}.graphml")
    exports.export_neo4j_hashtags(graph, frame, output_dir / "neo4j")

    viz.plot_community_sizes(louvain_top, output_dir / "figures")
    viz.plot_embedding_projection(space, louvain_list, gnn_list, output_dir / "figures", args.seed)
    viz.plot_method_comparison(comparison, output_dir / "figures")
    if len(history):
        viz.plot_training_curve(pd.DataFrame(history), output_dir / "figures")

    print("\nComparison of community-detection methods:")
    display = comparison[
        ["method", "communities", "modularity", "avg_conductance", "internal_edge_ratio",
         "silhouette", "davies_bouldin"]
    ]
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"\nPartition agreement  ARI={agreement['adjusted_rand_index']:.4f}  "
        f"NMI={agreement['normalized_mutual_info']:.4f}  "
        f"AMI={agreement['adjusted_mutual_info']:.4f}"
    )
    print("\nLargest Louvain communities (fandom / topic clusters):")
    for row in louvain_top.head(8).itertuples():
        print(f"  C{row.community:<4} n={row.size:<6} {row.top_hashtags[:90]}")

    return {
        **summary,
        "k": best_k,
        "k_reason": reason,
        "comparison": comparison.to_dict("records"),
        "agreement": agreement,
        "louvain_profiles": louvain_top.head(10).to_dict("records"),
    }
