"""All matplotlib figures. Headless (Agg) so it runs on a server."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9})


def _save(figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / name)
    plt.close(figure)


def plot_top_influencers(frame, folder: Path, top: int = 20) -> None:
    metrics = [
        ("pagerank", "PageRank"),
        ("in_degree_centrality", "In-degree centrality"),
        ("betweenness_centrality", "Betweenness centrality"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(15, 6))
    for axis, (column, title) in zip(axes, metrics):
        rows = frame.nlargest(top, column).iloc[::-1]
        axis.barh([f"@{user}"[:18] for user in rows["user"]], rows[column], color="#2b6cb0")
        axis.set_title(f"Top {top} by {title}")
        axis.tick_params(axis="y", labelsize=7)
        axis.set_xlabel(title)
    figure.suptitle("PS1 - Influencer / KOL ranking", fontsize=12)
    _save(figure, folder, "ps1_top_influencers.png")


def plot_centrality_relationships(frame, folder: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(frame["in_degree_centrality"], frame["pagerank"], s=5, alpha=0.3, color="#2b6cb0")
    axes[0].set(xlabel="In-degree centrality", ylabel="PageRank",
                title="PageRank vs In-degree", xscale="symlog", yscale="log")
    axes[1].scatter(frame["betweenness_centrality"], frame["pagerank"], s=5, alpha=0.3, color="#b7791f")
    axes[1].set(xlabel="Betweenness centrality", ylabel="PageRank",
                title="PageRank vs Betweenness", xscale="symlog", yscale="log")
    degrees = frame["in_degree"].clip(lower=1)
    values, counts = np.unique(degrees, return_counts=True)
    axes[2].loglog(values, counts, ".", color="#c53030")
    axes[2].set(xlabel="In-degree", ylabel="Number of users", title="In-degree distribution")
    figure.suptitle("PS1 - How the three centralities relate", fontsize=12)
    _save(figure, folder, "ps1_centrality_relationships.png")


def plot_community_sizes(profiles, folder: Path, top: int = 20) -> None:
    rows = profiles.nlargest(min(top, len(profiles)), "size").iloc[::-1]
    figure, axis = plt.subplots(figsize=(9, max(4, 0.32 * len(rows))))
    axis.barh([f"C{community}" for community in rows["community"]], rows["size"], color="#2f855a")
    for y, (size, tags) in enumerate(zip(rows["size"], rows["top_hashtags"])):
        axis.text(size, y, "  " + tags[:52], va="center", fontsize=6.5)
    axis.set(xlabel="Hashtags in community", title="PS2 - Largest Louvain communities (fandom clusters)")
    _save(figure, folder, "ps2_community_sizes.png")


def plot_embedding_projection(embeddings, louvain_labels, gnn_labels, folder: Path, seed: int = 42) -> None:
    from sklearn.decomposition import PCA

    sample = np.arange(len(louvain_labels))
    if len(sample) > 4000:
        sample = np.random.default_rng(seed).choice(sample, 4000, replace=False)
    points = embeddings[sample]
    if points.shape[1] > 2:
        points = PCA(n_components=2, random_state=seed).fit_transform(points)
        try:
            from sklearn.manifold import TSNE

            if len(sample) <= 4000:
                points = TSNE(
                    n_components=2, random_state=seed, init="pca",
                    perplexity=min(30, max(5, len(sample) // 10)),
                ).fit_transform(embeddings[sample])
        except Exception:
            pass

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, labels, title in (
        (axes[0], np.asarray(louvain_labels)[sample], "coloured by Louvain community"),
        (axes[1], np.asarray(gnn_labels)[sample], "coloured by GNN + KMeans cluster"),
    ):
        axis.scatter(points[:, 0], points[:, 1], c=labels % 20, cmap="tab20", s=6, alpha=0.75)
        axis.set(title=title, xticks=[], yticks=[])
    figure.suptitle("PS2 - GNN hashtag embeddings projected to 2-D", fontsize=12)
    _save(figure, folder, "ps2_embedding_projection.png")


def plot_method_comparison(comparison, folder: Path) -> None:
    metrics = [
        ("modularity", "Modularity (higher better)"),
        ("internal_edge_ratio", "Internal edge ratio (higher better)"),
        ("avg_conductance", "Avg conductance (lower better)"),
        ("silhouette", "Silhouette on embeddings (higher better)"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    for axis, (column, title) in zip(axes, metrics):
        values = comparison[column].fillna(0)
        axis.bar(comparison["method"], values, color=["#2b6cb0", "#dd6b20"])
        axis.set_title(title, fontsize=9)
        axis.tick_params(axis="x", labelsize=7, rotation=12)
        for x, value in enumerate(values):
            axis.text(x, value, f"{value:.3f}", ha="center",
                      va="bottom" if value >= 0 else "top", fontsize=8)
    figure.suptitle("PS2.3 - Louvain vs GNN clustering", fontsize=12)
    _save(figure, folder, "ps2_method_comparison.png")


def plot_training_curve(history, folder: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history["epoch"], history["loss"], label="BCE loss", color="#2b6cb0")
    twin = axis.twinx()
    twin.plot(history["epoch"], history["edge_accuracy"], label="edge accuracy", color="#2f855a")
    axis.set(xlabel="Epoch", ylabel="Loss", title="PS2.2 - GNN unsupervised training")
    twin.set_ylabel("Edge-reconstruction accuracy")
    axis.legend(loc="upper right")
    twin.legend(loc="lower right")
    _save(figure, folder, "ps2_gnn_training.png")
