"""Write a markdown summary of the whole run, ready to paste into the submission."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def _table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(title for _, title in columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, divider]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            cells.append(f"{value:.4f}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write(path: Path, ingest_stats: dict, ps1: dict, ps2: dict, args) -> None:
    parts = [
        "# Social Network Analysis of the Tweet Corpus",
        "",
        f"*Generated {datetime.now():%Y-%m-%d %H:%M} by `run.py`*",
        "",
        "## 0. Dataset ingestion",
        "",
    ]
    if ingest_stats:
        parts += [
            _table(
                [
                    {"metric": "Lines read", "value": ingest_stats.get("lines", 0)},
                    {"metric": "Valid tweets", "value": ingest_stats.get("tweets", 0)},
                    {"metric": "Skipped / malformed", "value": ingest_stats.get("skipped", 0)},
                    {"metric": "Unique authors", "value": ingest_stats.get("unique_users", 0)},
                    {"metric": "Mention edges (unique)", "value": ingest_stats.get("mention_edges", 0)},
                    {"metric": "Unique hashtags", "value": ingest_stats.get("unique_hashtags", 0)},
                    {"metric": "Hashtag co-occurrence edges", "value": ingest_stats.get("hashtag_edges", 0)},
                    {"metric": "Ingest time (s)", "value": ingest_stats.get("seconds", 0)},
                ],
                [("metric", "Metric"), ("value", "Value")],
            ),
            "",
        ]
    else:
        parts += ["Aggregates reused from an earlier run (`--rebuild` to re-ingest).", ""]

    parts += ["## 1. Influencer & KOL discovery (Problem Statement 1)", ""]
    if ps1.get("skipped"):
        parts += ["No mention edges were found in this dataset.", ""]
    else:
        parts += [
            f"Directed mention network analysed: **{ps1['nodes']:,} users**, "
            f"**{ps1['edges']:,} edges**, density {ps1['density']:.2e}, "
            f"average degree {ps1['avg_degree']:.2f}.",
            "",
            "### Top 15 influencers (ranked by PageRank)",
            "",
            _table(
                [
                    {
                        "rank": index,
                        "user": "@" + row["user"],
                        "pagerank": row["pagerank"],
                        "in_degree_centrality": row["in_degree_centrality"],
                        "betweenness_centrality": row["betweenness_centrality"],
                        "mentions_received": int(row["mentions_received"]),
                    }
                    for index, row in enumerate(ps1["top_influencers"], start=1)
                ],
                [
                    ("rank", "#"), ("user", "User"), ("pagerank", "PageRank"),
                    ("in_degree_centrality", "In-degree centrality"),
                    ("betweenness_centrality", "Betweenness"),
                    ("mentions_received", "Mentions received"),
                ],
            ),
            "",
            "### Do the three metrics agree?",
            "",
            f"- Top-{ps1['overlap']['k']} overlap, PageRank vs in-degree: "
            f"**{ps1['overlap']['pagerank_vs_degree']:.0%}**",
            f"- Top-{ps1['overlap']['k']} overlap, PageRank vs betweenness: "
            f"**{ps1['overlap']['pagerank_vs_betweenness']:.0%}**",
            f"- Top-{ps1['overlap']['k']} overlap, in-degree vs betweenness: "
            f"**{ps1['overlap']['degree_vs_betweenness']:.0%}**",
            "",
            "Spearman rank correlations: "
            + ", ".join(f"`{key}` = {value:.3f}" for key, value in ps1["spearman"].items()),
            "",
            "Degree centrality rewards raw popularity, betweenness rewards users who bridge "
            "otherwise separate conversations (brokers), and PageRank rewards being mentioned "
            "*by users who are themselves mentioned a lot*. Where the three lists disagree is "
            "exactly where the interesting KOLs sit.",
            "",
            "Figures: `figures/ps1_top_influencers.png`, `figures/ps1_centrality_relationships.png`.",
            "",
        ]

    parts += ["## 2. Hashtag co-occurrence & community detection (Problem Statement 2)", ""]
    if ps2.get("skipped"):
        parts += ["The hashtag graph was too small after filtering.", ""]
    else:
        parts += [
            f"Co-occurrence network analysed: **{ps2['nodes']:,} hashtags**, "
            f"**{ps2['edges']:,} edges**, density {ps2['density']:.2e}.",
            "",
            "### 2.1 / 2.2 / 2.3 - method comparison",
            "",
            _table(
                ps2["comparison"],
                [
                    ("method", "Method"), ("communities", "Communities"),
                    ("modularity", "Modularity ↑"), ("avg_conductance", "Avg conductance ↓"),
                    ("internal_edge_ratio", "Internal edge ratio ↑"),
                    ("silhouette", "Silhouette ↑"), ("davies_bouldin", "Davies-Bouldin ↓"),
                ],
            ),
            "",
            f"Agreement between the two partitions: ARI = **{ps2['agreement']['adjusted_rand_index']:.4f}**, "
            f"NMI = **{ps2['agreement']['normalized_mutual_info']:.4f}**, "
            f"AMI = {ps2['agreement']['adjusted_mutual_info']:.4f}, "
            f"V-measure = {ps2['agreement']['v_measure']:.4f}.",
            "",
            f"KMeans used k = **{ps2['k']}** ({ps2.get('k_reason', '')}); "
            f"the full sweep over k is in `kmeans_k_selection.csv`.",
            "",
            "Louvain optimises modularity directly, so it almost always wins on the "
            "topological metrics. The GNN partition is built in embedding space from both "
            "structure *and* node attributes, so it usually wins on silhouette / "
            "Davies-Bouldin and can merge topically similar fandoms that Louvain splits. "
            "A moderate ARI/NMI means the two views overlap but are not redundant.",
            "",
            "### Largest Louvain communities",
            "",
            _table(
                ps2["louvain_profiles"],
                [("community", "Community"), ("size", "Hashtags"),
                 ("total_tweets", "Tweets"), ("top_hashtags", "Top hashtags")],
            ),
            "",
            "Figures: `figures/ps2_community_sizes.png`, `figures/ps2_embedding_projection.png`, "
            "`figures/ps2_method_comparison.png`, `figures/ps2_gnn_training.png`.",
            "",
        ]

    parts += [
        "## 3. Reproducing this run",
        "",
        "```bash",
        f"python run.py --input {args.input} --output {args.output} \\",
        f"    --max-users {args.max_users} --max-hashtags {args.max_hashtags} \\",
        f"    --gnn {args.gnn} --gnn-epochs {args.gnn_epochs} --seed {args.seed}",
        "```",
        "",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")
