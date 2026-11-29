"""Problem Statement 1 - Influencer / Key Opinion Leader discovery.

Builds the directed user-mention network and ranks users with
Degree Centrality, Betweenness Centrality and PageRank, then exports
everything Neo4j and Gephi need for visualisation.
"""

from __future__ import annotations

import time
from pathlib import Path

import networkx as nx
import pandas as pd

from . import exports, graphs, viz

# Pivots per betweenness batch. Small enough that the first batch returns
# quickly and can be extrapolated into an ETA.
BETWEENNESS_BATCH = 25


def compute_centralities(
    graph: nx.DiGraph,
    *,
    betweenness_k: int = 500,
    betweenness_max_nodes: int = 0,
    seed: int = 42,
    tweets: dict | None = None,
    skip_betweenness: bool = False,
    skip_hits: bool = False,
) -> pd.DataFrame:
    """Degree (in/out/total), Betweenness and PageRank for every node."""
    tweets = tweets or {}
    nodes = list(graph.nodes)
    print(f"  computing degree centrality on {len(nodes):,} nodes ...", flush=True)
    in_degree = nx.in_degree_centrality(graph)
    out_degree = nx.out_degree_centrality(graph)
    degree = nx.degree_centrality(graph)
    in_strength = dict(graph.in_degree(weight="weight"))
    out_strength = dict(graph.out_degree(weight="weight"))

    print("  computing PageRank (weighted) ...", flush=True)
    pagerank = nx.pagerank(graph, alpha=0.85, weight="weight", max_iter=200, tol=1e-08)


    if skip_betweenness:
        print("  skipping betweenness (--skip-betweenness)", flush=True)
        betweenness = {node: float("nan") for node in nodes}
    else:
        betweenness = _betweenness(graph, in_strength, betweenness_k, betweenness_max_nodes, seed)

    if skip_hits:
        hubs = {node: float("nan") for node in nodes}
        authorities = dict(hubs)
    else:
        print("  computing HITS (hub / authority) ...", flush=True)
        try:
            hubs, authorities = nx.hits(graph, max_iter=500, normalized=True)
        except Exception:                              # pragma: no cover - rare non-convergence
            hubs = {node: 0.0 for node in nodes}
            authorities = dict(hubs)

    frame = pd.DataFrame(
        {
            "user": nodes,
            "tweets_authored": [tweets.get(n, 0) for n in nodes],
            "in_degree": [graph.in_degree(n) for n in nodes],
            "out_degree": [graph.out_degree(n) for n in nodes],
            "mentions_received": [in_strength[n] for n in nodes],
            "mentions_made": [out_strength[n] for n in nodes],
            "degree_centrality": [degree[n] for n in nodes],
            "in_degree_centrality": [in_degree[n] for n in nodes],
            "out_degree_centrality": [out_degree[n] for n in nodes],
            "betweenness_centrality": [betweenness[n] for n in nodes],
            "pagerank": [pagerank[n] for n in nodes],
            "authority_score": [authorities.get(n, 0.0) for n in nodes],
            "hub_score": [hubs.get(n, 0.0) for n in nodes],
        }
    )
    # A skipped metric is NaN, not 0: "not computed" and "computed as zero" are
    # different claims. Int64 is the nullable integer dtype, so ranks survive it.
    for column in ("pagerank", "betweenness_centrality", "in_degree_centrality", "authority_score"):
        frame[f"rank_{column}"] = (
            frame[column].rank(ascending=False, method="min").astype("Int64")
        )

    # Composite KOL score: mean of the normalised headline metrics that were
    # actually computed, so skipping one re-weights rather than poisons it.
    parts = []
    for column in ("in_degree_centrality", "betweenness_centrality", "pagerank"):
        if frame[column].isna().all():
            continue
        span = frame[column].max() - frame[column].min()
        parts.append((frame[column] - frame[column].min()) / span if span else frame[column] * 0)
    frame["kol_score"] = sum(parts) / len(parts) if parts else 0.0

    return frame.sort_values("pagerank", ascending=False).reset_index(drop=True)


def _betweenness(graph, strength, k, max_nodes, seed) -> dict:
    """Betweenness, approximated by pivot sampling. By default this runs on the
    WHOLE graph; max_nodes>0 restricts it to the densest core as an escape
    hatch, because exact betweenness is O(V*E)."""
    node_count = graph.number_of_nodes()
    if node_count <= 2:
        return {node: 0.0 for node in graph}

    target = graph
    if max_nodes and node_count > max_nodes:
        print(
            f"  graph has {node_count:,} nodes > {max_nodes:,}: computing betweenness "
            f"on the top-{max_nodes:,} core (others get 0.0)",
            flush=True,
        )
        target = graphs.top_subgraph(graph, strength, max_nodes)

    # distance = 1/weight: a heavier edge is a STRONGER tie and therefore a
    # SHORTER hop. Added here, not at build time, so the attribute only exists
    # when betweenness actually runs.
    for _, _, data in target.edges(data=True):
        data["distance"] = 1.0 / max(data.get("weight", 1), 1)

    pivots = min(k, target.number_of_nodes()) if k else None
    exact = pivots is None or pivots >= target.number_of_nodes()

    if exact:
        print(
            f"  computing betweenness centrality (exact) on "
            f"{target.number_of_nodes():,} nodes / {target.number_of_edges():,} edges ...",
            flush=True,
        )
        started = time.perf_counter()
        scores = nx.betweenness_centrality(target, weight="distance", normalized=True)
        print(f"    done in {time.perf_counter() - started:.1f}s", flush=True)
        return {node: scores.get(node, 0.0) for node in graph}

    # Sampled betweenness, run in batches. Each batch is an independent unbiased
    # estimate, so averaging them estimates the same quantity as one k-pivot run
    # while allowing progress reporting and an ETA. On a full-size corpus this
    # stage can run for hours, and a silent multi-hour stage is unusable.
    print(
        f"  computing betweenness centrality ({pivots} pivots) on "
        f"{target.number_of_nodes():,} nodes / {target.number_of_edges():,} edges ...",
        flush=True,
    )
    batch = max(1, min(BETWEENNESS_BATCH, pivots))
    batches = max(1, round(pivots / batch))
    pivots = batches * batch          # the count actually sampled
    totals: dict = {}
    started = time.perf_counter()

    for index in range(batches):
        scores = nx.betweenness_centrality(
            target, k=batch, weight="distance", normalized=True, seed=seed + index
        )
        for node, value in scores.items():
            totals[node] = totals.get(node, 0.0) + value

        elapsed = time.perf_counter() - started
        done = index + 1
        if done == 1 and batches > 1:
            print(
                f"    {batch} of {pivots} pivots in {elapsed:.1f}s "
                f"-> estimated total {elapsed * batches / 60:.1f} min. "
                f"Lower --betweenness-k or use --skip-betweenness to shorten it.",
                flush=True,
            )
        elif done % 4 == 0 or done == batches:
            remaining = elapsed / done * (batches - done)
            print(
                f"    {done * batch:,}/{pivots:,} pivots, {elapsed / 60:.1f} min elapsed, "
                f"{remaining / 60:.1f} min remaining",
                flush=True,
            )

    print(f"    done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    return {node: totals.get(node, 0.0) / batches for node in graph}




def run(connection, output_dir: Path, args) -> dict:
    print("\n" + "=" * 70)
    print("PROBLEM STATEMENT 1 - Influencer & KOL discovery via centrality")
    print("=" * 70)

    graph = graphs.build_mention_graph(
        connection,
        top_users=args.max_users,
        min_edge_weight=args.min_mention_weight,
        largest_component=args.largest_component,
    )
    summary = graphs.describe(graph)
    if not args.max_users:
        print("Using every user in the corpus (no --max-users cap).")
    print(
        f"Mention network: {summary['nodes']:,} users, {summary['edges']:,} directed edges, "
        f"density={summary['density']:.2e}"
    )
    if summary["nodes"] == 0:
        print("No mention edges found - nothing to do for PS1.")
        return {"skipped": True}

    frame = compute_centralities(
        graph,
        betweenness_k=args.betweenness_k,
        betweenness_max_nodes=args.betweenness_max_nodes,
        seed=args.seed,
        tweets=graphs.tweet_counts(connection),
        skip_betweenness=args.skip_betweenness,
        skip_hits=args.skip_hits,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "influencer_centrality.csv", index=False)
    frame.head(50).to_csv(output_dir / "top50_influencers.csv", index=False)

    for column in ("degree_centrality", "in_degree_centrality", "betweenness_centrality",
                   "pagerank", "authority_score", "hub_score", "kol_score"):
        nx.set_node_attributes(graph, dict(zip(frame["user"], frame[column])), column)

    # A readable top-N slice for Gephi / Neo4j Bloom is always written. The full
    # network is opt-in: at corpus scale it is a multi-GB file nothing can open.
    if args.write_full_graphml:
        print("  writing the complete GraphML (this can be very large) ...", flush=True)
        nx.write_graphml(graph, output_dir / "mention_network.graphml")
    scores = dict(zip(frame["user"], frame["pagerank"]))
    core = graphs.top_subgraph(graph, scores, args.viz_nodes)
    nx.write_graphml(core, output_dir / f"mention_network_top{args.viz_nodes}.graphml")

    # Neo4j properties must be numeric, so a skipped metric exports as 0.
    exports.export_neo4j_users(graph, frame.fillna(0.0), output_dir / "neo4j")
    viz.plot_top_influencers(frame, output_dir / "figures")
    viz.plot_centrality_relationships(frame, output_dir / "figures")

    print("\nTop 15 influencers by PageRank:")
    header = f"{'rank':>4}  {'user':<22}{'pagerank':>11}{'in-deg c.':>11}{'betw.':>11}{'mentions':>10}"
    print(header)
    print("-" * len(header))
    for position, row in enumerate(frame.head(15).itertuples(), start=1):
        print(
            f"{position:>4}  @{row.user[:20]:<21}{row.pagerank:>11.6f}"
            f"{row.in_degree_centrality:>11.6f}{row.betweenness_centrality:>11.6f}"
            f"{row.mentions_received:>10,}"
        )

    overlap = _rank_overlap(frame)
    print(f"\nTop-100 overlap  PageRank vs in-Degree: {overlap['pagerank_vs_degree']:.0%}"
          f" | PageRank vs Betweenness: {overlap['pagerank_vs_betweenness']:.0%}")

    return {
        **summary,
        "top_influencers": frame.head(15)[
            ["user", "pagerank", "in_degree_centrality", "betweenness_centrality", "mentions_received"]
        ].to_dict("records"),
        "overlap": overlap,
        "spearman": _spearman(frame),
    }


def _rank_overlap(frame: pd.DataFrame, size: int = 100) -> dict:
    size = min(size, len(frame))
    by_pagerank = set(frame.nlargest(size, "pagerank")["user"])
    by_degree = set(frame.nlargest(size, "in_degree_centrality")["user"])
    by_between = set(frame.nlargest(size, "betweenness_centrality")["user"])
    return {
        "k": size,
        "pagerank_vs_degree": len(by_pagerank & by_degree) / size,
        "pagerank_vs_betweenness": len(by_pagerank & by_between) / size,
        "degree_vs_betweenness": len(by_degree & by_between) / size,
    }


def _spearman(frame: pd.DataFrame) -> dict:
    columns = ["in_degree_centrality", "betweenness_centrality", "pagerank"]
    matrix = frame[columns].corr(method="spearman")
    return {f"{a}|{b}": float(matrix.loc[a, b]) for a in columns for b in columns if a < b}
