#!/usr/bin/env python3
"""CS5399 assignment - Problem Statement 1 + Problem Statement 2.

PS1  Influencer / KOL discovery on the user-mention network
     (Degree, Betweenness, PageRank + Neo4j export)
PS2  Hashtag co-occurrence network, Louvain communities, GNN node
     embeddings + KMeans, and a comparison of both clusterings.

Quick start
-----------
    python run.py --input data/tweets.jsonl

See README.md for every option.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import ingest, ps1_influencers, ps2_communities, report  # noqa: E402

BANNER = r"""
+----------------------------------------------------------------------+
|  Twitter SNA pipeline - Influencers (PS1) + Hashtag communities (PS2) |
+----------------------------------------------------------------------+
"""


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    io_group = parser.add_argument_group("input / output")
    io_group.add_argument("--input", type=Path, default=Path("data/tweets.jsonl"),
                          help="dataset: one JSON tweet per line (default: data/tweets.jsonl)")
    io_group.add_argument("--output", type=Path, default=Path("outputs"),
                          help="directory for all results (default: outputs)")
    io_group.add_argument("--database", type=Path, default=None,
                          help="SQLite aggregate DB (default: OUTPUT/aggregates.sqlite)")
    io_group.add_argument("--rebuild", action="store_true",
                          help="delete and re-ingest the aggregate DB")
    io_group.add_argument("--max-records", type=int, default=0,
                          help="read at most N lines - handy for a smoke test (0 = all)")
    io_group.add_argument("--text-field", default="tweet_text")
    io_group.add_argument("--author-field", default="author_screen_name")
    io_group.add_argument("--drop-retweet-mentions", action="store_true",
                          help="ignore the 'RT @user:' author so only in-text mentions count")
    io_group.add_argument("--max-tags-per-tweet", type=int, default=15,
                          help="cap hashtags per tweet before forming pairs (default: 15)")

    stage = parser.add_argument_group("stages")
    stage.add_argument("--only", choices=["ingest", "ps1", "ps2"], default=None,
                       help="run a single stage instead of the whole pipeline")

    ps1 = parser.add_argument_group("PS1 - mention network")
    ps1.add_argument("--max-users", type=int, default=0,
                     help="0 (default) analyses EVERY user; set N to restrict to the N most "
                          "active users if you are short on RAM")
    ps1.add_argument("--min-mention-weight", type=int, default=1,
                     help="drop mention edges seen fewer than this many times")
    ps1.add_argument("--betweenness-k", type=int, default=500,
                     help="pivot samples for approximate betweenness, computed on the WHOLE "
                          "graph (0 = exact Brandes; only feasible on small graphs)")
    ps1.add_argument("--betweenness-max-nodes", type=int, default=0,
                     help="0 (default) runs betweenness on the whole graph; set N to restrict "
                          "it to the densest N-node core if it is taking too long")
    ps1.add_argument("--skip-betweenness", action="store_true",
                     help="skip betweenness entirely (it is the slowest stage by far)")
    ps1.add_argument("--skip-hits", action="store_true",
                     help="skip the supplementary HITS hub/authority scores")

    ps2 = parser.add_argument_group("PS2 - hashtag network")
    ps2.add_argument("--max-hashtags", type=int, default=0,
                     help="0 (default) keeps EVERY hashtag; set N to keep only the N most "
                          "frequent")
    ps2.add_argument("--min-tag-count", type=int, default=1,
                     help="drop hashtags appearing in fewer tweets than this (1 = keep all)")
    ps2.add_argument("--min-cooccurrence", type=int, default=1,
                     help="drop co-occurrence edges lighter than this (1 = keep all)")
    ps2.add_argument("--resolution", type=float, default=1.0,
                     help="Louvain resolution - higher gives more, smaller communities")
    ps2.add_argument("--gnn", choices=["gcn", "gat", "sage"], default="gcn",
                     help="GNN encoder architecture (default: gcn)")
    ps2.add_argument("--gnn-epochs", type=int, default=200)
    ps2.add_argument("--hidden-dim", type=int, default=128)
    ps2.add_argument("--embedding-dim", type=int, default=64)
    ps2.add_argument("--learning-rate", type=float, default=0.01)
    ps2.add_argument("--id-embedding-dim", type=int, default=64,
                     help="size of the trainable node-ID embedding concatenated to the "
                          "structural features (0 = structural features only)")
    ps2.add_argument("--k-clusters", type=int, default=0,
                     help="force a specific KMeans k (0 = decide via --k-mode)")
    ps2.add_argument("--k-mode", choices=["louvain", "silhouette", "modularity"], default="louvain",
                     help="how to pick k: match Louvain's community count (default, fairest "
                          "comparison), or maximise silhouette / modularity over the sweep")
    ps2.add_argument("--no-normalize-embeddings", dest="normalize_embeddings",
                     action="store_false",
                     help="cluster the raw embeddings instead of L2-normalised (cosine) ones")
    ps2.add_argument("--embeddings-in-csv", action="store_true",
                     help="also write the 64 embedding columns into "
                          "hashtag_communities.csv. Off by default because at corpus scale "
                          "that CSV becomes hundreds of MB; the matrix is always saved as "
                          "hashtag_embeddings.npy either way")
    ps2.add_argument("--max-k", type=int, default=60,
                     help="upper bound for the automatic k search")

    common = parser.add_argument_group("common")
    common.add_argument("--largest-component", action="store_true",
                        help="restrict analysis to the largest connected component")
    common.add_argument("--viz-nodes", type=int, default=500,
                        help="node count of the trimmed GraphML files for Gephi / Neo4j Bloom")
    common.add_argument("--write-full-graphml", action="store_true",
                        help="also export the COMPLETE network as GraphML. Off by default: on a "
                             "full-size corpus this is a multi-gigabyte file that no viewer can "
                             "open. The trimmed top-N GraphML is always written.")
    common.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    print(BANNER)
    started = time.perf_counter()

    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = args.database or output_dir / "aggregates.sqlite"

    if args.rebuild:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{database_path}{suffix}").unlink(missing_ok=True)

    connection = ingest.open_database(database_path)
    stats: dict = {}

    # Ingest whenever the aggregates are missing, whatever --only says: an
    # analysis stage cannot run against an empty database. (--only ps1 together
    # with --rebuild used to wipe the DB and then analyse nothing.)
    need_ingest = args.rebuild or not ingest.has_aggregates(connection)
    if need_ingest:
        if not args.input.is_file():
            print(f"\nERROR: dataset not found at '{args.input}'.\n"
                  f"Put your JSONL file at  data/tweets.jsonl  or pass --input /path/to/file.jsonl\n"
                  f"(see README.md, section 'Where do I put the dataset?')", file=sys.stderr)
            return 2
        print(f"Ingesting {args.input} -> {database_path}")
        stats = ingest.ingest(
            args.input,
            connection,
            max_records=args.max_records,
            keep_retweet_edge=not args.drop_retweet_mentions,
            max_tags_per_tweet=args.max_tags_per_tweet,
            text_field=args.text_field,
            author_field=args.author_field,
        )
        print(
            f"Done in {stats['seconds']}s: {stats['tweets']:,} tweets parsed, "
            f"{stats['skipped']:,} skipped | {stats['unique_users']:,} users, "
            f"{stats['mention_edges']:,} mention edges | {stats['unique_hashtags']:,} hashtags, "
            f"{stats['hashtag_edges']:,} co-occurrence edges"
        )
        (output_dir / "ingest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    elif args.only != "ingest":
        print(f"Reusing aggregates in {database_path} (pass --rebuild to re-ingest).")

    ps1_summary: dict = {}
    ps2_summary: dict = {}
    if args.only in (None, "ps1"):
        ps1_summary = ps1_influencers.run(connection, output_dir, args)
    if args.only in (None, "ps2"):
        ps2_summary = ps2_communities.run(connection, output_dir, args)

    if args.only is None:
        report.write(output_dir / "REPORT.md", stats, ps1_summary, ps2_summary, args)
        print(f"\nWrote {output_dir / 'REPORT.md'}")

    connection.close()
    print(f"\nAll results in: {output_dir.resolve()}")
    print(f"Total runtime: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
