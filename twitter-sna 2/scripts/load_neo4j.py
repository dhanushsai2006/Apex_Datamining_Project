#!/usr/bin/env python3
"""Push the exported CSVs straight into a running Neo4j instance.

This is optional - `outputs/neo4j/import_*.cypher` already does the job if you
prefer Neo4j Browser. Use this when you want it scripted.

    pip install neo4j
    python scripts/load_neo4j.py --uri bolt://localhost:7687 --user neo4j --password <pw>

Visualise afterwards in Neo4j Browser / Bloom:

    MATCH (u:User) WITH u ORDER BY u.pageRank DESC LIMIT 50
    MATCH (u)-[r:MENTIONS]-(v) RETURN u, r, v;
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def batched(rows, size):
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_csv(path: Path):
    with path.open(encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", required=True)
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--folder", type=Path, default=Path("outputs/neo4j"))
    parser.add_argument("--batch", type=int, default=5_000)
    parser.add_argument("--wipe", action="store_true", help="delete existing User/Hashtag nodes first")
    args = parser.parse_args()

    try:
        from neo4j import GraphDatabase
    except ImportError:
        raise SystemExit("pip install neo4j")

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    with driver.session(database=args.database) as session:
        if args.wipe:
            session.run("MATCH (n) WHERE n:User OR n:Hashtag DETACH DELETE n")
        session.run("CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.userId IS UNIQUE")
        session.run("CREATE CONSTRAINT tag_name IF NOT EXISTS FOR (h:Hashtag) REQUIRE h.name IS UNIQUE")

        jobs = [
            ("users.csv", """
                UNWIND $rows AS row
                MERGE (u:User {userId: row.userId})
                SET u.screenName = row.screenName,
                    u.tweetsAuthored = toInteger(row.tweetsAuthored),
                    u.mentionsReceived = toInteger(row.mentionsReceived),
                    u.degreeCentrality = toFloat(row.degreeCentrality),
                    u.inDegreeCentrality = toFloat(row.inDegreeCentrality),
                    u.betweennessCentrality = toFloat(row.betweennessCentrality),
                    u.pageRank = toFloat(row.pageRank),
                    u.kolScore = toFloat(row.kolScore)"""),
            ("mentions.csv", """
                UNWIND $rows AS row
                MATCH (a:User {userId: row.source})
                MATCH (b:User {userId: row.target})
                MERGE (a)-[r:MENTIONS]->(b)
                SET r.weight = toInteger(row.weight)"""),
            ("hashtags.csv", """
                UNWIND $rows AS row
                MERGE (h:Hashtag {name: row.name})
                SET h.tweetCount = toInteger(row.tweetCount),
                    h.degree = toInteger(row.degree),
                    h.louvainCommunity = toInteger(row.louvainCommunity),
                    h.gnnCommunity = toInteger(row.gnnCommunity)"""),
            ("cooccurs.csv", """
                UNWIND $rows AS row
                MATCH (a:Hashtag {name: row.source})
                MATCH (b:Hashtag {name: row.target})
                MERGE (a)-[r:CO_OCCURS]-(b)
                SET r.weight = toInteger(row.weight)"""),
        ]

        for filename, query in jobs:
            path = args.folder / filename
            if not path.is_file():
                print(f"skip {filename} (not found)")
                continue
            total = 0
            for rows in batched(read_csv(path), args.batch):
                session.run(query, rows=rows)
                total += len(rows)
            print(f"loaded {total:,} rows from {filename}")

    driver.close()
    print("done")


if __name__ == "__main__":
    main()
