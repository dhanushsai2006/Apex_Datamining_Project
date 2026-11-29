"""Export helpers: Neo4j bulk-import CSVs plus ready-to-run Cypher."""

from __future__ import annotations

import csv
from pathlib import Path

USER_IMPORT = """// ---------------------------------------------------------------
// Problem Statement 1 - load the user mention network into Neo4j
// Put users.csv and mentions.csv in <NEO4J_HOME>/import/ first.
// ---------------------------------------------------------------
CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.userId IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///users.csv' AS row
CALL {
  WITH row
  MERGE (u:User {userId: row.userId})
  SET u.screenName            = row.screenName,
      u.tweetsAuthored        = toInteger(row.tweetsAuthored),
      u.mentionsReceived      = toInteger(row.mentionsReceived),
      u.degreeCentrality      = toFloat(row.degreeCentrality),
      u.inDegreeCentrality    = toFloat(row.inDegreeCentrality),
      u.betweennessCentrality = toFloat(row.betweennessCentrality),
      u.pageRank              = toFloat(row.pageRank),
      u.kolScore              = toFloat(row.kolScore)
} IN TRANSACTIONS OF 10000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///mentions.csv' AS row
CALL {
  WITH row
  MATCH (a:User {userId: row.source})
  MATCH (b:User {userId: row.target})
  MERGE (a)-[r:MENTIONS]->(b)
  SET r.weight = toInteger(row.weight)
} IN TRANSACTIONS OF 10000 ROWS;

// --- visualise the top influencers -------------------------------
MATCH (u:User)
WITH u ORDER BY u.pageRank DESC LIMIT 50
MATCH (u)-[r:MENTIONS]-(v:User)
RETURN u, r, v;

// --- optional: recompute centrality inside Neo4j (GDS plugin) ----
// CALL gds.graph.project('mentions','User',{MENTIONS:{orientation:'NATURAL',properties:'weight'}});
// CALL gds.pageRank.stream('mentions',{relationshipWeightProperty:'weight'})
//   YIELD nodeId, score
//   RETURN gds.util.asNode(nodeId).screenName AS user, score ORDER BY score DESC LIMIT 20;
// CALL gds.betweenness.stream('mentions') YIELD nodeId, score
//   RETURN gds.util.asNode(nodeId).screenName AS user, score ORDER BY score DESC LIMIT 20;
"""

HASHTAG_IMPORT = """// ---------------------------------------------------------------
// Problem Statement 2 - load the hashtag co-occurrence network
// Put hashtags.csv and cooccurs.csv in <NEO4J_HOME>/import/ first.
// ---------------------------------------------------------------
CREATE CONSTRAINT tag_name IF NOT EXISTS FOR (h:Hashtag) REQUIRE h.name IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///hashtags.csv' AS row
CALL {
  WITH row
  MERGE (h:Hashtag {name: row.name})
  SET h.tweetCount       = toInteger(row.tweetCount),
      h.degree           = toInteger(row.degree),
      h.louvainCommunity = toInteger(row.louvainCommunity),
      h.gnnCommunity     = toInteger(row.gnnCommunity)
} IN TRANSACTIONS OF 10000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///cooccurs.csv' AS row
CALL {
  WITH row
  MATCH (a:Hashtag {name: row.source})
  MATCH (b:Hashtag {name: row.target})
  MERGE (a)-[r:CO_OCCURS]-(b)
  SET r.weight = toInteger(row.weight)
} IN TRANSACTIONS OF 10000 ROWS;

// --- colour the graph by Louvain community -----------------------
MATCH (h:Hashtag)
WITH h ORDER BY h.tweetCount DESC LIMIT 200
MATCH (h)-[r:CO_OCCURS]-(g:Hashtag)
RETURN h, r, g;

// --- the biggest fandom clusters ---------------------------------
MATCH (h:Hashtag)
RETURN h.louvainCommunity AS community, count(*) AS size,
       collect(h.name)[0..10] AS sampleHashtags
ORDER BY size DESC LIMIT 15;
"""


def export_neo4j_users(graph, frame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    columns = [
        "userId", "screenName", "tweetsAuthored", "mentionsReceived",
        "degreeCentrality", "inDegreeCentrality", "betweennessCentrality", "pageRank", "kolScore",
    ]
    with (folder / "users.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in frame.itertuples():
            writer.writerow([
                row.user, row.user, row.tweets_authored, row.mentions_received,
                f"{row.degree_centrality:.10f}", f"{row.in_degree_centrality:.10f}",
                f"{row.betweenness_centrality:.10f}", f"{row.pagerank:.10f}", f"{row.kol_score:.10f}",
            ])
    with (folder / "mentions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "target", "weight"])
        writer.writerows(
            (source, target, data.get("weight", 1)) for source, target, data in graph.edges(data=True)
        )
    (folder / "import_users.cypher").write_text(USER_IMPORT, encoding="utf-8")


def export_neo4j_hashtags(graph, frame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "hashtags.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "tweetCount", "degree", "louvainCommunity", "gnnCommunity"])
        for row in frame.itertuples():
            writer.writerow([row.hashtag, row.tweet_count, row.degree,
                             row.louvain_community, row.gnn_community])
    with (folder / "cooccurs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "target", "weight"])
        writer.writerows(
            (source, target, data.get("weight", 1)) for source, target, data in graph.edges(data=True)
        )
    (folder / "import_hashtags.cypher").write_text(HASHTAG_IMPORT, encoding="utf-8")
