"""Build NetworkX graphs from the SQLite aggregates, with size controls.

The raw networks from a multi-million-tweet dump are far too large to run
betweenness / Louvain / a GNN on directly, so every builder takes pruning
options.  Pruning is done inside SQL so we never materialise the full edge
list in Python.
"""

from __future__ import annotations

import sqlite3

import networkx as nx


def _select_top_users(connection: sqlite3.Connection, top_users: int) -> None:
    """Temp table with the `top_users` users of highest weighted degree."""
    connection.execute("DROP TABLE IF EXISTS temp.top_users")
    connection.execute("CREATE TEMP TABLE top_users (name TEXT PRIMARY KEY)")
    connection.execute(
        """
        INSERT INTO temp.top_users(name)
        SELECT name FROM (
            SELECT name, SUM(strength) AS total FROM (
                SELECT source AS name, SUM(weight) AS strength FROM mention_edges GROUP BY source
                UNION ALL
                SELECT target AS name, SUM(weight) AS strength FROM mention_edges GROUP BY target
            ) GROUP BY name
            ORDER BY total DESC, name ASC
            LIMIT ?
        )
        """,
        (top_users,),
    )


def build_mention_graph(
    connection: sqlite3.Connection,
    *,
    top_users: int = 0,
    min_edge_weight: int = 1,
    largest_component: bool = False,
) -> nx.DiGraph:
    """Directed, weighted author -> mentioned-user graph (Problem Statement 1).

    top_users=0 (the default) builds the graph over EVERY user in the corpus.
    Pass a positive N only to restrict to the N most active users.
    """
    if top_users:
        _select_top_users(connection, top_users)
        rows = connection.execute(
            "SELECT e.source, e.target, e.weight FROM mention_edges e "
            "JOIN temp.top_users a ON a.name = e.source "
            "JOIN temp.top_users b ON b.name = e.target "
            "WHERE e.weight >= ?",
            (min_edge_weight,),
        )
    else:
        rows = connection.execute(
            "SELECT source, target, weight FROM mention_edges WHERE weight >= ?",
            (min_edge_weight,),
        )

    graph = nx.DiGraph()
    graph.add_weighted_edges_from(rows, weight="weight")
    graph.remove_edges_from(nx.selfloop_edges(graph))

    # Deliberately NOT storing per-node attributes here. On a full-size corpus
    # that is another million dict entries for no benefit: the tweet counts are
    # looked up once, straight from SQLite, when the results table is written.

    if largest_component and graph.number_of_nodes():
        nodes = max(nx.weakly_connected_components(graph), key=len)
        graph = graph.subgraph(nodes).copy()
    return graph


def build_hashtag_graph(
    connection: sqlite3.Connection,
    *,
    top_tags: int = 0,
    min_tag_count: int = 1,
    min_edge_weight: int = 1,
    largest_component: bool = False,
) -> nx.Graph:
    """Undirected, weighted hashtag co-occurrence graph (Problem Statement 2).

    top_tags=0 (the default) keeps every hashtag in the corpus.
    """
    connection.execute("DROP TABLE IF EXISTS temp.top_tags")
    connection.execute("CREATE TEMP TABLE top_tags (tag TEXT PRIMARY KEY, count INTEGER)")
    connection.execute(
        "INSERT INTO temp.top_tags(tag, count) "
        "SELECT tag, count FROM hashtag_counts WHERE count >= ? "
        "ORDER BY count DESC, tag ASC LIMIT ?",
        (min_tag_count, top_tags if top_tags else 10**9),
    )

    graph = nx.Graph()
    graph.add_nodes_from(
        (tag, {"tweet_count": count})
        for tag, count in connection.execute("SELECT tag, count FROM temp.top_tags")
    )
    rows = connection.execute(
        "SELECT e.source, e.target, e.weight FROM hashtag_edges e "
        "JOIN temp.top_tags a ON a.tag = e.source "
        "JOIN temp.top_tags b ON b.tag = e.target "
        "WHERE e.weight >= ?",
        (min_edge_weight,),
    )
    graph.add_weighted_edges_from(rows, weight="weight")
    graph.remove_edges_from(nx.selfloop_edges(graph))

    graph.remove_nodes_from([n for n, d in graph.degree() if d == 0])
    if largest_component and graph.number_of_nodes():
        nodes = max(nx.connected_components(graph), key=len)
        graph = graph.subgraph(nodes).copy()
    return graph


def tweet_counts(connection: sqlite3.Connection) -> dict:
    """Tweets authored per user, read once from SQLite."""
    return dict(connection.execute("SELECT user, tweets FROM user_counts"))


def top_subgraph(graph, scores: dict, size: int):
    """Induced subgraph on the `size` highest-scoring nodes (for visualisation)."""
    if graph.number_of_nodes() <= size:
        return graph.copy()
    keep = sorted(scores, key=lambda node: scores[node], reverse=True)[:size]
    return graph.subgraph(keep).copy()


def describe(graph) -> dict:
    directed = graph.is_directed()
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    possible = nodes * (nodes - 1) if directed else nodes * (nodes - 1) / 2
    return {
        "nodes": nodes,
        "edges": edges,
        "directed": directed,
        "density": (edges / possible) if possible else 0.0,
        "avg_degree": (2 * edges / nodes) if nodes else 0.0,
    }
