"""Stream a huge tweets.jsonl file into compact SQLite aggregate tables.

Nothing is ever held fully in RAM: the file is read line by line and counters
are flushed to SQLite in batches, so the pipeline works on files far larger
than memory.

Tables produced
---------------
mention_edges   (source, target, weight)  -> directed  @mention  network (PS1)
user_counts     (user, tweets)            -> tweets authored per user  (PS1 feature)
hashtag_counts  (tag, count)              -> tweets containing each hashtag (PS2)
hashtag_edges   (source, target, weight)  -> undirected co-occurrence (PS2, source<target)
meta            (key, value)              -> run statistics
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

# @handle: Twitter handles are 1-15 chars of [A-Za-z0-9_].
# The look-behind stops us matching e-mail addresses or "@@foo".
MENTION_RE = re.compile(r"(?<![\w@.])@([A-Za-z0-9_]{1,15})(?![A-Za-z0-9_])")

# #hashtag: \w with re.UNICODE so Hindi/Tamil/Telugu hashtags survive.
HASHTAG_RE = re.compile(r"(?<![\w#&])#(\w{1,139})", re.UNICODE)

# "RT @user: ..." prefix -> the retweeted author.
RETWEET_RE = re.compile(r"^RT\s+@([A-Za-z0-9_]{1,15})\s*:")

SCHEMA = """
CREATE TABLE IF NOT EXISTS mention_edges (
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    weight INTEGER NOT NULL,
    PRIMARY KEY (source, target)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS user_counts (
    user   TEXT PRIMARY KEY,
    tweets INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS hashtag_counts (
    tag   TEXT PRIMARY KEY,
    count INTEGER NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS hashtag_edges (
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    weight INTEGER NOT NULL,
    PRIMARY KEY (source, target)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def open_database(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) the aggregate database with fast PRAGMAs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA cache_size=-200000")  # ~200 MB page cache
    connection.executescript(SCHEMA)
    return connection


def has_aggregates(connection: sqlite3.Connection) -> bool:
    for table in ("mention_edges", "hashtag_edges", "hashtag_counts"):
        if connection.execute(f"SELECT EXISTS(SELECT 1 FROM {table})").fetchone()[0]:
            return True
    return False


def normalise_handle(value: object) -> str:
    return str(value or "").strip().lstrip("@").casefold()


def extract(text: str, keep_retweet_edge: bool, max_tags: int):
    """Return (mentioned_handles, sorted_unique_hashtags) for one tweet text."""
    mentions = {handle.casefold() for handle in MENTION_RE.findall(text)}
    if not keep_retweet_edge:
        retweet = RETWEET_RE.match(text)
        if retweet:
            mentions.discard(retweet.group(1).casefold())
    tags = sorted({tag.casefold() for tag in HASHTAG_RE.findall(text)})
    if len(tags) > max_tags:          # guard against hashtag-spam tweets
        tags = tags[:max_tags]        # (n choose 2) explodes otherwise
    return mentions, tags


def _flush(connection, mention_counter, user_counter, tag_counter, pair_counter) -> None:
    cursor = connection.cursor()
    cursor.execute("BEGIN")
    if mention_counter:
        cursor.executemany(
            "INSERT INTO mention_edges(source,target,weight) VALUES (?,?,?) "
            "ON CONFLICT(source,target) DO UPDATE SET weight=weight+excluded.weight",
            [(s, t, w) for (s, t), w in mention_counter.items()],
        )
    if user_counter:
        cursor.executemany(
            "INSERT INTO user_counts(user,tweets) VALUES (?,?) "
            "ON CONFLICT(user) DO UPDATE SET tweets=tweets+excluded.tweets",
            list(user_counter.items()),
        )
    if tag_counter:
        cursor.executemany(
            "INSERT INTO hashtag_counts(tag,count) VALUES (?,?) "
            "ON CONFLICT(tag) DO UPDATE SET count=count+excluded.count",
            list(tag_counter.items()),
        )
    if pair_counter:
        cursor.executemany(
            "INSERT INTO hashtag_edges(source,target,weight) VALUES (?,?,?) "
            "ON CONFLICT(source,target) DO UPDATE SET weight=weight+excluded.weight",
            [(a, b, w) for (a, b), w in pair_counter.items()],
        )
    connection.commit()
    mention_counter.clear()
    user_counter.clear()
    tag_counter.clear()
    pair_counter.clear()


def ingest(
    input_path: Path,
    connection: sqlite3.Connection,
    *,
    max_records: int = 0,
    batch_tweets: int = 50_000,
    keep_retweet_edge: bool = True,
    max_tags_per_tweet: int = 15,
    text_field: str = "tweet_text",
    author_field: str = "author_screen_name",
) -> dict:
    """Read the JSONL file once and build every aggregate table."""
    mention_counter: dict[tuple[str, str], int] = defaultdict(int)
    user_counter: dict[str, int] = defaultdict(int)
    tag_counter: dict[str, int] = defaultdict(int)
    pair_counter: dict[tuple[str, str], int] = defaultdict(int)

    stats = {"lines": 0, "tweets": 0, "skipped": 0, "mentions": 0, "hashtags": 0, "pairs": 0}
    started = time.perf_counter()

    with input_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stats["lines"] += 1
            if max_records and stats["lines"] > max_records:
                stats["lines"] -= 1
                break

            line = line.strip().rstrip(",")
            if not line or line in "[]":
                stats["skipped"] += 1
                continue
            try:
                tweet = json.loads(line)
            except json.JSONDecodeError:
                stats["skipped"] += 1
                continue
            if not isinstance(tweet, dict):
                stats["skipped"] += 1
                continue

            text = tweet.get(text_field)
            author = normalise_handle(tweet.get(author_field))
            if not author or not isinstance(text, str) or not text:
                stats["skipped"] += 1
                continue

            stats["tweets"] += 1
            user_counter[author] += 1

            mentions, tags = extract(text, keep_retweet_edge, max_tags_per_tweet)
            for target in mentions:
                if target and target != author:          # drop self-mentions
                    mention_counter[(author, target)] += 1
                    stats["mentions"] += 1
            for tag in tags:
                tag_counter[tag] += 1
                stats["hashtags"] += 1
            for pair in itertools.combinations(tags, 2):  # tags are sorted -> a < b
                pair_counter[pair] += 1
                stats["pairs"] += 1

            if stats["tweets"] % batch_tweets == 0:
                _flush(connection, mention_counter, user_counter, tag_counter, pair_counter)
                elapsed = time.perf_counter() - started
                print(
                    f"  ... {stats['tweets']:,} tweets  "
                    f"({stats['tweets'] / max(elapsed, 1e-9):,.0f} tweets/s)",
                    flush=True,
                )

    _flush(connection, mention_counter, user_counter, tag_counter, pair_counter)
    stats["seconds"] = round(time.perf_counter() - started, 2)

    cursor = connection.cursor()
    stats["unique_users"] = cursor.execute("SELECT COUNT(*) FROM user_counts").fetchone()[0]
    stats["mention_edges"] = cursor.execute("SELECT COUNT(*) FROM mention_edges").fetchone()[0]
    stats["unique_hashtags"] = cursor.execute("SELECT COUNT(*) FROM hashtag_counts").fetchone()[0]
    stats["hashtag_edges"] = cursor.execute("SELECT COUNT(*) FROM hashtag_edges").fetchone()[0]

    cursor.executemany(
        "INSERT INTO meta(key,value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        [(key, str(value)) for key, value in stats.items()],
    )
    connection.commit()
    connection.execute("ANALYZE")
    return stats
