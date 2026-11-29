# CS5399 — Twitter Social Network Analysis

Implements **Problem Statement 1** and **Problem Statement 2** from the assignment.

| Assignment task | Where it lives | What it produces |
|---|---|---|
| PS1 — build the directed `author → @mention` network | `src/ingest.py`, `src/graphs.py` | `mention_network.graphml` |
| PS1 — Degree, Betweenness, PageRank | `src/ps1_influencers.py` | `influencer_centrality.csv`, `top50_influencers.csv` |
| PS1 — Neo4j visualisation | `src/exports.py` | `neo4j/users.csv`, `neo4j/mentions.csv`, `neo4j/import_users.cypher` |
| PS2.1 — hashtag co-occurrence edges + Louvain | `src/ps2_communities.py` | `louvain_community_profiles.csv`, `hashtag_network.graphml` (open in Gephi) |
| PS2.2 — GNN node embeddings + clustering | `src/gnn.py` | `hashtag_embeddings.npy`, `gnn_community_profiles.csv` |
| PS2.3 — compare the two clusterings | `src/evaluation.py` | `hashtag_community_comparison.csv` |
| Write-up | `src/report.py` | `outputs/REPORT.md` |

---

## 1. Where do I put the dataset?

**Put your JSONL file here:**

```
twitter-sna/data/tweets.jsonl
```

That is the default path — once the file is there you just run `python run.py`.

If you would rather leave the file where it already is (it is large, so you
probably want to), point at it instead:

```bash
python run.py --input /full/path/to/your/tweets.jsonl
```

Expected format — one JSON object per line, exactly the schema in the
assignment PDF:

```json
{"tid":"1478369103895097345","author_id":"1151789276159307778","author_screen_name":"ThuppakiDaw_","tweet_text":"RT @TFC_mass: @ActorKartikeya ... #Ajithkumar Fans","lang":"en","datetime":"2022-01-04T14:13:55.000Z","location":"India"}
```

Only two fields are actually used: `author_screen_name` and `tweet_text`.
If your dump names them differently, pass `--author-field` / `--text-field`.
Malformed lines are counted and skipped, never fatal.

If your file is a `.gz`, decompress it first (`gunzip -k tweets.jsonl.gz`) or
pipe it: `zcat tweets.jsonl.gz > data/tweets.jsonl`.

---

## 2. Install

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch is only needed for PS2.2. The CPU wheel is plenty:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 3. Run

```bash
# smoke test on the first 200k lines, to confirm your field names match
python run.py --max-records 200000

# full run: every user, every hashtag, nothing capped
python run.py --input data/tweets.jsonl --output outputs
```

Everything lands in `outputs/`. The first run streams the dataset into
`outputs/aggregates.sqlite`; later runs reuse it instantly, so you can re-tune
the analysis without re-reading the dataset. Pass `--rebuild` to force a
re-ingest.

Run one stage at a time:

```bash
python run.py --only ingest
python run.py --only ps1
python run.py --only ps2 --gnn gat
```

### Nothing is capped by default

The pipeline analyses **every user and every hashtag** in the corpus. The flags
below all default to "no limit" and exist only as escape hatches if a run is too
slow or too large for your machine.

| Flag | Default | Effect when set |
|---|---|---|
| `--max-users` | 0 (all) | analyse only the N most active users |
| `--max-hashtags` | 0 (all) | keep only the N most frequent hashtags |
| `--min-tag-count` | 1 (all) | drop hashtags appearing in fewer tweets |
| `--min-cooccurrence` | 1 (all) | drop co-occurrence edges lighter than this |
| `--min-mention-weight` | 1 (all) | drop one-off mention edges |
| `--betweenness-k` | 500 | pivot samples; 0 means exact |
| `--betweenness-max-nodes` | 0 (all) | restrict betweenness to the densest N-node core |
| `--skip-betweenness` | off | skip betweenness entirely |
| `--skip-hits` | off | skip the supplementary HITS scores |
| `--max-tags-per-tweet` | 15 | cap hashtag-spam tweets before forming pairs |

### What to expect on a full-size corpus

Ingestion is fast and memory-flat: roughly 80k tweets/second, constant RAM.

The two stages that scale badly are worth knowing about before you start a long
run:

**Betweenness is the slowest stage by far.** It is sampled, not exact, and it now
runs in batches that print progress and an ETA after the first batch. If the
estimate is longer than you want to wait, lower `--betweenness-k`, restrict it
with `--betweenness-max-nodes`, or drop it with `--skip-betweenness`. Degree and
PageRank are unaffected and finish in minutes.

**NetworkX holds the graph in RAM.** A few million edges needs several GB. If the
process is killed, `--max-users N` is the lever: it prunes inside SQL, so the
discarded users never become Python objects.

Everything runs on CPU. No GPU is required or used.

### Exports are trimmed by default

A GraphML file of a full-size network is multiple gigabytes and no viewer can
open it, so by default only the readable `*_top500.graphml` slices are written.
Pass `--write-full-graphml` if you genuinely want the complete network on disk.

Likewise the 64 embedding columns are written to `hashtag_embeddings.npy` rather
than into `hashtag_communities.csv`; `--embeddings-in-csv` puts them in the CSV
too.

### PS2 model options

```bash
python run.py --only ps2 --gnn gcn    # Kipf & Welling GCN (default)
python run.py --only ps2 --gnn gat    # multi-head graph attention
python run.py --only ps2 --gnn sage   # GraphSAGE mean aggregation
```

Other knobs: `--gnn-epochs`, `--hidden-dim`, `--embedding-dim`,
`--id-embedding-dim`, `--resolution` (Louvain granularity),
`--k-mode {louvain,silhouette,modularity}`, `--k-clusters N`.

---

## 4. What each output file is

```
outputs/
├── REPORT.md                            <- written summary with every number
├── ingest_stats.json
├── aggregates.sqlite                    <- reusable aggregate tables
│
├── influencer_centrality.csv            PS1: every user × every centrality
├── top50_influencers.csv                PS1: the leaderboard
├── mention_network_top500.graphml       PS1: readable slice for Gephi/Bloom
├── mention_network.graphml              only with --write-full-graphml
│
├── hashtag_communities.csv              PS2: tag, degree, both community labels
├── louvain_community_profiles.csv       PS2.1: each community + its top tags
├── gnn_community_profiles.csv           PS2.2: same for the GNN clusters
├── hashtag_community_comparison.csv     PS2.3: the comparison table
├── kmeans_k_selection.csv               PS2.2: silhouette/modularity vs k
├── gnn_training_log.csv                 PS2.2: loss curve
├── hashtag_embeddings.npy               PS2.2: raw embedding matrix
├── hashtag_network_top500.graphml       PS2: open this in Gephi
├── hashtag_network.graphml              only with --write-full-graphml
│
├── figures/
│   ├── ps1_top_influencers.png
│   ├── ps1_centrality_relationships.png
│   ├── ps2_community_sizes.png
│   ├── ps2_embedding_projection.png
│   ├── ps2_method_comparison.png
│   └── ps2_gnn_training.png
│
└── neo4j/
    ├── users.csv, mentions.csv, import_users.cypher
    └── hashtags.csv, cooccurs.csv, import_hashtags.cypher
```

### Neo4j

1. Copy the CSVs from `outputs/neo4j/` into your Neo4j `import/` folder.
2. Paste the contents of `import_users.cypher` (and `import_hashtags.cypher`)
   into Neo4j Browser.
3. The visualisation queries are at the bottom of each `.cypher` file.

Or do it in one command:

```bash
pip install neo4j
python scripts/load_neo4j.py --password YOUR_PASSWORD
```

### Gephi

Open `hashtag_network_top500.graphml`, then
*Appearance → Nodes → Partition → `louvain_community`* for colour and
*Layout → ForceAtlas 2* for the layout. Node size by `tweet_count`.

---

## 5. Method notes (for the write-up)

**PS1.** The graph covers every user in the corpus unless `--max-users` is set.
Edges are `author_screen_name → @handle` extracted from `tweet_text`,
weighted by how often that pair occurs, self-mentions dropped. A `RT @user:`
prefix counts as a mention by default (it is a genuine attention signal);
`--drop-retweet-mentions` turns that off. Shortest-path centrality uses
`distance = 1/weight`, because a heavier edge is a *stronger* tie and therefore
a *shorter* path. Betweenness is Brandes' algorithm with pivot sampling, which is the standard
approximation at this scale and is what the brief means by "centrality can be
estimated". It runs on the whole graph and reports progress and an ETA; a
skipped metric is recorded as NaN rather than 0, so "not computed" is never
confused with "computed as zero". Alongside the
three required metrics the pipeline also reports HITS hub/authority scores and
a composite `kol_score` (mean of the three min-max-normalised metrics).

**PS2.1.** Every unordered pair of distinct hashtags in a tweet becomes an
undirected edge, weight = number of tweets containing both. Louvain maximises
modularity on that weighted graph; `--resolution` controls granularity.

**PS2.2.** Node features are 9 structural/attribute signals (log tweet count,
log degree, log weighted degree, PageRank, clustering coefficient, k-core
number, mean neighbour weight, tag length, digit ratio), standard-scaled, plus
a trainable node-ID embedding. A 2-layer encoder (GCN / GAT / GraphSAGE) is
trained **unsupervised** with a graph-auto-encoder objective: the dot product
of connected hashtags is pushed up and that of randomly sampled non-edges is
pushed down (binary cross-entropy, fresh negatives every epoch). The resulting
vectors are L2-normalised — training is dot-product based, so cosine geometry
is the right space — and clustered with KMeans.

**PS2.3.** Reported metrics:

* *topological* — modularity, average conductance, internal-edge ratio,
  community-size distribution;
* *embedding-space* — silhouette, Calinski–Harabasz, Davies–Bouldin;
* *agreement* — Adjusted Rand Index, NMI, AMI, V-measure.

By default KMeans uses the same number of clusters Louvain found, so the
comparison is like-for-like; `kmeans_k_selection.csv` shows what happens at
other values of k. Expect Louvain to win on modularity (it optimises it
directly) and the GNN to win on silhouette / Davies–Bouldin (it optimises the
embedding space), with a moderate ARI/NMI showing the two views overlap
without being redundant. That contrast *is* the answer to PS2.3.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `dataset not found` | put the file at `data/tweets.jsonl` or pass `--input` |
| `No mention edges found` | check `--author-field` / `--text-field` match your JSON keys |
| hashtag graph too small | `--min-tag-count 1 --min-cooccurrence 1` (already the default) |
| betweenness takes forever | lower `--betweenness-k`, set `--betweenness-max-nodes`, or `--skip-betweenness` |
| out of memory in NetworkX | set `--max-users N` (prunes in SQL before Python) |
| want the full GraphML | `--write-full-graphml` |
| `ModuleNotFoundError: torch` | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| want to re-read the dataset | `--rebuild` |
