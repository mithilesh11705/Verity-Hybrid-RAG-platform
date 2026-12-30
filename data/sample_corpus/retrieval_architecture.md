# Retrieval Architecture Runbook

<!-- page: 1 -->

## Hybrid Retrieval Pipeline

Verity stores vectors and keyword indexes inside a single PostgreSQL 16 database running ParadeDB (`pg_search` + `pgvector`). This eliminates dual-write consistency issues between separate search clusters.

1. Dense retrieval embeds the query with `BAAI/bge-small-en-v1.5` (384 dimensions, 512-token limit) and queries the HNSW cosine index with `hnsw.iterative_scan = 'relaxed_order'` so selective tenant filters do not starve top-k recall.
2. Lexical retrieval runs BM25 scoring via `pg_search` (`paradedb.score`). If the extension is absent in a local environment, the query transparently falls back to PostgreSQL `ts_rank_cd` over a GIN `tsvector` index.
3. Reciprocal Rank Fusion merges the top 30 dense and top 30 BM25 hits using `sum(1 / (60 + rank))`, avoiding incompatible raw score scales.
4. A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default) jointly scores the fused candidates and returns the top 5 chunks with sigmoid-normalized probabilities.

<!-- page: 2 -->

## Recommended Chunking Configurations

| Profile | Chunk Size (tokens) | Overlap (tokens) | Notes |
| --- | --- | --- | --- |
| Default | 384 | 48 | Balanced context window under BGE 512-token cap |
| Precision | 256 | 32 | Favors exact error-code and definition lookup |
| Long-Form | 480 | 64 | Better for multi-sentence policy reasoning |

Tables smaller than 496 tokens are never split across chunks and retain their section heading prefix so column headers stay bound to cell values.
