# LexiFin

Data platform for financial filings. It downloads SEC 10-K/10-Q/8-K filings of the top-N companies in the IVV ETF (S&P 500) into an immutable **Bronze** layer, then builds a **Silver** layer of 19 Apache Iceberg tables with row contracts, byte-level lineage back to Bronze, and an integrity gate over all data. On top of Silver, **Gold** serves question answering: RAG chunks + embeddings in Qdrant, and a GraphRAG knowledge graph (deterministic XBRL/8-K/header facts plus LLM-extracted relations from text) in Neo4j. Every model call goes through one LLM interface configured by profiles.

## Architecture

```
SEC EDGAR + iShares ──ingest──▶ Bronze (source files + append-only manifest)
                                   │
                                   ▼  build_silver.py: 12 stages, batched, resumable
                                Silver (19 Iceberg tables, SQLite catalog)
                                   │   filings → documents → filing_entities → narrative → tables
                                   │   → links → exhibit index → XBRL core → facts → enrichment
                                   │   → linkbases → integrity (read-only audit of all 19 tables)
                                   ▼
                                Gold (own Iceberg catalog)
                                   │   native_rag: chunks → embeddings ──▶ Qdrant (hybrid search)
                                   │   graph_rag layer 1: XBRL members, metrics, 8-K items, auditors
                                   │   graph_rag layer 2: mentions → GLiREL screen → LLM extract
                                   │                      → verify → claims → entities/edges ──▶ Neo4j
                                   ▼
                     question ──▶ retrieval (metrics + graph + text passages) ──▶ cited answer
```

- **Idempotent, incremental:** each stage writes only missing groups and skips complete ones; rerunning a command resumes. No global rollback: a failed batch writes nothing, earlier batches stay committed.
- **Contracts:** every row is validated by a pydantic model (`src/data_pipeline/contracts/`) before writing; the audit revalidates every row plus keys, 32 FKs, lineage and counts.
- **Bounded memory:** reads and writes in batches, never rereads whole tables; a 500-company build runs in 12 GB.
- **XBRL** is loaded with Arelle including the DTS, in parallel processes (`--xbrl-workers`), from an offline taxonomy cache.

- **Graph from text:** a cascade where each model does one job (gazetteer + GLiNER mentions, GLiREL pair screen, gpt-oss-120b extraction with exact quotes, Qwen3-8B verification on a sample, Splink entity resolution); claims are incremental per company and resume after a provider quota stop.

Data models: Silver [`docs/data/sec_filings_silver_model.md`](docs/data/sec_filings_silver_model.md), RAG [`docs/data/native_rag_model.md`](docs/data/native_rag_model.md), graph [`docs/data/graph_rag_model.md`](docs/data/graph_rag_model.md); evaluation [`docs/evals.md`](docs/evals.md). Operations, measurements and known traps: [`AGENTS.md`](AGENTS.md).

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
make install            # uv sync --locked
cp .env.example .env    # SEC User-Agent; LLM keys and self-hosted model URLs
uv sync --extra graph   # optional: GLiNER (CPU torch) for GraphRAG layer 2; then use `uv run --no-sync`
```

Model roles (chat, embedding, rerank) are profiles in `config/llm_profiles.toml`; URLs and keys live only in `.env`.

## Run

| Task | Command |
| --- | --- |
| Download Bronze (calls SEC) | `uv run python scripts/ingest_sec_edgar.py --data-dir <dir> --company-limit 1 --lookback-years 1` |
| Build Silver | `make silver DATA_DIR=<silver> BRONZE_DIR=<bronze>` (first run: add `ARGS=--allow-taxonomy-network` to fill the taxonomy cache) |
| Audit Silver (read-only) | `make audit DATA_DIR=<silver> BRONZE_DIR=<bronze>` |
| Large Bronze (warm cache → benchmark → build, RAM-capped) | `scripts/sec_filings/run_silver.sh all <bronze> <out>` |
| Query Silver with SQL | `uv run python scripts/sec_filings/query_silver.py scripts/sec_filings/queries/item_1a.sql --data-dir <silver>` |
| RAG chunks → embeddings → Qdrant | `scripts/native_rag/build_chunks.py`, `build_embeddings.py`, `load_qdrant.py` |
| GraphRAG layer 1 (no LLM) | `uv run python scripts/graph_rag/build_layer1.py --data-dir <silver> --gold-dir <gold>` |
| GraphRAG layer 2 → Neo4j | `scripts/graph_rag/build_layer2.py` (`--export-screen`, then `--screen-scores`), `load_neo4j.py` |
| Search / answer | `uv run python scripts/rag/search.py "question"`, `scripts/rag/ask.py` (`--metrics-gold-dir`, `--graph-url`) |
| Evaluate | `scripts/evals/eval_retrieval.py`, `eval_answers.py` (frozen sets in `evals/sets/`) |

## Development

```bash
make check   # ruff format + lint, mypy strict, vulture, jscpd, pytest (~9 min, offline)
```

CI (`.github/workflows/ci.yml`) runs the same steps on every push to `main` and every pull request.

Full commands, measurements and known traps: [`AGENTS.md`](AGENTS.md).

## Layout

```
src/data_pipeline/
  connectors/   external sources (SEC EDGAR, iShares)
  contracts/    per-table schema and validation (Silver, Gold)
  transforms/   pure parsing and extraction (HTML, SEC header, XBRL, RAG chunks, graph)
  pipelines/    Bronze, Silver and Gold stages (read → build → validate → write in batches)
  storage/      Bronze, Iceberg, table specs
  quality/      Bronze checks, Silver/Gold audits
src/llm/        one interface for chat, embedding, rerank (OpenAI, Anthropic, Gemini, vLLM…)
src/rag_engine/ embedding, Qdrant indexing, retrieval, graph (Neo4j), answer generation
src/evals/      eval set sampling, checks, retrieval and answer metrics
config/         LLM profiles, GraphRAG rules, relation schema, risk taxonomy
notebooks/      Kaggle GPU notebook (GLiREL screen)
docs/           data models, plans, reports
scripts/        CLI entry points
tests/          unit + integration (offline, fake SEC fixtures, fake LLMs)
```
