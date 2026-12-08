# GraphRAG layer 2: spec (2026-12-07, approved)

Relations from filing text (customers, suppliers, competitors, deals, officers, lenders, lawsuits, related parties, guarantees, investments, risk exposure), each tied to a verbatim quote, a chunk and a filing. Context: `docs/reports/graphrag_results.md` §5, §8, §9 steps 3–5. Layer 1 (`docs/data/graph_rag_model.md`) stays the deterministic base.

## 1. Approach

Information-extraction pipeline with master data and provenance (the data-vendor pattern), not "LLM returns a graph per chunk" (Microsoft GraphRAG, Neo4j LLM Graph Builder: recall not measurable, duplicate entities, run-to-run drift). Mentions are found first, every candidate pair gets an explicit answer (relation, `OTHER` or `none`), a cheap model screens pairs and an LLM handles the hard ones.

- One pipeline; scale (companies, sections) and schema are config (`config/graph_rag_layer2.toml`).
- Data: the 500-company Silver/Gold on the DATA drive (`/media/bee/DATA/02_projects/LexiFin/data/{silver/sec_filings,gold}`), layer 1 already built there; phases select companies with `--companies`.
- No Gemini; no Claude as extractor, verifier or judge.

## 2. Phases (same code, larger input)

| Phase | Scope | Exit gate |
|---|---|---|
| 3a Pilot | 5 companies (Apple, Amazon, NVIDIA, Alphabet, Microsoft: same as local `data/`, comparable with earlier runs) | schema test passed (§3.1); quote valid ≥ 0.95; precision ≥ 0.90; recall measured; cascade config chosen |
| 3b Slice | 50 companies (semiconductors, hardware, banks) | entity false merge ≤ 0.02; graph questions better than native |
| 3c Full | 500 companies | 3b passed, cost measured and accepted |

## 3. Schema

### 3.1 Derivation (deductive, then tested)

The schema is derived, not chosen: `docs/plans/graphrag_layer2_schema_derivation.md` (~110 requirement rows with sources). The config is the output of that table: each relation entry lists the derivation row ids that generate it (`sources = ["K101c1i-b", "A280-10-50-42", …]`), so every type traces back to a rule.

- Premise 1: filing content is bounded by an enumerable list of disclosure requirements (Reg S-K items for 10-K/10-Q, Form 8-K Items 1.01–9.01, Reg S-X, ASC topics whose notes name counterparties); anything else is voluntary text.
- Premise 2: layer 2 holds relations only (filer ↔ another identifiable entity; amounts are attributes) and only what layer 1 does not already hold in structured form.
- Procedure, for every requirement: Q1 does it link the filer to another identifiable entity (no → attribute, excluded); Q2 is the link already structured in layer 1 (yes → layer 1); Q3 other end's type and the filer's role → triple (subject type, role, object type). Requirements giving the same triple merge into one relation type; differences become qualifiers.
- Consequences: types are disjoint by construction (one triple each); complete for mandated disclosure (every requirement enumerated); node types are the ranges of the kept relations.
- Test (voluntary text cannot be proven): open extraction on ~300 stratified chunks, clustered and mapped to the schema; gate `OTHER` ≤ 10% and inter-annotator kappa ≥ 0.7 (user + agent, ~100 relations); type pairs with kappa < 0.7 are merged or redefined.
- Evolution: the LLM tier may answer `OTHER: <phrase>`; after each phase `OTHER` phrases are clustered; a cluster above threshold is derived through the same three questions, approved by the user, and bumps the extractor version.

### 3.2 Derived schema

Node types: `Company` (any organization incl. government bodies, banks, funds; CIK when public), `Person`, `Product`, `Geography` (layer-1 `geo:*` IDs), `RiskCategory`, `Agreement`, `LegalCase`; `Segment` only as a target of `ACQUIRED`/`DIVESTED`, IDs from layer 1.

| Relation | Domain → range | Qualifiers (must appear in the quote) | Main sources |
|---|---|---|---|
| `CUSTOMER_OF` | Company → Company | kind (commercial/government), revenue share | S-K 101(c), ASC 275/280, 8-K 1.01 |
| `SUPPLIER_OF` | Company → Company | what is supplied | S-K 101(c)(1)(iii), ASC 275, 8-K 1.01 |
| `COMPETES_WITH` | Company ↔ Company | market | S-K 101(c)(1)(ii) (naming optional) |
| `ACQUIRED`, `DIVESTED` | Company → Company/Segment/Product | date, amount, counterparty, status | 8-K 2.01, ASC 805, ASC 205-20, S-X 3-05 |
| `SUBSIDIARY_OF` | Company → Company | jurisdiction, kind | S-K 601(b)(21), ASC 810 (EX-21 parse preferred) |
| `LENDER_TO` | Company → Company | facility, amount, status | 8-K 1.01/2.03/2.04, S-K 303 |
| `OFFICER_OF`, `DIRECTOR_OF` | Person → Company (incl. past employers) | title, start/end, status, committee | S-K 401/407/408, 10-K signatures, 8-K 5.02/5.07 |
| `OFFERS` | Company → Product | – | S-K 101(c)(1)(i) |
| `OPERATES_IN` | Company → Geography | kind (property/operations/reserves) | S-K 102, 1200, 1300, ASC 275 |
| `PARTY_TO` | Company/Person → Agreement/LegalCase | role, kind, status | S-K 103, 601(b)(10), 8-K 1.01/1.02, ASC 450/808 |
| `EXPOSED_TO` | Company → RiskCategory | taxonomy code | S-K 105/106/305, 8-K 1.05 |
| `RELATED_PARTY_OF` | Person/Company → Company | basis, transaction, amount | S-K 404(a), ASC 850, 8-K 5.02(c)/(d) |
| `GUARANTEES` | Company → Agreement/Company | obligation, max amount | S-X 13-01, Ex. 22, ASC 460, 8-K 2.03 |
| `INVESTS_IN` | Company/Person → Company | kind (equity_method, beneficial_owner, control, vie, private_placement), % | ASC 323, S-K 403, 8-K 5.01 |
| `FAMILY_OF` | Person ↔ Person | relationship | S-K 401(d) (kept in 3a, dropped if near-zero) |

Defaults for the open questions: government bodies stay `Company`; multiemployer plans excluded; `REGULATED_BY` decided by the `OTHER` rate (added 2026-12-08, derivation O4); no auditor-change history (DEI per year). To layer 1 (deterministic): `AUDITED_BY` and listing exchange from DEI. Proxy caveat: Part III may be incorporated from DEF 14A (not in the corpus), so beneficial owners and related parties have low recall.

Rules (pilot 27/11 errors): own products are `OFFERS`, never `SUPPLIER_OF`; generic markets are not Segments; no relation without a sentence stating it.

Risk taxonomy (~50 two-level codes, `config/graph_rag_risk_taxonomy.toml`): risk-factor headings of the 500 companies embedded and clustered, cluster names drafted by `chat.extract`, mapped to SASB-style categories; the user reviews the list.

## 4. Pipeline

**0. Input.** Gold `native_rag.chunks`, `chunk_kind = text`. Core sections: `business`, `risk_factors`, `legal_proceedings`, `8k_event`, `properties`, `cybersecurity`, `signatures`, `governance`. Filtered sections: `financial_statements`, `mdna`, `ex99`, only chunks matching a relation's narrow keywords (config; e.g. "related part", "guarantee", "equity method", "joint venture", "credit agreement", "indenture", "accounted for N% of", "sole source"). Deduped by text hash (a claim keeps every chunk/filing carrying the text). Sentences from `transforms/native_rag/sentences.py`. Local count for the 5 companies: ~2.9k core texts (~1M tokens) after dedupe.

**1. Mentions (recall first).**
- Gazetteer, Aho–Corasick (`pyahocorasick`): SEC `company_tickers.json` (~10k registrants, from the Bronze universe snapshot), layer-1 companies and members, Silver former names, geo names. A gazetteer hit carries its ID. Short or common-word tickers count only uppercase in parentheses or after an exchange prefix.
- NER: GLiNER (organization, person, product, location, agreement, legal case) for names outside the gazetteer; gazetteer wins on overlap.
- "we / our / the Company / the filer's name" → filer by rule.

**2. Entity linking.** A mention with exactly one gazetteer ID keeps it; others wait for step 6.

**3. Candidate pairs.** (filer, mention) and (mention, mention) within one sentence or a 2-sentence window, kept when some relation's domain/range allows the types. Two relations are not mention pairs: `EXPOSED_TO` (one item per risk-factor/cybersecurity text: filer × text, answer = taxonomy codes) and signature-page officers/directors (name + title lines parsed by rule).

**4. Relation classification (cascade).**
- Screen tier (GLiREL on Kaggle, batch: pairs exported to Parquet, scores imported back): confident `none` → dropped; confident relation needing no qualifier → kept; otherwise → LLM tier. Thresholds in config, tuned in 3a.
- LLM tier (`chat.extract`, `generate_structured`): passage + numbered pairs; per pair `relation | OTHER: <phrase> | none`, direction, qualifiers, quote; plus a `missed` list (pairs the mention step did not find, a recall signal). Relation definitions and examples come from the config.
- 3a runs the LLM tier on every pair to compare screen-only, LLM-only and cascade.

**5. Validation.** Code: quote is a substring of the text (whitespace, quote and dash normalised); both mentions and the qualifiers are in the quote; domain/range; taxonomy code known; failures kept with `reject_reason`. Verify (`chat.verify`): uncertain claims (screen score in the middle band, screen/LLM disagreement) + 10% random sample, yes/no + reason.

**6. Entity resolution.** Splink (Fellegi–Sunter on DuckDB) over mentions without an ID: blocking on normalised-name prefix, comparisons on name (Jaro-Winkler), embedding cosine, co-mentioned companies; EM-estimated weights; constraints (different CIKs never link, same ticker always links, persons only within one company); middle band adjudicated by `chat.verify`; the top ~200 merges by edges affected go to the user, whose decisions are kept in `config/graph_rag_layer2_overrides.csv`. Layer-1 anonymous members (e.g. "Customer A") are named when a sentence does.

**7. Edges.** One row per (subject, relation, object): `first_seen`, `last_seen` (filing period), supporting filings, best claim, latest qualifiers, confidence `1 − ∏(1 − p_i)` over distinct texts.

## 5. Storage, version, audit (minimal)

Gold `graph_rag.*`, 4 tables:

| Table | Grain | Built |
|---|---|---|
| `claims` | 1 candidate pair (or `EXPOSED_TO` item) with its verdict: relation / `OTHER` / `none`, quote, qualifiers, mentions (text, type, ID), text hash, chunk/filing ids, period, tier scores, verify verdict, reject reason | incremental by text hash (LLM calls are the cost) |
| `entities` | 1 resolved entity (ID, type, name, CIK if any) | rebuilt each run |
| `entity_aliases` | 1 surface name of an entity | rebuilt each run |
| `edges` | 1 (subject, relation, object) | rebuilt each run |

- Mentions and pairs are scratch Parquet under `--work-dir` (recomputable; GLiNER output cached there), not Gold tables.
- One version: `extractor_version` = hash of schema config + prompts + model ids, stored as a table property of `claims`. A mismatch stops the run with "purge `graph_rag.claims` and rerun" (as `native_rag.chunks`). LLM replies are also cached by `src/llm`, so a rerun after a purge costs only the changed calls.
- Audit (FAIL): duplicate keys; quote not in its text; domain/range violation; edge without a claim. Coverage report: claims per relation and section, `OTHER` share, rejects by reason, tokens.
- Risk taxonomy and overrides live in config, not tables.

## 6. Neo4j

Server on this machine (Docker container `neo4j_local`, Bolt `7687`), data directory on the DATA drive (`/media/bee/DATA/02_projects/LexiFin/neo4j`, next to `qdrant_storage`); the code uses the `neo4j` Python driver as a client. URL/user/password in `.env` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`). The drive is exFAT (owner fixed to uid 1000): the container runs with `--user 1000:1000`. Neo4j is a serving copy rebuilt from Gold by `load_neo4j.py` (idempotent `MERGE` by ID, unique constraints), so a drive drop costs a reload, not data. Loaded: companies, layer-1 edges, entities, layer-2 edges with `best_chunk_id`; claims stay in Gold.

## 7. Serving

`QueryPlan.relations` (only with `--graph-url`, like `metrics`): relation types, entities, risk codes, sector. Parameterised Cypher templates (no LLM-written Cypher): customers/suppliers of X, suppliers shared by X and Y, companies in sector S exposed to risk R, acquisitions of X, people who are officers/directors at X and Y, related parties / guarantees / investments of X. Results become passages (corpus `graph`) quoting the claim and linking the filing, after metric passages and before native passages; native always runs; one generator.

## 8. Evaluation (deterministic first, no RAGAS)

- Extraction precision: gold set 300–500 claims stratified by relation and section; the user grades ~100, an agent the rest, the user spot-checks.
- Recall (primary): every relation in ~50 random texts annotated by hand; mention recall ≥ 0.9 on the same texts.
- Recall (secondary): capture–recapture (N ≈ n₁·n₂/m), screen tier vs LLM tier.
- Entity resolution: false / missed merges on a labelled pair sample.
- Graph questions (~120): answers computed from the graph and checked by hand, scored by set F1 / exact match, with and without the graph.

## 9. Models, hosts, dependencies

Profiles in `config/llm_profiles.toml` (`chat.screen` → `chat.extract` → `chat.verify`); URL/key in `.env` as `CHAT_<NAME>_BASE_URL` / `_API_KEY`. The user opens each when the milestone needs it.

| Needed at | Model / tool | Profile / env | Runs on |
|---|---|---|---|
| M1 schema test, taxonomy names; M3 LLM tier | gpt-oss-120b, effort low | `chat.extract` | Cerebras or Groq free tier |
| M1 clustering; M4 linkage | Qwen3-Embedding-0.6B | `embedding.default` | vLLM on Kaggle |
| M2 NER | GLiNER `urchade/gliner_large-v2.1` | — (optional dependency group `graph`, pulls `torch`) | local CPU (3a), Kaggle (3b/3c) |
| M3 verify; M4 adjudication | qwen-3.8-27b (kept if agreement with the user's labels ≥ 0.9) | `chat.verify` | Cerebras |
| M3 screen tier | GLiREL `jackboyla/glirel-large-v0` (NuExtract via `chat.screen` only if chosen) | — | Kaggle notebook |
| M5 graph | Neo4j server + `neo4j` driver | `NEO4J_*` | local Docker, data on DATA drive |
| M5 serving | gpt-oss-120b | `chat.query`, `chat.generator` (existing) | Cerebras |

Dependencies: `pyahocorasick`, `splink`, `neo4j` (main); `gliner` (optional group `graph`, so CI and tests need no `torch`).

## 10. Milestones and files

| Milestone | Work | User checkpoint |
|---|---|---|
| M1 | schema config, input selection, schema test, risk taxonomy draft | review `OTHER`/kappa report and taxonomy |
| M2 | gazetteer, mentions, pairs | annotate ~50 texts (relations + mentions) |
| M3 | extraction, validation, verify, GLiREL notebook, three configurations | grade ~100 claims; choose cascade |
| M4 | resolution, edges, audit | review ~200 merges |
| M5 | Neo4j load, relation retrieval, graph question set, eval | decide on 3b |
| side | layer 1: `AUDITED_BY`, listing exchange from DEI | – |

Files (new unless marked):
- Config: `config/graph_rag_layer2.toml`, `config/graph_rag_risk_taxonomy.toml`, `config/graph_rag_layer2_overrides.csv`.
- `src/data_pipeline/`: `contracts/graph_rag/layer2.py` (Arrow schemas), `storage/graph_rag/tables.py` (table specs), `transforms/graph_rag/{schema,inputs,gazetteer,mentions,pairs,extraction,validation,verification,resolution,edges}.py`, `pipelines/graph_rag/layer2.py` (stages, resume, screen export/import), `quality/graph_rag/layer2_audit.py`, `pipelines/graph_rag/layer1.py` (modified: DEI edges).
- `src/rag_engine/`: `graph/neo4j_store.py`, `retrieval/relations.py`; `retrieval/{query,retriever,factory}.py` (modified).
- Scripts: `scripts/graph_rag/{probe_schema,draft_risk_taxonomy,build_layer2,load_neo4j}.py`; `notebooks/kaggle/graph_rag_screen.ipynb`.
- Eval: `src/evals/{extraction_eval,graph_eval}.py`, `scripts/evals/{eval_extraction,eval_graph}.py`, `evals/sets/{extraction_v1,graph_v1}/`.
- Tests (fake LLM/NER, no network, no `torch`): `tests/unit/graph_rag/test_{layer2_schema,inputs,gazetteer,mentions,pairs,validation,resolution,edges}.py`, `tests/integration/graph_rag/test_layer2_pipeline.py`, `tests/integration/rag_engine/test_retrieval.py` (modified).
- Docs: `docs/data/graph_rag_model.md` (layer 2 section), `AGENTS.md` (commands), `docs/reports/graphrag_results.md` (results).

## 11. Resources (Dự kiến)

LLM-only upper bound (reasoning low): 3a ~3M in / ~1.3M out tokens; 3b ~30M / ~14M; 3c ~0.3B / ~0.13B. The cascade sends only the uncertain share to the LLM; measured in 3a. Cerebras free tier (~1M tokens/day/model) covers 3a in ~3–4 days; Groq (also gpt-oss-120b) adds quota by swapping `chat.extract` URL/key. Schema test < 1M tokens; taxonomy naming < 0.2M.

## 12. Out of scope

Layer 3 group summaries; EX-21/EX-22 parsing (needs a Silver stage); proxy statements (DEF 14A not in Bronze).
