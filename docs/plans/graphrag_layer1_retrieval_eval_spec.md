# GraphRAG step 2b: layer-1 retrieval + graph eval set (spec)

Status: approved for implementation 2026-12-15, revised after an adversarial review
the same day. Part 0 is binding and overrides the appendices wherever they disagree
(the superseded passages are listed at the end of Part 0). Appendix A = retrieval
design, Appendix B = eval design. Data facts: the 5-company layer-1 profile
(summarised in A §7 and B "Design rules").

## 0. Binding decisions

### Shared pieces

R1. Corpus constants. `metrics.py` exports `METRICS_CORPUS = "xbrl_metrics"`,
`graph_facts.py` exports `LAYER1_CORPUS = "xbrl_graph"`, `relations.py` exports
`GRAPH_CORPUS = "graph"`; each module uses its constant. The eval's
`STRUCTURED_CORPORA` imports these three. Layer-1 passages: `form="XBRL"`,
`document_type="XBRL graph"`.

R7. Shared universe module (wave 0). `src/rag_engine/universe.py` gets
`CompanyProfile`, `display_name`, `ticker_key`, `latest_snapshot`, `holdings_sectors`,
`load_universe`, `sic_sector` + `_SIC_SECTORS` (from `src/evals/sampling_data.py`) and a
new `company_sector(profile: CompanyProfile | None, sic: str | None) -> str | None`
(`profile.sector or sic_sector(sic)`, today inline in `sampling.py`). `OutsideCompany`,
`_sec_outside`, `outside_companies` stay in `src/evals/universe.py` (they need
`sampling_data.rank`). `rag_engine` never imports `evals`. Callers import from the new
place; no re-export shims. Tests stay in `tests/unit/evals/test_universe.py`.

R20. Shared layer-1 terms (wave 0): `src/rag_engine/layer1_terms.py`, written with tests
before the coding agents start, used by retrieval and eval alike:
- `fiscal_label(period_end: date, end_month: int, offset: int) -> tuple[int, str]`: port
  of layer 1's `fiscal_year`/`fiscal_quarter` macros (fiscal year, `FY` or `Q1..Q3`; a
  3-month period ending at the fiscal year end comes out `FY`). Test: the dates of
  `tests/unit/graph_rag/test_layer1.py::test_fiscal_period_labels`. A comment in
  `layer1.py` points here (the two must stay equal).
- `fiscal_text(fy: int, fp: str) -> str`: `FY2025` / `FY2025 Q2`; `FISCAL_LABEL =
  re.compile(r"^FY\d{4}( Q[1-3])?$")`. `metrics._line` uses it.
- `fiscal_window(end_month, offset, year, period, slack_days) -> Span(start, end)` (A §4.1,
  moved here). The quarter macro rounds to the nearest quarter end, so a quarter window
  holds that quarter's period ends, not every date `fiscal_label` maps to it.
- `FY_END_METRICS = ("revenue", "net_income", "total_assets")`;
  `fy_period_end(ends: Mapping[str, date], end_month, offset, year) -> date`: the
  `period_end` of the first FY total metric present in `ends`, else
  `fiscal_window(end_month, offset, year, "FY", 0).end`.
- `covers(first: date, last: date, end: date, slack_days: int = 15) -> bool`.
- `item_code(text: str) -> str | None`: first `(\d{1,2})\.(\d{1,2})` → `f"{a}.{int(b):02d}"`
  (`Item 5.2` and `5.02(c)` → `5.02`); `EVENT_ITEMS: Mapping[str, str]` (code → official
  title, 1.01 … 9.01). Both sides normalise stored and asked items with `item_code`.
- `ALIASES_PATH = config/graph_rag_aliases.csv` (A §2.3 rows, wave 0) and
  `load_aliases(path=ALIASES_PATH) -> tuple[Alias, ...]` (`Alias(kind, alias, target)`). Eval
  `GEO_ALIASES`/`AUDITOR_SHORT` are derived from it (geography rows whose target is
  `geo:country:XX`, auditor rows), not typed twice.

R21. Gold fixture writer (wave 0): `tests/layer1_support.py` with
`write_layer1_gold(gold_dir, **rows_per_table)` through the `LAYER1_TABLES` specs. Both
`test_graph_facts.py` and `graph_world.py` use it.

### Periods

R2. Member predicates with an asked period (segments / products / geographies): a
member qualifies when it has a `metric_values` row (revenue first, else any metric)
whose label matches the asked label (`metrics.matches`); no row in that period means it
does not qualify. Edge overlap is used only without an asked period (latest) and for
kinds without values. For a quarter ask, R2/R3 use that quarter's end. The eval's "yes"
uses the same rule (B §2.3).

R3. Auditors / exchanges with an asked period: an edge qualifies when
`covers(first_period_end, last_period_end, fy_period_end(...))` (R20; `ends` from the
company's FY total rows in `MetricTable`). The eval calls the same two functions.

R4. Fiscal labels on every period-scoped line (format in R19).
- Member lines: `first FY | last FY` = min / max `fiscal_year` of the member's FY value
  rows (any metric; `–` if none). Auditor / exchange lines: `fiscal_text(fiscal_label(...))`
  of first and last period end.
- Every company-facts line has an `asked` cell: the asked label(s) the row qualifies for
  under R2/R3, comma-joined, `–` when nothing was asked or the row does not qualify.
- Cohort rows carry `fiscal period` (the asked label, or the label used).
- Eval: `member_first_seen` / `member_last_seen` = min / max FY with an FY value row of
  the member (any metric), with B's margin rules; `auditor_change` period = label of the
  new edge's first period end. B's `fiscal_period_ends` is replaced by `fiscal_label`.

R18. Relative time.
- `newest_fy(cik)` = max FY with an FY total `revenue` or `net_income` row (Gold has no
  filing dates). `as_of` must be ≥ the max `period_end` in Gold.
- Single company: relative-eligible only when `newest_fy == fiscal_label(as_of, m, o)[0] - 1`
  (matches the retriever, which counts quarters since the newest filing).
- Cohort: only when the asked FY == `as_of.year - 1` and every cohort company's
  `newest_fy` equals it.
- 8-K: the corpus's last filing date = max `filing_events.filing_date`.
- B §2.4 `fiscal_calendar` tag: `fiscal_year_end_month != 12` (layer 1 already shifts
  dates back 15 days, so month 1 means late January).

### Eval set and answers

R5. Dropped templates: `top_company_attribute`, `referenced_filing`,
`companies_net_loss`, `sector&size` cohorts. Quotas (total 120):
- relation 30: auditor_of 5, exchanges_of 3, segments_of 5, geographies_of 4, products_of 4, member_value 5, filed_items 4;
- aggregation 25: companies_in_country 8, companies_by_auditor 6, companies_filed_item 7, companies_on_exchange 4;
- ranking 20: cohort_top 12, named_ranking 8;
- multi_hop 25: shared_auditor_peers 9, auditor_and_country 8, filter_then_rank 8;
- temporal_change 20: metric_trend 8, member_first_seen 5, member_last_seen 3, auditor_change 4.
The eval reads neither `filing_references` nor Silver `filings`: `GraphTableName` has
only the 6 layer-1 tables, `ItemKind` has no `filing`, `exact_needs_hops` is dropped,
`read_graph_tables(gold_dir)` takes no Silver dir.

R6. Cohorts: `sector:<GICS>`, `sic:<4 digits>`, `sic2:<2 digits>`; retrieval kinds
`sector` and `industry` (SIC prefix) mean the same. Sectors on both sides come from
`company_sector` (R7). Cohort members = `is_universe` companies on both sides (no extra
co-registrant filter). Eval runs pass `--universe-bronze-dir`; the run config records it (R13).

R17. Answer items per template.
- `value` shape = exactly 1 non-hop item.
- `filter_then_rank`: ONE company item carrying `value`/`unit`/`period` (the X revenue).
  Named = company named; `answer.exact` also needs the amount stated.
- `auditor_change`: old and new auditors are `hop=True` items (each `period` = label of
  its edge's end / start); the answer is one `period` item.
- A `period` item's `rows[0]` is the member or auditor row it is about. Named in an
  answer = the year with a fiscal word or alone (B §4.1). Covered = R19 rule (c).
- Company items with a `value` (rankings, `filter_then_rank`) use the amount as their
  coverage token; set company items use the predicate (R9).
- Anchors (companies named in the question) are left out of `GraphAnswer.cohort`, and
  `wrong_named` never counts a company in `task/question.companies`.

R9. `params["predicate"]` = `|`-joined `country:<ISO>`, `auditor:<member_id>`,
`exchange:<member_id>`, `item:<code>`. Tokens: country = geo CSV name + `GEO_ALIASES`
(+ `GEO_VI` in answers only); auditor = display name + `AUDITOR_SHORT`; exchange = display
name + DEI code; item = code (+ key phrase in answers only). With several predicates,
every one must be on the same line. `rank(seed, json.dumps(params, sort_keys=True))`.

R22. Name matching (answers and passages): whole words only. A name's tokens joined by
`[^a-z0-9]*` and wrapped in `(?<![a-z0-9])…(?![a-z0-9])`, on `_fold` text with `đ/Đ`
mapped to `d` first (as `checks.mention_positions`). So "Linked In" = "LinkedIn" still
holds, while "Mac" does not match "macroeconomic". `GEO_VI` names match on the unfolded
text, case-sensitive, whole words; the short ones (`Anh`, `Úc`, `Đức`, `Pháp`, `Ý`, `Nga`)
count only as `Vương quốc Anh`, `Anh Quốc`, `nước Anh`, `nước Úc`, `nước Đức`, `nước Pháp`,
`nước Ý`, `nước Nga` (or the English name).

R19. Passage text contract (W1 writes, W4 parses).
- Line = cells joined by `" | "`. The first line under any free-text preamble is a
  header with fixed cell names:
  - company facts, member kinds (auditors, exchanges, segments, products, geographies):
    `member | node | role | first fact period end | last fact period end | first FY | last FY | filings | value | asked`;
  - `events_8k`: `filing date | item | item title | filing`; `profile`: as A §4.2;
  - cohort: `company | SIC | sector | <one cell per condition> | fiscal period | value`;
  - ranking: `rank | company | SIC | <one cell per condition> | metric | fiscal period | period | value | unit | concept`.
- Company-facts and events passages are per company with `cik` set; cohort and
  ranking passages have `cik=""` and name the company only in the `company` cell:
  `display_name(SEC name)` + ` (TICKER)` when a ticker is known. Fiscal labels via
  `fiscal_text`; `–` = none. Condition cells hold the evidence (A §4.3: member names,
  `same as X: <auditor>`, `5.02 ×3 (...)`).
- `item_covered` on a structured passage, one line must:
  (a) have the subject company: passage `cik`, else the `company` cell only (never
      `names_company` over the whole line: ticker `DE` would match `geo:country:DE`);
  (b) contain the item token (whole words, R22) and, for a set company item, every predicate token;
  (c) period: the item's fiscal label is in the `asked` or `fiscal period` cell, or for
      an auditor/exchange item the label lies within `first FY..last FY`; a `period` item
      needs its value as the `first FY` or `last FY` cell of a line naming its member/auditor.
- Text passages (any other corpus): (a) by `cik`, (b) over the whole text, no period
  check. Amounts in text passages also try `decimals` `-6` and `-3` (tables in millions
  / thousands); structured lines keep `None`.

### Retrieval

R8. `--no-text` → `Retriever(..., text_search: bool = True)` argument (not a
`RetrieverSettings` field, so stored settings and `--resume` stay unchanged). Off:
companies and the plan are still resolved (Qdrant company directory still needed), metric /
layer-1 / graph passages still added; no chunk search, rerank or expansion; a note says so.

R11. List size: a cohort call gets at least `MIN_COHORT_SHARE = 20` detail lines; company-
facts calls get `max(MIN_SHARE = 5, (MAX_ROWS - 20) // n)` each (the total may pass
`MAX_ROWS = 60`; the cohort's 20 wins). Ranked cohorts show ≥ `rank_limit + 3` rows.

R12. `RetrievalResult.plan` includes `company_facts`, `cohort` (dicts), `rank_order`,
`rank_basis`, `rank_limit`. `retrieval_eval.result_row` copies them by hand (it builds the
plan dict itself); readers use `.get`.

R14. Display names: `Layer1Graph.from_gold(..., profiles: Mapping[str, CompanyProfile] | None)`.
The name is always `display_name(SEC name)`; tickers from the profile, else `CompanyIndex`
(`t.companies.companies`, no `companies.py` change).

R23. Retrieval kinds kept: `profile`, `auditors`, `exchanges`, `segments`, `products`,
`geographies`, `events_8k`, `sector`, `industry`. Dropped (noisy, untested, layer 2 covers
them): `customers`, `acquisitions`, `investees`, `legal_entities`, `legal_cases`,
`counterparties`, `parties`.
- `geographies` with names: the rows are the company's edges to the resolved members,
  whatever the edge (Apple's "Japan" segment counts).
- `wanted_labels(years, periods, calendar) -> list[str]` (public, in `metrics.py`).
- Prompt: with `layer1=True` the metrics line ends with "…; for a segment, product or
  region figure give the metric too (Japan revenue -> revenue)" instead of saying metrics
  are empty; without the flag the text is byte-identical.
- 8-K `filed_months`: expanded to the contiguous min..max range before matching.

### Runs and code rules

R26. No new dependency. `runs.paired_compare` = seeded sign-flip randomization test in
numpy (10,000 draws, seed 0, two-sided p), used by `eval_answers.py --compare` only
(`eval_retrieval.py --compare` keeps ranx).

R10. The graph set lives in `evals/sets/v2/graph/`; `evals/sets/v2/questions.jsonl` stays
byte-identical. Round-trip test covers `v1.2/questions.jsonl`, `v2/{questions,tasks}.jsonl`,
`v2/extra/tasks.jsonl` (`v1/`, `v1.1/` do not round-trip today and are not tested).

R13. Run configs: `runs.structured_config(args)` records `metrics_gold_dir`,
`layer1_gold_dir`, `universe_bronze_dir` (resolved absolute paths), `graph_url` (bool),
`text`; the keys join both scripts' `RESUME_KEYS`. A key absent from the old config is
unknown and not compared, so existing runs (the paused answer eval 116/310) still resume.

R15. Layer 1 Gold is not rebuilt or changed (A §10 stays out of scope), except the comment of R20.

R16. Code rules: English, terse comments; no `noqa` / `type: ignore`; mypy strict; unit
tests on synthetic rows (no network, no `data/`); agents list script-only names for
`vulture_whitelist.py` in their report and the coordinator edits it (wave 3). Agents run
only their targeted tests (RAM), never the full suite.

R24. Memory: `read_graph_tables` holds ~526k metric rows as NamedTuples (~430 MB);
ad-hoc runs on 500-company Gold go under `systemd-run ... MemoryMax`. B renames its metric
row to `ValueRow` (no clash with `metrics.MetricRow`).

R25. `fy_source_filing` is the vintage that wins in layer 1 (often the FY t+2 10-K). A
member-set candidate is rejected when any usable FY t row of that label has a
`source_filing_id` ≠ `fy_source_filing`.

Superseded in the appendices (do not implement): A §0 `_matches`; A §1 imports from `src.evals.*` and the `display` argument; A §2.1 dropped
kinds; A §4.2 table headers (R19 wins); B §0 Configs row and "v1.x round-trip"; B §1.1
`filings`/`filing_references`/`filing`; B §1.2 `exact_needs_hops`; B §2.2 `ReferenceRow`,
`FilingRow`, `fiscal_period_ends`, `references`/`filings`/`co_registrant_ciks` fields,
`read_graph_tables(gold_dir, data_dir)`, `newest_fy(..., as_of)`, the "60 MB" estimate;
B §2.7 quotas; B §4.1 substring matching, `filing` items and the `STRUCTURED_CORPORA`
values; B §5 scipy, `structured_config` keys, `RetrieverSettings.text_search`, run
commands (add `--layer1-gold-dir $GOLD --universe-bronze-dir $BRONZE`); B §6.1/§6.6
corpus `graph_layer1`, `form="graph"`, `graph_query`; B §7 scipy; B §8
`test_referenced_filing_unique_description` and the duplicated exhibit description.

## Work split (files are disjoint inside a wave)

Wave 0 (coordinator): R7 move, R20 `layer1_terms.py` + tests + alias CSV, R21 fixture
writer, the `layer1.py` comment.

Wave 1, in parallel:
- W1 retrieval core: `src/rag_engine/retrieval/graph_facts.py` (resolver, `Layer1Graph`,
  `FactAsk`, `CohortFilter`, `Layer1Request`, passages per R19), `metrics.py` (`MetricRow`,
  `number`, `MetricTable.value`, public `matches`/`wanted_labels`, `METRICS_CORPUS`,
  `_line` via `fiscal_text`), `relations.py` (`GRAPH_CORPUS` only), tests
  `tests/unit/rag_engine/test_graph_facts.py`, `test_metrics.py` additions.
- W2 eval data/sampler: `src/evals/testset.py`, `graph_data.py`, `graph_templates.py`,
  `sampling_graph.py`, `sampling.py` (plan + dispatch), `scripts/evals/sample_testset.py`
  (help), tests `tests/unit/evals/graph_world.py`, `test_testset.py`, `test_graph_data.py`,
  `test_graph_templates.py`, `test_sampling_graph.py`.

Wave 2, in parallel:
- W3 retrieval wiring: `query.py`, `retriever.py`, `factory.py`, tests in
  `tests/unit/rag_engine/test_retrieval_units.py`, `tests/integration/rag_engine/test_retrieval.py`,
  factory test.
- W4 eval scoring: new `src/evals/mentions.py` (moved from `checks.py`: `name_phrases`,
  `company_name`, `names_company`, `mention_positions`, `_name_word`, `_fold`,
  `_company_position`, `in_order`, `asks_lowest`; breaks the `checks` ↔ `graph_match`
  cycle), `graph_match.py`, `checks.py`, `answer_eval.py`, `retrieval_eval.py`, `runs.py`,
  `scripts/evals/{check_testset,eval_answers,eval_retrieval}.py`, tests `test_graph_match.py`,
  `test_mentions.py` + additions to `test_checks.py`, `test_answer_eval.py`,
  `test_retrieval_eval.py`, `test_runs.py`. Builds R19 passages in its tests by hand from
  the header contract (and one test through `Layer1Graph` from W1).

Wave 3 (coordinator + review agent): `vulture_whitelist.py`, docs (`docs/evals.md` incl.
the lenient text-coverage note, writer prompt v2graph section, `docs/data/native_rag_model.md`
§7 incl. "`--no-text` still needs Qdrant", AGENTS.md lines, `docs/reports/graphrag_results.md`
status), cross-review, `make check`, homepc tests.


---

# Appendix A: layer-1 retrieval design

## 0. Decisions in one screen

| Question | Decision |
|---|---|
| Store | Read the 6 layer-1 tables (`companies`, `members`, `company_members`, `filing_events`, `co_registrants`, plus member rows of `metric_values`) from Gold once at startup with `scan_batches`. Hold them in memory: small Python tuples for ~93k graph rows and an Arrow table for ~248k member values. No Neo4j, no DuckDB. |
| Query shape | Fixed templates whose parameters come from a checked plan. (1) **company facts** about named companies, (2) **cohort**: companies meeting up to 3 AND-ed conditions, optionally (3) **ranked** by a metric. The model never writes a query. |
| Names → members | The model gets **no member list**: there are 24k members, and even one axis has thousands. It picks a **kind** from a closed list and writes **free-text names** in English. A deterministic resolver maps each name to member IDs: alias CSV, then exact compact-name match, then whole-token containment with a negation guard and a genericity cap. 8-K items and sectors are small closed lists and go into the prompt. |
| 2-hop | Composed **in code**: a cohort condition with `like_company` ("the same auditor as Apple") is resolved to X's members, then intersected with the other conditions. Leaving the answerer to join two passages fails for two reasons: the plan cannot know X's auditor in advance, and capped lists cannot be intersected. Only AND, at most 3 conditions, one hop. |
| Placement | Metric passages, then **layer-1 passages** (company facts, then cohort), then layer-2 relation passages, then text. |
| Caps | 60 detail lines in total across layer-1 passages (`MAX_ROWS`). A cohort longer than its share adds a names-only tail of up to 200 names, then "N more". The note says so. |
| Periods | Metrics use the period rules of `metrics.py` (`_matches`). Edges match a period by overlap of [first, last] fact period end with a per-company fiscal window or a calendar span. 8-K events use filing dates, calendar unless the user says fiscal. |
| CLI | New `--layer1-gold-dir DIR`. It implies metrics from the same dir when `--metrics-gold-dir` is absent. `--metrics-gold-dir` alone keeps today's schema, prompt and cache byte for byte, so step-2 eval runs stay reproducible. Optional `--universe-bronze-dir` for GICS sectors. |
| Rules fallback | Keyword rules fill only single-company `company_facts` (auditor, exchange, segment, product, geography, explicit 8-K item code) when layer 1 is on. No cohort or rank without the model; a note says so. |

## 1. Data loaded: `Layer1Graph`

New module `src/rag_engine/retrieval/graph_facts.py` (~450 lines). Unit tests do not need Qdrant.

```python
class Layer1Graph:
    @classmethod
    def from_gold(cls, gold_dir: Path, *, aliases_path: Path = ALIASES_PATH,
                  sectors: Mapping[str, str] | None = None) -> Layer1Graph
    @classmethod
    def from_rows(cls, *, companies: Iterable[Mapping[str, Any]],
                  members: Iterable[Mapping[str, Any]], edges: Iterable[Mapping[str, Any]],
                  events: Iterable[Mapping[str, Any]], co_registrants: Iterable[Mapping[str, Any]],
                  member_values: Iterable[Mapping[str, Any]],
                  aliases: Iterable[tuple[str, str, str]] = (),
                  sectors: Mapping[str, str] | None = None) -> Layer1Graph
    def resolve(self, kind: str, name: str, ciks: Collection[str] | None = None
                ) -> tuple[list[MemberMatch], str | None]        # matches, note
    def company_cik(self, name: str, named: Sequence[tuple[str, str]]) -> str | None
    def passages(self, request: Layer1Request, metrics: MetricTable | None,
                 display: Mapping[str, str] = {}) -> tuple[list[Passage], list[str]]
```

| Table | Columns read | Held as | Size (500 cos) |
|---|---|---|---|
| `companies` | all 8 | `dict[cik, CompanyRow]` | 600 |
| `members` | all 8 | `list[MemberRow]` + indexes (§2) | 24,382 |
| `company_members` | all 6 | `dict[cik, list[EdgeRow]]`, `dict[member_id, list[EdgeRow]]` | 27,008 |
| `filing_events` | all 4 | `dict[cik, list[EventRow]]` sorted by date, and `dict[item, list[EventRow]]` | 40,891 |
| `co_registrants` | all 5 | `dict[filer_cik, list[row]]` | 102 |
| `metric_values` with `member_id IS NOT NULL` | `member_id, cik, metric, fiscal_year, fiscal_period, period_start, period_end, value, unit, concept, value_first_reported, source_filing_id` | one Arrow table sorted by `member_id`, plus `dict[member_id, (start, stop)]` slice index. Rows become `MetricRow`s only for the members a request touches | 247,565 |

- Filter member rows per batch with `pc.is_valid(batch["member_id"])`, then `pa.Table.from_batches(...)`, `take(pc.sort_indices(...))`.
- Estimated RSS under 150 MB. The Arrow table is about 30 MB; the Python tuples are about 93k rows. Estimated load time 2–4 s, based on `MetricTable.from_gold` taking 1.9 s for 262k rows. **Measure both** on the 500-company Gold.
- A missing catalog raises `FileNotFoundError` and a missing table raises `NoSuchTableError`, at startup, like `MetricTable.from_gold`.
- **Universe only.** Cohorts list `is_universe` companies only, so subsidiaries and co-registrants are left out. Company facts work for any CIK.
- **Display names.** Gold names are SEC upper case (`AMAZON COM INC`). Use `display[cik]`, which the retriever builds from the Qdrant company directories (`Target.companies`, the name search already uses). Otherwise use `src.evals.universe.display_name(company_name)`. That is an `evals` import from `rag_engine`. Acceptable, or move `display_name`/`sic_sector`/`load_universe` to `src/rag_engine/retrieval/universe.py` and re-export them from `src/evals/universe.py`. Decide at review.
- **Sector (GICS), not in Gold.** `sectors: cik → IVV Sector`. The factory fills it from `--universe-bronze-dir` via `src.evals.universe.load_universe(bronze).sector`, the same source as the v2 eval keys. Any CIK still missing falls back to `src.evals.sampling_data.sic_sector(sic)`. Without the flag, every sector comes from `sic_sector`, and the cohort passage says "sector from SIC (approximate)". Follow-up (§10): store `gics_sector` in `graph_rag.companies` at layer-1 build so the flag goes away.

## 2. Name resolution (free text → member IDs)

### 2.1 Kinds (closed list, `KINDS: Mapping[str, Kind]`)

```python
@dataclass(frozen=True)
class Kind:
    edges: tuple[str, ...]  # company_members.edge values listed for company facts
    labels: tuple[str, ...]  # member labels names resolve against
    facts: bool  # allowed in company_facts
    cohort: bool  # allowed in cohort
    title: str  # passage section_title
```

| kind | edges | name labels | facts | cohort | title (caveat shown to the answerer) |
|---|---|---|---|---|---|
| `profile` | – | – | ✓ | – | SIC, sector, state, fiscal year end, co-registrants (SEC header + DEI) |
| `auditors` | AUDITED_BY | Auditor | ✓ | ✓ | Auditor named on 10-K covers (DEI, years ending after 2021-12-15) |
| `exchanges` | LISTED_ON | Exchange | ✓ | ✓ | Exchanges on 10-K/10-Q/8-K covers (DEI) |
| `segments` | HAS_SEGMENT | Segment | ✓ | ✓ | Reportable segments (XBRL); segment values add up to the company total |
| `products` | SELLS | Product | ✓ | ✓ | Products/services (XBRL); breakdowns overlap, never add them up |
| `geographies` | OPERATES_IN | Geography, Segment | ✓ | ✓ | Countries/regions (XBRL); regions and aggregates overlap |
| `customers` | HAS_CUSTOMER | Customer | ✓ | ✓ | Major customers (XBRL); mostly anonymous (Customer A…) |
| `acquisitions` | ACQUIRED | Acquisition | ✓ | ✓ | Acquisitions (XBRL); dates are fact dates, not deal dates |
| `investees` | INVESTS_IN | Investee | ✓ | ✓ | Equity-method investees (XBRL) |
| `legal_entities` | HAS_ENTITY | LegalEntity | ✓ | ✓ | Legal entities/subsidiaries (XBRL) |
| `legal_cases` | PARTY_TO | LegalCase | ✓ | ✓ | Litigation cases (XBRL); dates are fact dates |
| `counterparties` | HAS_COUNTERPARTY | Counterparty | ✓ | ✓ | Named counterparties (XBRL) |
| `parties` | – (listing: union of the 5 below) | Customer, Investee, LegalEntity, Counterparty, Acquisition | – | ✓ | Any named party (one name such as OpenAI sits under several labels) |
| `events_8k` | – (filing_events) | – (names = item codes) | ✓ | ✓ | 8-K items filed (filing dates) |
| `sector` | – (companies + sectors) | – (names ∈ `SECTORS`) | – | ✓ | IVV GICS sector |
| `industry` | – (companies.sic) | – (names = SIC prefixes) | – | ✓ | SEC SIC code |

- **`people` (HAS_PERSON) is left out.** Its edges come from pay and insider-trading disclosures, start in 2023, are short-lived and have duplicate spellings; it is not an officer roster. Layer-2 `officers_directors_of` covers that question.
- `geographies` name matching also searches Segment members ("Greater China" is Apple's segment), and each line shows the node label so the answerer sees which it is. The company-facts listing for `geographies` stays OPERATES_IN only.
- `EVENT_ITEMS: Mapping[str, str]` is the SEC Form 8-K item list (1.01 … 9.01; 9.01 is not stored but stays in the list for the prompt). It lives in code, and a test ties its keys' format to `\d\.\d{2}`.
- `SECTORS` = the 11 IVV names, with "Communication" as IVV names it, plus "Information Technology", "Health Care", "Financials", "Consumer Discretionary", "Consumer Staples", "Industrials", "Energy", "Materials", "Utilities" and "Real Estate".

### 2.2 Normalization

```python
def name_keys(text: str, *, camel: bool) -> tuple[tuple[str, ...], str]:
    """(tokens, compact) of a name: NFKD→ASCII; camel-case split only when
    `camel` (XBRL local names: GreaterChinaSegmentMember); '&'→' and ';
    lowercase; tokens = [a-z0-9]+; drop trailing noise tokens repeatedly
    (member(s), segment(s), revenue(s), inc, incorporated, corp, corporation,
    llc, ltd, limited, plc, co, company, pbc, and the split forms l l c);
    drop a leading 'the'. compact = ''.join(tokens)."""
```

Each member is indexed under:
- `display_name` with `camel=False`, so "iPhone" stays one token, `iphone`;
- every `local_name`, with `camel=True` for XBRL vocabularies and `camel=False` for `dei` raw spellings;
- for standard geography, also its code (`CN` → `cn`);
- for exchanges, also its DEI code (`exchange:NYSEArca` → `nysearca`).

Two indexes: `compact → [member idx]` and `token → {member idx}`.

Compact matching absorbs bad label splits: "Open AI Group PBC" → `openaigroup`, "Linked In Corporation" → `linkedin`.

### 2.3 Alias CSV `config/graph_rag_aliases.csv`

The file holds data, not code. Header `kind,alias,target`. A target is either a member ID (shared nodes) or a replacement name.

```
geographies,UK,geo:country:GB
geographies,Britain,geo:country:GB
geographies,PRC,geo:country:CN
geographies,Mainland China,geo:country:CN
geographies,USA,geo:country:US
geographies,US,geo:country:US
geographies,Korea,geo:country:KR
geographies,Holland,geo:country:NL
geographies,International,geo:us-gaap:NonUsMember
geographies,Outside the United States,geo:us-gaap:NonUsMember
geographies,Foreign,geo:us-gaap:NonUsMember
auditors,Deloitte,auditor:pcaob:34
auditors,EY,auditor:pcaob:42
auditors,Ernst & Young,auditor:pcaob:42
auditors,PwC,auditor:pcaob:238
auditors,KPMG,auditor:pcaob:185
exchanges,NYSE,exchange:NYSE
exchanges,Nasdaq,exchange:NASDAQ
products,AWS,Amazon Web Services
segments,AWS,Amazon Web Services
```

- Aliases match on the query's compact form within the kind. `parties` reads the aliases of all its labels.
- Test: every member-ID target matches `^(geo:(country|stpr|srt|us-gaap):|auditor:(pcaob|name):|exchange:)`, and every geography target code exists in `config/graph_rag_geo_names.csv` or is an srt/us-gaap local name.
- Country full names need no alias: they come from the CSV through `display_name`.

### 2.4 Algorithm

`resolve(kind, name, ciks)`:

1. `q_tokens, q_compact = name_keys(name, camel=False)`. If the compact form is empty, return `[]` with the note `"{kind} '{name}': unreadable name"`.
2. Candidate members: label ∈ `KINDS[kind].labels` and role ≠ `anonymous`. When `ciks` is given (company facts with names), keep only members on an edge of those CIKs.
3. **Alias:** a member-ID target gives that member, exact. A name target replaces the query (`q_tokens, q_compact` of the target).
4. **Exact:** members with any name whose compact form equals `q_compact`. Any role except anonymous, so `Non-US` answers "international".
5. **Partial**, only when no exact hit was found within `ciks`; in cohort mode always, and added after the exact hits:
   - every query token (stop words `and`, `of`, `the` removed) is a whole token of one of the member's names;
   - each query token has 3 or more characters, or the query has 2 or more tokens, so `us` never partially matches anything;
   - role ∈ {`entity`, `class`};
   - **negation guard:** reject if the name token right before the first matched token is in `{excluding, except, ex, non, outside, other, rest}`. So "Americas Excluding United States" is not a match for "United States", and "Other Asia Pacific" is not a match for "Asia Pacific".
6. **Genericity cap:** more than `MAX_PARTIAL = 200` partial members → drop all partials and keep the exact hits. Note `"{kind} '{name}': too generic ({n} partial matches dropped)"`.
7. Return `MemberMatch(member_id, exact)` sorted by (not exact, label order in `KINDS[kind].labels`, display name casefold, member_id). No hit gives the note `"{kind} '{name}': no member matched"`.

Examples on the 5-company Gold:

| Query | Result |
|---|---|
| China | `geo:country:CN` (exact), NVIDIA "China Including Hong Kong" (partial), Apple "Greater China Segment" (partial, Segment) |
| Deloitte | `auditor:pcaob:34`, via the alias. Without the alias it would still match partially on `deloitte` |
| iPhone | Apple `Product:iphone` (exact, compact) |
| AWS | Amazon Product and Segment nodes, via the alias name. Both are listed, each with its label |
| Americas | Apple "Americas Segment" (exact after dropping `segment`); Alphabet "Americas Excluding United States" (partial). Both are shown with labels |

Duplicates such as the two Microsoft 365 nodes or NVIDIA's CN and "China Including Hong Kong" are all kept. Each line shows its own dates, which expose renames and splits; nothing is merged at retrieval.

`company_cik(name, named)`: `companies.normalize_name(name)` against the named companies already resolved by the retriever, first equal, then a whole-word prefix either way; then against all Gold companies, unique hits only. Otherwise `None`, with a note.

## 3. Plan fields, prompt, checks, rules

### 3.1 `QueryAnalysis` extras (only when `layer1=True`)

`analysis_model(languages, *, metrics=False, relations=False, layer1=False)` adds:

```python
class FactAskModel(BaseModel):
    kind: str = Field(description="Kind of fact (see list)")
    names: list[str] = Field(
        description="Names narrowing it, or 8-K item codes; empty = all"
    )


class CohortFilterModel(BaseModel):
    kind: str
    names: list[str] = Field(
        description="Names, 8-K item codes, sectors or SIC codes the companies must have"
    )
    like_company: str | None = Field(
        description="Official name of a company whose own values of this kind the companies must share; null otherwise"
    )


extra |= {
    "company_facts": (
        list[FactAskModel],
        Field(description="Layer-1 facts about the named companies"),
    ),
    "cohort": (
        list[CohortFilterModel],
        Field(description="Conditions every listed company must meet"),
    ),
    "rank_order": (
        Literal["none", "highest", "lowest"],
        Field(description="Rank the listed companies by the first metric"),
    ),
    "rank_basis": (
        Literal["company_total", "member_value"],
        Field(
            description="Rank by the company total or by the value of the matched place/product/segment"
        ),
    ),
    "rank_limit": (
        int,
        Field(
            description="How many the question asks for (top 5 -> 5); 0 when not said"
        ),
    ),
}
```

`layer1=True` also forces `metrics=True` (ranking needs metric ids). `strict_json_schema` already handles nested lists of objects (`companies`), `Literal` (`period_basis`) and `str | None` (`ticker`).

### 3.2 `QueryPlan` additions

```python
company_facts: tuple[FactAsk, ...] = ()  # graph_facts.FactAsk(kind, names)
cohort: tuple[
    CohortFilter, ...
] = ()  # graph_facts.CohortFilter(kind, names, like_company)
rank_order: Literal["none", "highest", "lowest"] = "none"
rank_basis: Literal["company_total", "member_value"] = "company_total"
rank_limit: int = 0
```

These are frozen dataclasses in `graph_facts.py`, imported by `query.py` the same way `METRICS`/`RELATIONS` are. `asdict(plan)` in `scripts/rag/search.py` serializes them unchanged.

### 3.3 Prompt addition (`_system_prompt(..., layer1=True)`, after the metrics block)

```
- company_facts: facts about the named companies read from their XBRL and cover
  pages, one entry per kind, with names that narrow it ("Apple's iPhone revenue
  in FY2024" -> products ["iPhone"] plus metrics revenue; "who audits Apple" ->
  auditors []; "8-Ks Apple filed about executive changes in 2024" -> events_8k
  ["5.02"]); empty when none. Kinds:
  - profile: industry (SIC), sector, state of incorporation, fiscal year end, co-registrants
  - auditors / exchanges / segments / products / geographies / customers /
    acquisitions / investees / legal_entities / legal_cases / counterparties / events_8k: <title>
- cohort: only when the question asks WHICH companies (a list, count or ranking)
  meet conditions; every condition they must all meet (at most 3), kind plus names,
  or like_company for "the same <kind> as company X" ('companies audited by the
  same firm as Apple that report revenue in China' -> [{auditors, [], Apple Inc.},
  {geographies, ["China"]}]). Extra kinds: parties (any named customer, investee,
  counterparty, legal entity or acquisition: "companies that disclose OpenAI"),
  sector (names from: <SECTORS>), industry (2-4 digit SIC codes: banks -> 602,
  semiconductors -> 3674, oil and gas -> 13, REITs -> 6798). Empty for questions
  about named companies only.
- names: places as English names (China, Germany, California) or regions as
  filings write them (Europe, Asia Pacific, EMEA, International); audit firms by
  firm name (Deloitte, PwC, Ernst & Young, KPMG); exchanges NYSE / Nasdaq;
  products and segments as the company names them (iPhone, Google Cloud, AWS).
  A firm, exchange, product, place or party is never in companies.
- rank_order: highest / lowest when the question ranks the listed companies by a
  figure (the first of metrics): "top 5 banks by revenue in fiscal 2024" ->
  highest, rank_limit 5, metrics [revenue], cohort [{industry, ["602"]}]; none otherwise.
- rank_basis: member_value when the figure is that of the cohort's place, product
  or segment ("most revenue from China"), else company_total.
- rank_limit: the number asked (top 5 -> 5), 0 when not said.
- 8-K items: <code>: <title> (one line each, EVENT_ITEMS).
- Years or quarters in which 8-Ks were filed are calendar unless the user says fiscal.
```

This text appears only when the flag is on, so prompt and cache are unchanged when it is off (test §9).

### 3.4 Checks (`checked_plan` → new `_layer1_asks(analysis, notes)`)

1. Drop kinds that are not allowed for the field (`Kind.facts` / `Kind.cohort`). Note `unknown company_facts kinds dropped: [...]` (same for cohort).
2. Names: strip, dedupe case-insensitively, drop empty, keep the first `MAX_NAMES = 5` (note when cut).
   - `events_8k`: `item_code(v)`, regex `(\d{1,2})\.(\d{1,2})` → `f"{a}.{int(b):02d}"`, so `Item 5.2` gives `5.02`. The code must be in `EVENT_ITEMS`, else note `unknown 8-K items dropped`.
   - `industry`: `relations.sic_codes()`; unreadable codes are noted.
   - `sector`: case-insensitive match against `SECTORS`, plus aliases "Technology"/"IT" → Information Technology and "Communication Services" → Communication. Unknown sectors are dropped with a note.
3. Repeated kinds in `company_facts` are merged (names unioned).
4. Cohort: a filter with neither names nor like_company is dropped with a note. More than `MAX_FILTERS = 3` keeps the first 3, with a note.
5. Rank:
   - `rank_order != "none"` with no metric → `none`, note `rank needs a metric: dropped`.
   - `member_value` without a cohort filter of kind segments/products/geographies with names → `company_total`, with a note.
   - `rank_limit` clamped to `0..MAX_ROWS`.
   - A rank with no cohort filter ranks the whole universe ("top 10 companies by R&D in 2024"),
     or only the named companies when at least two are named.
6. Names are not checked against Gold here; that would need the graph inside `checked_plan`. The resolver reports misses as notes at retrieval.

### 3.5 Rules fallback

`rule_plan(question, corpora, notes=(), today=None, *, layer1=False)`. With `layer1` true, keyword regexes add `company_facts` entries with no names:

| kind | pattern (case-insensitive) |
|---|---|
| auditors | `\baudit(or|ors|ing firm| firm)\b|kiểm toán` |
| exchanges | `(?<!foreign )\bexchanges?\b(?! rate)|\blisted on\b|niêm yết` |
| segments | `\bsegments?\b|phân khúc|mảng kinh doanh` |
| products | `\bproduct lines?\b|\bproducts?\b|sản phẩm` |
| geographies | `\bgeograph\w*|\bcountr(y|ies)\b|\bregions?\b|khu vực|quốc gia` |
| events_8k | `\bitem\s+(\d\.\d{2})\b` → names [code], only with an 8-K word (`_NAMED_FORMS` 8-K or `_EVENT_TOPIC`) |

- These are used only when the retriever finds a company in the text (`find_in_text`). Cohort and rank stay empty in rules mode; the note is `rules: no layer-1 cohort or ranking`.
- `analyze_query` passes `layer1` into `rule_plan` in both fallbacks (no model, or the model failed).
- Why bother: in v2 dev, 145 of 256 rows fell back to rules.

## 4. Templates

`Layer1Request` (built by the retriever from the plan):

```python
@dataclass(frozen=True)
class Layer1Request:
    companies: tuple[tuple[str, str], ...]  # resolved named (cik, name)
    facts: tuple[FactAsk, ...]
    cohort: tuple[CohortFilter, ...]
    metrics: tuple[str, ...]
    fiscal_years: tuple[int, ...]
    fiscal_periods: tuple[str, ...]
    calendar: bool
    filed_months: tuple[str, ...]
    rank_order: str = "none"
    rank_basis: str = "company_total"
    rank_limit: int = 0
```

`passages()` builds a list of **calls** in this order:
1. one per (fact kind, named company), in plan order;
2. one per `like_company` hop: the company facts of X for that kind, as evidence for hop 1, unless step 1 already covers it;
3. one cohort call, when there is a cohort filter or `rank_order != none`.

`share = max(MIN_SHARE=5, MAX_ROWS // len(calls))`. Each call gets at most `share` detail lines; anything cut is noted, as in `relations.passages`.

### 4.1 Period windows

```python
def fiscal_window(
    end_month: int, offset: int, year: int, period: str, slack_days: int
) -> Window:
    """Dates of a company's fiscal year (FY) or quarter (Q1-Q4). FY `year` ends in
    month E = end_month of calendar year `year - offset`; quarter q ends 3*(4-q)
    months earlier. Window = (month end of the previous period + 1 + slack,
    month end of this period + slack)."""
```

- Indexing: `end_index = (year - offset) * 12 + (E - 1) - 3 * (4 - q)`, with q = 4 for FY; `start_index = end_index - (12 if FY else 3)`.
- This inverts layer 1's labelling formula (`docs/data/graph_rag_model.md`, "Fiscal calendar").
- Checks: NVIDIA (E=1, offset 0), FY2025 → 2024-02-16 … 2025-02-15, which holds 2025-01-26 and Q1's 2024-04-28. Home Depot-like (E=1, offset −1): FY2024 ends Feb 2025.

| What | Asked fiscal | Asked calendar | Nothing asked |
|---|---|---|---|
| Metric values (totals, members) | `metrics._matches` (fiscal labels) | `metrics._matches` (calendar, by period end) | newest FY row (or newest row of the asked periods) |
| Edges (company_members) | overlap of [first, last] with `fiscal_window(..., slack_days=15)` per company | overlap with `search.calendar_span(PeriodAsk(y, p, True))` | any; ordered newest last-period-end first |
| 8-K events | filing_date in `fiscal_window(..., slack_days=0)` (approximate by ≤ 7 days for 52/53-week years) | filing_date in `calendar_span`; `filed_months` win: exact month, no slack | newest first |

Rules shared by all three:
- Several years or periods means the union of their windows. A ranking uses the **latest** asked label only, and notes that.
- Fiscal offsets are already turned into `fiscal_years` by `Retriever._offset_years`. `wants_latest` needs no special rule: lines are already newest-first.
- **Q4 flows are rarely tagged.** A missing Q4 value shows as `–`, never derived; this matches `metrics.py`. The note says "Q4 not tagged; FY − Q3 YTD is not computed".

### 4.2 Company facts passage (per kind × named company)

Member kinds (`auditors` … `counterparties`). Rows are the company's edges of `Kind.edges`, with the period filter applied. With names, only resolved members (`ciks=[cik]`).

- Order: role (`entity`, `class`, `aggregate`, `anonymous`), then `last_period_end` desc, `filings` desc, display name casefold, member_id.
- Value column, only for kinds with member values (segments, products, geographies, investees). Metric = the first of `request.metrics` that has member rows for this member, else `revenue`. Period = the asked label (via `_matches`), else the member's newest FY row. The value uses `metrics._number`; first-reported values are not shown at member level (they are pre-split and pre-resegmentation).

```
context:        "Apple Inc. | XBRL graph: geographies"
section_title:  "Countries/regions (XBRL); regions and aggregates overlap, from 10-K/10-Q XBRL facts"
text:
member | node | role | first fact period end | last fact period end | filings | value
United States | Geography geo:country:US | entity | 2019-09-28 | 2025-09-27 | 5 | revenue FY2025 151,790,000,000 USD
China | Geography geo:country:CN | entity | 2019-09-28 | 2025-09-27 | 5 | revenue FY2025 64,377,000,000 USD
Other Countries | Geography | aggregate | 2019-09-28 | 2025-09-27 | 5 | revenue FY2025 200,000,000,000 USD
```

- `node` shows the member ID only for shared nodes (`geo:`, `auditor:`, `exchange:`), which carry useful codes. For company-scoped nodes it shows just the label.
- Auditor lines: the `node` column has the PCAOB ID. Two auditors in one period means a change or co-registrants; the answerer sees both date spans.
- The passage's `sec_url` is the newest `source_filing_id` among its value rows, built like `metrics._passage`, else empty.

`events_8k` (one passage per company):

```
filing date | item | item title | filing
2024-02-01 | 2.02 | Results of Operations and Financial Condition | https://www.sec.gov/Archives/edgar/data/320193/000032019324000006/
```

- Order: filing_date desc, item, filing_id. Item names filter on the first `\d\.\d{2}` of the stored item.
- Lines beyond the share are cut, with the note `"{name}: 8-K items cut to {share} of {n}"`. The header line also states the total, `n 8-K items in the window`, so counts stay correct when lines are cut.

`profile` (one line):

```
company | CIK | SIC | SIC description | sector | state of incorporation | fiscal year end month | co-registrants
Apple Inc. | 0000320193 | 3571 | ELECTRONIC COMPUTERS | Information Technology | CA | 9 | –
```

Every company-facts passage uses `corpus="xbrl_graph"`, `form="XBRL"`, `document_type="XBRL graph"`, `chunk_ids=()`, `hit_chunk_ids=()`, `fiscal_year=None` and `tokens=len(text)//4`.

### 4.3 Cohort passage

1. **Resolve every filter to a CIK set**, universe only, with evidence per CIK:
   - member kinds: `resolve(kind, name)` for each name gives matches. CIKs with an edge to a matched member that overlaps the period window. Evidence is up to `EVIDENCE_MEMBERS = 2` matched members, as "display [Label] first..last", plus "+n".
   - `like_company`: `cik_x = company_cik(...)`. X's members of that kind active in the window (latest when there is no period: those with the max `last_period_end`), then as above, excluding X itself. Evidence: "same as X: Ernst & Young LLP".
   - `events_8k`: CIKs with an event of a listed item in the window. Evidence: "5.02 ×3 (2024-01-05, 2024-02-11, …)".
   - `sector`: `sectors[cik]` in names. `industry`: `sic` starts with a prefix. Evidence: "3674 SEMICONDUCTORS…".
2. **No match.** A filter whose names all resolve to no member, or whose `like_company` is unresolved or has no members, means **no cohort passage**, plus a note. An empty list would wrongly read as "none".
3. **Intersect** the sets. An empty intersection gives a passage with a header and the single line `0 companies match`; that answer is "none".
4. **Value column**, when a member filter with names exists: the metric is `metrics[0]` or `revenue`, taken from the best matched member of the first such filter. "Best" = exact before partial, then with a value, then `member_preference` (shared `geo:` member first, then member_id; the eval's `filter_then_rank` uses the same helper). Never the larger value. No sums, ever: products and regions overlap.
5. **Order**:
   - ranked: §4.4;
   - otherwise companies with a value first (value desc), then the rest by display name casefold, then CIK.
6. **Truncation.** The first `share` companies get detail lines. The next ones go on one line, `also: Name1; Name2; …`, up to `NAMES_TAIL = 200` names, then `and N more`. Note: `cohort: {n} companies match; {share} detailed, {k} names only`.

```
context:       "Companies | XBRL graph: cohort"   company_name="companies", cik=""
section_title: "Companies meeting every condition, from 10-K/10-Q XBRL and 8-K filings"
text:
conditions: geographies = China (China; China Including Hong Kong; Greater China Segment) AND auditors = same as Apple Inc. (Ernst & Young LLP); period FY2025 (fiscal); sector from IVV holdings
37 companies match; 37 shown
company | SIC | sector | geographies: China | auditors: same as Apple Inc. | revenue (member) FY2025
Amazon | 5961 | Consumer Discretionary | China [Geography] 2020-12-31..2025-12-31 | Ernst & Young LLP | –
…
```

### 4.4 Ranking

- `company_total`: for each cohort CIK, call `MetricTable.value(cik, metric, years, periods, calendar)`:
  - with years: the row matching the latest asked label;
  - without years: the newest FY row, or the newest row of the asked periods.
- `member_value`: the value column of §4.3.
- Sort by value (desc for highest, asc for lowest), then display name, then CIK. Rank numbers are 1..n, and ties get distinct numbers in that order.
- Lines shown: `min(share, rank_limit + 3)` when a limit is set (three extra lines show the cut and ties), else `share`. Companies without a value are counted, not listed: `{m} companies have no {metric} for {label}`. Their names go in the names-only tail when it has room.
- Without years, mixed fiscal years get the note `latest fiscal years differ: FY2025-FY2026`. Each line carries its label.

```
conditions: industry = 602; ranked by revenue FY2024 (fiscal), highest first
27 companies match; 24 with a value
rank | company | SIC | metric | fiscal period | period | value | unit | concept
1 | JPMorgan Chase | 6021 | revenue | FY2024 | 2024-01-01 to 2024-12-31 | 177,556,000,000 | USD | RevenuesNetOfInterestExpense
```

The part after SIC reuses `metrics._line` without "first reported".

`metrics.py` changes:
- rename `_Row` → `MetricRow` and `_number` → `number`;
- add `MetricTable.value(...) -> MetricRow | None`;
- make `matches(row, label)` and `wanted_labels(...)` public, for member rows. The rows are the same NamedTuple.

## 5. 2-hop: why in code, what is allowed

- "Companies audited by the same firm as X that operate in M" becomes `cohort=[{auditors, [], like_company=X}, {geographies, [M]}]`. The hop is solved by reading X's edges, then intersecting. Two passages are emitted: X's auditors (evidence for hop 1) and the cohort.
- **Allowed:** AND of up to 3 filters, each one hop: a like_company of a named company, or names. Any kind can be combined with sector, industry, events or rank.
- **Not allowed:** OR, NOT, a like_company of a like_company, and chains through company-scoped members. Shared nodes exist only for geography, auditors and exchanges, so "same segment as X" can only match by name. The resolver uses X's member display names as names (partial match). Allowed, but noted as approximate (`like_company by name`).
- Questions beyond this get no cohort and fall back to text passages; the answerer may still combine the company-facts passages.

## 6. Wiring

- `retriever.py`:
  - `Models.layer1: Layer1Graph | None = None`.
  - `Retriever.__init__` builds `self.display = {c.cik: c.company_name for t in targets for c in t.companies}`. Needs a small `CompanyIndex.companies()` iterator if none exists.
  - `analyze_query(..., layer1=self.layer1 is not None)`.
  - `retrieve()`: after metrics, `layer1_passages = self._layer1_passages(plan, planned.companies, notes)`, timed as `timings["layer1_s"]`. Then `passages = metric_passages + layer1_passages + graph_passages + passages`.
  - `_layer1_passages` returns `[]` when `self.layer1 is None`, or when there are no company_facts, no cohort and no rank. Company facts without resolved companies give the note `company_facts: no company resolved`.
  - Module docstring: new step "8b".
- `query.py`:
  - `analyze_query(..., layer1: bool = False)` passes it to `analysis_model`, `_system_prompt` and `rule_plan`.
  - `checked_plan` reads the fields with `getattr(analysis, ..., default)`, like metrics.
- `factory.py`:
  - `--layer1-gold-dir PATH`: "Gold dir with graph_rag layer-1 tables: add segments/products/places/auditors/exchanges/8-K items and company lists or rankings (implies --metrics-gold-dir from the same dir; off when omitted)".
  - `--universe-bronze-dir PATH`: "Bronze sec_filings dir: GICS sectors from the newest IVV holdings (default: from SIC)".
  - `retriever_from_args`: `metrics_dir = args.metrics_gold_dir or args.layer1_gold_dir`.
- The eval scripts and `ask.py` get both flags for free through `add_retriever_arguments`. Run configs should record them where they record `metrics_gold_dir` today (check `scripts/evals/eval_*.py`).
- Notes, all short strings in `RetrievalResult.notes`: resolver misses and genericity, truncation, rank drops, the mixed-latest-year note, the sector source, Q4 not tagged, an unresolved like_company.
- Timing estimate: `layer1_s` well under 50 ms per question (dict and slice lookups). Startup +2–4 s. Measure on the 500-company Gold.

## 7. Edge cases (from the profile and the model docs)

| Case | Handling |
|---|---|
| China split across CN, extension "China Including Hong Kong" and Apple's "Greater China" segment | Partial matching plus the Segment label for `geographies`. Lines show each node; the value column picks one member per company (no sum) |
| Overlapping members (Non-US vs Germany/UK/Japan; NVIDIA and Microsoft products ~1.9×) | Never sum. Section titles warn; only segments add up |
| Renamed members (two Microsoft 365 nodes) | Both listed; dates show the hand-over |
| Noisy `entity` roles (Customer A–H, "Litigation Cases") | Shown as stored, with the role. Partial matching filters nothing more; exact matches skip only anonymous |
| Edge dates are fact period ends, possibly in the future (Globalstar 2027-12-31) | Header says "fact period end"; acquisition and legal-case titles say "not deal dates". Period overlap may admit them |
| Latest FY differs by company | Per-company newest FY, label on every line, note when mixed |
| Q4 missing | `–`, not derived; note |
| Stock splits (`value_first_reported` pre-split) | Not shown at member level or in rankings; `value` is split-adjusted |
| 52/53-week years | ±15-day slack on edge windows; 0 on events (≤ 7 days off, documented) |
| Gold covers more companies than Qdrant (500 vs 5 local) | Cohorts come from Gold; display names fall back to `display_name()` |
| Joint/co-registrant CIKs | Excluded from cohorts (`is_universe`); `profile` lists co-registrants |
| Auditor years before 2021-12-15 rule | No edge; the title says "years ending after 2021-12-15" |
| `filing_references` | Not used in v1: the table has no `cik`/`form`/`filing_date` for the source filing, so references cannot be attributed to a company (§10) |
| Question asks an outside firm as company ("Deloitte's clients") | The prompt keeps firms out of `companies`, so native search is not blocked by "companies not in the corpus" |
| Vietnamese question | The model writes English names; rule keywords include Vietnamese |

## 8. Files touched

- new `src/rag_engine/retrieval/graph_facts.py`;
- new `config/graph_rag_aliases.csv`;
- `src/rag_engine/retrieval/{metrics,query,retriever,factory}.py`;
- `src/rag_engine/retrieval/companies.py`, only if an iterator is needed;
- docs: `docs/data/native_rag_model.md` §7 (new step 8b and flags), the AGENTS.md retrieval command line (`--layer1-gold-dir`), `docs/reports/graphrag_results.md` §8.6/§9 status.

## 9. Test plan

`tests/unit/rag_engine/test_graph_facts.py` (synthetic rows through `Layer1Graph.from_rows`, mark `unit`):
1. `test_kinds_match_layer1_config`: the edges of member kinds plus `people` equal the config `axes` edges plus AUDITED_BY and LISTED_ON.
2. `test_event_items_format`, and that every item in the 5-company scratch Gold profile list is a key.
3. `test_name_keys`: GreaterChinaSegmentMember → (greater, china); iPhone → (iphone,); "Open AI Group PBC" compact `openaigroup`; "DELOITTE & TOUCHE LLP" → (deloitte, and, touche).
4. `test_resolve_geography`: China, PRC and CN → CN exact; NVIDIA "China Including Hong Kong" and the Apple segment partial; "United States" does not match "Americas Excluding United States"; "US" has no partial match; Canada vs California (country vs stpr CA); International → NonUs (aggregate, exact via alias).
5. `test_resolve_auditor_and_exchange_aliases`: PwC → 238; NYSE Arca by code; Nasdaq by raw spellings.
6. `test_generic_partial_dropped`: 201 product members named "… Services" → partials dropped, note.
7. `test_company_facts_segments_order_values_and_period`: role order; newest first; value for the asked FY; newest FY without a period; Q4 gives `–`.
8. `test_fiscal_window`: Apple-like (E=9), NVIDIA-like (E=1), offset −1, quarters, slack.
9. `test_edges_fiscal_vs_calendar_overlap`: same edge, different answers for FY2025 vs CY2025 on an E=1 company.
10. `test_events_8k`: `filed_months` exact month; item filter on `5.02(c)`-style stored codes; total count in the header after a cut.
11. `test_profile_passage` with co-registrants and the sector fallback note.
12. `test_cohort_like_company_intersection`: auditor like X ∩ China ∩ industry; the hop-1 passage is emitted; X excluded; deterministic order.
13. `test_cohort_truncation_tail`: 300 matches → `share` detailed + 200 names + "and N more"; note.
14. `test_cohort_unresolved_name_gives_no_passage` and `test_cohort_empty_intersection_says_zero`.
15. `test_rank_company_total`: highest/lowest, limit + 3 lines, ties by name, missing counted, calendar label (NVIDIA rule), mixed-latest note.
16. `test_rank_member_value_best_member`: exact over partial, Geography over Segment.
17. `test_universe_only` (co-registrant excluded from cohorts, kept for facts).
18. `test_passage_fields_and_shares`: corpus, form, chunk ids, sec_url; `MAX_ROWS` split over calls with `MIN_SHARE`.
19. `test_from_gold(tmp_path)`: write the 6 tables through the `LAYER1_TABLES` specs, as `test_metrics.test_from_gold` does; same passages as `from_rows`. `test_from_gold_missing_catalog` raises `FileNotFoundError`.
20. `test_alias_csv_targets_valid`.

`tests/unit/rag_engine/test_metrics.py`: `test_value_picks_latest_asked_label_and_newest_fy` (fiscal, calendar, none).

`tests/unit/rag_engine/test_retrieval_units.py` (query):
- `test_checked_plan_keeps_known_layer1_asks_only`: unknown kinds; `Item 5.2` → 5.02; bad item; unreadable SIC; sector alias; 4 filters → 3; rank without metric dropped; member_value without a member filter → company_total; limit clamped.
- `test_layer1_asks_only_with_flag`: schema without the flag equals today's (`strict_json_schema` equality, as `test_relations_asked_only_with_a_graph` does); with the flag it requires `company_facts`, `cohort`, `rank_*` and `metrics`. The prompt has `- company_facts:` and `5.02:` only with the flag; prompts without it are identical to before.
- `test_rule_plan_layer1_keywords`: "Who audits Apple?" → auditors; "foreign exchange losses" → none; "kiểm toán của Apple" → auditors; "Item 5.02 8-K" → events_8k [5.02]; nothing without the flag; cohort never filled.

`tests/integration/rag_engine/test_retrieval.py`:
- `test_layer1_passages_between_metrics_and_graph`: order metric → xbrl_graph → graph → text; `layer1_s` in timings; an unasked plan gives exactly the plain passages.
- `test_cohort_question_without_named_company`: unfiltered native search still runs; the cohort passage comes first.

Factory: `test_layer1_flag_implies_metrics`, an argparse plus `retriever_from_args` smoke test with fakes, if a seam exists. Otherwise test a small `_gold_dirs(args)` helper.

Manual check (no network): load the scratch 5-company Gold, run 10 questions through `scripts/rag/search.py --no-llm` plus FakeChat JSON. Then on the 500-company Gold: China revenue cohort FY2025 (~100 companies expected), top 5 banks by revenue, and NVIDIA vs Apple 8-K 5.02 counts against the profile numbers.

## 10. Follow-ups (layer-1 build, separate change)

1. `graph_rag.companies.gics_sector`, from the newest IVV holdings (`build_layer1.py --bronze-dir`, the same matching as `src/evals/universe.load_universe`, then `sic_sector` fallback). Drops `--universe-bronze-dir` from retrieval.
2. `graph_rag.filing_references` + `cik`, `form`, `filing_date`, `target_form`, `target_filing_date` (join Silver `filings` twice in the existing SQL step). That enables a `references` fact kind ("which earlier 8-K filed the credit agreement cited in Amazon's 2025 10-K").
3. Optional: per-filing edge presence (a list of fiscal years) instead of first/last only, so "operated in M in FY Y" is exact rather than an overlap.
4. Optional: Q4 flows as FY − Q3 YTD (needs 9-month values, not stored).

---

# Appendix B: graph eval set design

## 0. Decisions in one page

| Topic | Decision |
|---|---|
| Location | `evals/sets/v2/graph/` (tracked): `set.json`, `tasks.jsonl`, `drafts/`, `questions.jsonl`, `check_report.md`. Task IDs `g0001…`. A separate `questions.jsonl`: the frozen `v2/questions.jsonl` stays byte-identical and its run hashes still match. |
| Plan | `--plan v2graph` (`PLANS["v2graph"]`, new `GRAPH_PLANS = {"v2graph"}`), 120 tasks: relation 30, aggregation 25, ranking 20, multi_hop 25, temporal_change 20. |
| Question types | No new `QuestionType`. Graph tasks reuse `relation`, `aggregation`, `ranking`, `multi_hop`, `temporal_change` with `data_kind="graph"`, `source="graph"`, tag `layer1`. Reports split them by `template`. |
| Evidence | New `GraphAnswer` on tasks and questions, which carries `rows: tuple[GraphRow, ...]` (table + key + shown columns). There are no Silver quotes and `evidence_groups == ()`. An answerable question needs `evidence_groups` or `graph`. |
| Answer shapes | `value`, `set`, `ranking`, `series`. Each item is an `AnswerItem` (company / member / auditor / exchange / item_code / amount / period / filing) with accepted spellings. |
| Backward compatibility | `graph` is added to `V2_FIELDS` and left out of JSON at None. `DataKind`/`Source` gain a value. v1.x/v2 files load and re-serialize byte-identically (a test pins this). |
| Scoring | Answers: `answer.item_recall`, `answer.set_precision`, `answer.set_f1`, `answer.exact`, plus `answer.order` for graph ranking. Retrieval: `context.answer_items` and `context.all_items` (item coverage in delivered passages, the same rule for native, graph and combined). The retrieval split found/missed uses item coverage. The judge is unchanged. |
| Configs | native / graph / combined with the existing `--metrics-gold-dir` and `--graph-url` (plus layer-1 retrieval), and a new `--no-text` for graph-only. A new `eval_answers.py --compare` does paired tests on per-row metrics. |
| Re-verification | `check_testset.py` recomputes every graph answer from `template` + `params` against the current Gold and fails on drift (`graph_answer_stale`). |

---

## 1. Model changes (`src/evals/testset.py`)

### 1.1 New literals

```python
DataKind = Literal["text", "table", "xbrl", "none", "graph"]
Source = Literal["passage", "topic", "graph"]
GraphTableName = Literal[
    "companies",
    "members",
    "company_members",
    "metric_values",
    "filing_events",
    "filing_references",
    "co_registrants",
    "filings",  # Silver sec_filings.filings: target filing date/form (multi_hop referenced_filing)
]
GraphShape = Literal["value", "set", "ranking", "series"]
ItemKind = Literal[
    "company",  # an answer company (sets, rankings)
    "member",  # segment / product / geography of one company
    "auditor",
    "exchange",
    "item_code",  # 8-K item, e.g. 5.02
    "amount",  # a metric value
    "period",  # a fiscal label (first/last seen, change year)
    "filing",  # a filing (date + form)
]
```

### 1.2 New models

```python
class GraphRow(_Model):
    """One Gold layer-1 (or Silver filings) row an answer rests on."""

    table: GraphTableName
    key: dict[str, str]  # the table's key columns as strings; a null member_id is ""
    shown: dict[str, str] = {}  # columns the writer sees: display_name, value, unit,
    # fiscal_year/period, period_end, filing_date, description, concept


class AnswerItem(_Model):
    kind: ItemKind
    label: (
        str  # how the reference writes it ("Ernst & Young LLP", "Japan", "Item 5.02")
    )
    names: tuple[
        str, ...
    ] = ()  # other accepted spellings: tickers, aliases, short auditor
    # names ("EY"), DEI codes ("NASDAQ"), cleaned member name,
    # camel-split local names, Vietnamese country names ("Nhật Bản"),
    # the 8-K item title key phrase
    company: CompanyRef | None = (
        None  # the company itself (kind company) or the owner of a member/value
    )
    value: str | None = None  # amount: plain decimal; period: "FY2023" / "FY2025 Q2";
    # filing: ISO date
    unit: str | None = None  # USD, USD/shares, shares
    period: str | None = (
        None  # fiscal label the item holds for ("FY2024"), or calendar "2024-Q1"
    )
    hop: bool = (
        False  # intermediate of a two-hop chain (auditor of the anchor, top company)
    )
    rows: tuple[
        int, ...
    ] = ()  # indexes into GraphAnswer.rows (required for items, empty for distractors)


class GraphAnswer(_Model):
    """An answer code computes from layer 1: writers word it, never change it."""

    template: str  # key of graph_templates.TEMPLATES
    params: dict[str, str]  # everything needed to recompute (cik, metric, fiscal_year,
    # cohort, member_id, item, quarter, k, order, predicate)
    shape: GraphShape
    items: tuple[AnswerItem, ...] = Field(
        min_length=1
    )  # ranking/series: in answer order
    order: Literal["desc", "asc"] | None = None  # ranking only
    change: str | None = None  # series: growth % first -> last, plain decimal, signed
    cohort_label: str | None = (
        None  # "Utilities (GICS)", "SIC 4911 electric services, large caps"
    )
    cohort: tuple[
        CompanyRef, ...
    ] = ()  # companies the question ranges over (answers included,
    # excluded ones left out); empty for single-company templates
    distractors: tuple[
        AnswerItem, ...
    ] = ()  # wrong answers worth catching that are not cohort
    # companies: other members of the same company and label
    # (older vintages), other auditors…
    excluded: tuple[
        str, ...
    ] = ()  # CIKs / member IDs ambiguous for this question: naming them is
    # neither right nor wrong ("Greater China", aggregate segments)
    exact_needs_hops: bool = (
        False  # top_company_attribute: the hop company must be right too
    )
    rows: tuple[GraphRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> GraphAnswer:
        # ranking: order set, >= 2 non-hop items, each kind company with a value;
        # order only for ranking; series: >= 2 items with value + period, change set;
        # change only for series; value: exactly 1 non-hop item;
        # every item has rows, all indexes < len(rows); distractors have no rows
        ...

    @property
    def answers(self) -> tuple[AnswerItem, ...]:  # non-hop items
        ...
```

`Computed` is not extended. Its operands are `XbrlFact`s, which need Silver
`block_ids`. Metric source facts can be hidden or carry no block, and the set and series
shapes do not fit `operation`.

### 1.3 Field additions and validators

- `EvalTask.graph: GraphAnswer | None = None` and `EvalQuestion.graph: GraphAnswer | None = None`.
- `V2_FIELDS = ("computed", "tags", "hard_negative_chunks", "split", "graph")`, so `jsonl_line`
  leaves out `graph` at None. A v1.x/v2 line is unchanged. `source` is always written
  already (v1 lines carry `"source":"passage"`).
- `EvalTask._consistent`:
  - `if not unanswerable and not self.passages and self.graph is None` → "answerable tasks need passages or a graph answer".
  - `calc` needs `computed`. `ranking` needs `computed` **or** `graph`.
  - `graph is not None` ⇒ `data_kind == "graph"`, `passages == ()`, `fact is None`,
    `computed is None`, `question_type in GRAPH_QUESTION_TYPES` (the five above), not unanswerable.
- `EvalQuestion._evidence`:
  `if self.answerable != bool(self.evidence_groups or self.graph)`, and
  `graph is not None ⇒ evidence_groups == ()`. `evidence_blocks` stays empty for graph questions.
- `CELL_KEYS` is unchanged. Graph cells use extra keys: `template`, `shape`, `cik` (named companies,
  `|`-joined), `cohort`, `sector`, `size_decile`, `fiscal_year`, `fiscal_period`, `metric`,
  `edge`, `item_code`, `answer_size`.

---

## 2. Sampler

### 2.1 Files

- `src/evals/graph_data.py`: reads the tables, the company directory, member and name filters.
- `src/evals/graph_templates.py`: `Template`, `TEMPLATES`, and the answer function for each
  template. `answer_for(tables, directory, template, params)` is shared by the sampler and
  `check_testset`.
- `src/evals/sampling_graph.py`: candidate enumeration, picking, tags, assembly into `EvalTask`.
- `src/evals/sampling.py`:
  - add `PLANS["v2graph"] = GRAPH_TYPE_QUOTAS` (`{"relation": 30, "aggregation": 25, "ranking": 20, "multi_hop": 25, "temporal_change": 20}`), `GRAPH_PLANS`, and `MIN_RELATIVE["v2graph"] = 15`;
  - dispatch at the top of `sample_tasks`: `if settings.plan_id in GRAPH_PLANS: return sample_graph_tasks(data_dir, gold_dir, settings), None` (no chunks are read; `chunks_rules_version` is null in `set.json`).

### 2.2 Data (`graph_data.py`)

```python
class CompanyRow(NamedTuple): cik; company_name; sic; sic_description; is_universe; fy_end_month; fy_offset
class MemberRow(NamedTuple): member_id; cik; label; axis; vocabulary; display_name; role; local_names
class EdgeRow(NamedTuple): cik; member_id; edge; first_period_end; last_period_end; filings
class MetricRow(NamedTuple): cik; member_id; metric; fiscal_year; fiscal_period; period_start;
                             period_end; value; unit; concept; value_first_reported; source_filing_id
class EventRow(NamedTuple): filing_id; cik; filing_date; item
class ReferenceRow(NamedTuple): filing_id; target_filing_id; exhibit_number; description
class FilingRow(NamedTuple): filing_id; cik; form; filing_date; report_date   # Silver filings

@dataclass(frozen=True)
class GraphTables:
    companies: dict[str, CompanyRow]
    members: dict[str, MemberRow]
    edges: tuple[EdgeRow, ...]
    metrics: dict[tuple[str, str | None, str, int, str], MetricRow]  # (cik, member_id, metric, fy, fp)
    events: tuple[EventRow, ...]
    references: tuple[ReferenceRow, ...]
    filings: dict[str, FilingRow]
    co_registrant_ciks: frozenset[str]

def read_graph_tables(gold_dir: Path, data_dir: Path) -> GraphTables
    # open_gold_catalog_read_only + scan_batches(table, needed columns) per table
    # (526k metric rows x 12 columns, about 60 MB as tuples); Silver filings: 5 columns.
    # Never scan().to_arrow() (AGENTS.md trap).

@dataclass(frozen=True)
class Directory:
    refs: dict[str, CompanyRef]        # universe companies only (is_universe, not co-registrants)
    deciles: dict[str, int]            # IVV weight decile (universe.load_universe)
    display: dict[str, str]            # universe.display_name(SEC name)

def company_directory(tables: GraphTables, bronze_dir: Path) -> Directory
    # CompanyRef(name=SEC name, tickers=profile.tickers, aliases=company_aliases(name),
    #            sector=profile.sector or sic_sector(sic))   (same as the v2 company_directory)

def fiscal_period_ends(tables, cik) -> dict[date, tuple[int, str]]
    # period_end -> (fiscal_year, fiscal_period) from the company's own metric rows, so no
    # second copy of the layer-1 fiscal formula is needed; an unmapped date drops the candidate

def fy_source_filing(tables, cik, fy) -> str | None
    # the most common source_filing_id among the company's FY `fy` total rows (its FY 10-K)

def newest_fy(tables, cik, as_of) -> int | None
    # max FY with a total revenue/net income row whose source filing was filed <= as_of
```

Member and name filters:

```python
USABLE_LABELS = frozenset({"Segment", "Geography", "Product"})   # + DEI Auditor/Exchange nodes
# Person (not a roster, near-duplicate spellings), Customer (mostly anonymous), LegalCase
# (duplicate cases), LegalEntity, Counterparty, Investee, Acquisition (dates are fact dates;
# names include deals) are never answer items in this set.
NAME_SUFFIXES = ("segment", "segments", "revenue", "revenues", "member", "inc", "llc",
                 "corp", "corporation", "ltd", "plc")
GENERIC_NAME = re.compile(r"^(all )?others?\b|^corporate|^total|^eliminat|customer [a-z]$|"
                          r"accounts receivable|litigation|newly formed|^(products?|services?)$", re.I)
SPELLED_NUMBERS = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b.*\b(one|two|"
                             r"three|four|five|six|seven|eight|nine|ten)\b", re.I)  # "Three Six Five"
NAME_MAX_WORDS = 6

def clean_name(display_name: str) -> str        # drops NAME_SUFFIXES at the end
def name_key(text: str) -> str                  # lowercase alphanumerics only, after clean_name:
                                                # "Linked In Corporation" and "LinkedIn" give one key
def usable_member(member: MemberRow, company: CompanyRow) -> bool
    # role entity, usable label, readable name (<= NAME_MAX_WORDS words, no SPELLED_NUMBERS,
    # not GENERIC_NAME), key != the company's name key, key length >= 3
def member_names(member: MemberRow) -> tuple[str, ...]
    # display_name, clean_name, camel-split local names without Member/Segment, deduped by name_key
```

Geography and other aliases (constants in `graph_data.py`; countries come from
`config/graph_rag_geo_names.csv`):

```python
GEO_ALIASES: dict[
    str, tuple[str, ...]
]  # ISO -> English aliases: GB -> ("UK", "Britain"),
# CN -> ("PRC", "mainland China"), US -> ("USA", "U.S.")
GEO_VI: dict[str, tuple[str, ...]]  # ISO -> Vietnamese: CN "Trung Quốc", JP "Nhật Bản",
# GB "Anh", "Vương quốc Anh", DE "Đức", FR "Pháp", IN "Ấn Độ",
# KR "Hàn Quốc", TW "Đài Loan", AU "Úc", NL "Hà Lan",
# CH "Thụy Sĩ", IE "Ireland", "Ai-len", CA/MX/BR/SG/IL (same)
AUDITOR_SHORT: dict[
    str, tuple[str, ...]
]  # PCAOB id -> ("Deloitte",) 34, ("EY", "Ernst & Young") 42,
# ("PwC", "PricewaterhouseCoopers") 238, ("KPMG",) 185
EIGHT_K_ITEMS: dict[str, tuple[str, str]]  # code -> (official title, key phrase):
# "5.02" -> ("Departure of Directors or Certain Officers; …",
# "director or officer change"); every item in Gold except 9.01
```

Geography templates only use countries listed in `GEO_VI`. A Vietnamese answer
writes "Nhật Bản", and the matcher has to accept it.

### 2.3 Membership states (robust to duplicate and confusable members)

Every company-set template sorts each cohort company into one of four states:

- `yes`: the predicate holds on a clean row.
- `no`: the company has the data the predicate reads (for example an FY t geography
  breakdown) and the predicate is false.
- `ambiguous`: a member whose key contains the target key but is wider or narrower
  ("China Including Hong Kong", "Greater China" segment, "Asia Pacific" for Japan); two
  covering auditor edges in one FY (co-registrant filings).
- `unknown`: no data for the period (no FY t breakdown, no FY t auditor edge, missing metric).

Rules:

- `answer = yes`. `cohort = yes ∪ no` (CompanyRefs). `excluded = ambiguous ∪ unknown` CIKs.
- A candidate is rejected when `|excluded| > 0.3 · |cohort ∪ excluded|`, which means the
  question is too fuzzy for an exact key.
- Country match for a company in FY t: a FY t `metric_values` revenue row on `geo:country:X`
  is `yes`. A company-scoped Geography or Segment entity whose `name_key` equals the key of
  the country name or one of its `GEO_ALIASES` is also `yes` (Apple "Japan Segment" → JP
  yes). A key that contains the country key plus more text is `ambiguous`.

### 2.4 Period handling

- Fiscal labels come only from `metric_values.fiscal_year/fiscal_period`, and
  `company_members` dates are mapped through `fiscal_period_ends`. Questions name the
  company's own fiscal year ("fiscal 2024"). Cohort questions say "in their fiscal 2024",
  with tag `fiscal_calendar` when the cohort or the named companies include a fiscal year
  ending outside December/early January (`fiscal_year_end_month not in (12, 1)`, with the
  same 52/53-week tolerance as `calendar_fiscal`).
- Only `FY`, plus Q1–Q3 for `member_value`. Never Q4: flow Q4 rows are missing, and a
  year-end instant is labelled FY.
- Every period-scoped template takes the company's FY t rows from one source filing
  (`fy_source_filing`) for member breakdowns. This leaves out older and newer vintages of
  renamed members (both Microsoft 365 nodes never appear in one FY t answer).
- Restatements: for USD metrics, a row with `|value / value_first_reported − 1| > 0.005` is
  not used in ranking, threshold or series answers. Per-share and share metrics skip this
  test, because `value_first_reported` is before the split and `value` is split-adjusted.
  The reference says "split-adjusted" when a split falls in the range: `GraphAnswer.params["split_adjusted"] = "1"`.
- Concept meaning: metrics whose fallback concepts mean something else (`cash`, `equity`,
  `operating_expenses`, `accounts_receivable`) are compared across companies only when
  every row uses the metric's first concept (read the order from `config/graph_rag_layer1.toml`).
- 8-K events: calendar quarters of `filing_date` ("Q1 2024 (January–March)"), tag
  `calendar_period`. A quarter is used only when the corpus's last filing date is at least
  the quarter end minus 3 days.
- Relative time (tag `relative_time`, aim 15 per 120 through `--min-relative`):
  - single company: the asked FY is `newest_fy(cik, as_of)`, phrased "last fiscal year";
  - cohort: every cohort company's newest FY equals the asked FY;
  - 8-K: the asked quarter is the calendar quarter before `as_of`'s quarter and the data covers it;
  - otherwise not relative.

### 2.5 Bounds (constants in `graph_templates.py`)

```python
COHORT_MIN, COHORT_MAX = 5, 40  # universe companies in yes ∪ no
SET_MIN, SET_MAX = 2, 15  # company sets
SET_MAX_SHARE = 0.6  # answer / cohort: "name them all" must not win
MEMBER_SET_MIN, MEMBER_SET_MAX = 2, 12
TOP_K = (3, 4, 5)
RANK_GAP = Decimal(
    "0.01"
)  # adjacent ranked values, including k vs k+1 (as sampling_facts)
TREND_MIN = Decimal(5)  # |growth| first -> last in percent
FIRST_SEEN_MARGIN = 2  # fiscal years of breakdown data before a "first seen" year
MAX_ANCHOR_USES = 2  # a company names at most 2 questions
MAX_COHORT_USES = 2
SEGMENT_SUM_TOLERANCE = Decimal("0.01")
EXCLUDED_MAX_SHARE = 0.3
```

### 2.6 Cohorts

`cohorts(directory, tables) -> list[Cohort]`, with `Cohort(key, label, ciks)`:

- `sector:<GICS>`: 11 sectors, IVV naming ("Communication").
- `sic:<4 digits>`: from `companies.sic`, label from `sic_description`, title-cased.
- `sic2:<2 digits>`.
- DROPPED (R5): `sector:<GICS>&size:<band>`: bands are deciles 1–3 "large", 4–7 "mid", 8–10 "smaller".

Only universe companies (`is_universe` and not in `co_registrant_ciks`). A cohort must
have `COHORT_MIN ≤ n ≤ COHORT_MAX` before the state filter. The label is what writers
paraphrase: "S&P 500 utilities", "large-cap health care companies in the S&P 500",
"S&P 500 semiconductor makers (SIC 3674)".

### 2.7 Templates (exact rules; 120 = sum of quotas)

`Template(name, qtype, shape, quota, candidates(tables, directory, settings) -> Iterator[dict[str, str]], answer(tables, directory, params) -> GraphAnswer | None, hint(answer) -> str)`.
`answer` returns None when any rule rejects the candidate. The checker calls the same
function.

**relation (30)**

| Template | Quota | Shape | Rule |
|---|---|---|---|
| `auditor_of` | 5 | value | The FY t period end lies inside exactly one AUDITED_BY edge. Item: auditor (`display_name` with the most common spelling, `names` = local_names + `AUDITOR_SHORT`). Distractors: the company's other auditors. |
| `exchanges_of` | 3 | value/set | LISTED_ON edges with `last_period_end ≥ latest 10-Q period − 120 d`. Only companies with ≥ 2 exchanges or a code other than NYSE/NASDAQ (single-listed NASDAQ is trivial). |
| `segments_of` | 5 | set | Segment entity members with an FY t row of any metric (R2; shown by revenue when present) from `fy_source_filing`. Sum of all segment revenue rows (aggregates included) within 1% of the company total from the same filing, else reject. Aggregate segments go to `excluded`. Distractors: segments with FY rows in other years and none in FY t. |
| `geographies_of` | 4 | set | Geography entity members (countries and named regions) with an FY t row of any metric (R2) from the FY source filing. Aggregates and overlapping buckets (Non-US, Other Countries) go to `excluded`. |
| `products_of` | 4 | set | Product entity members with an FY t row of any metric (R2) from the FY source filing. Never summed or checked against the total (overlapping breakdowns). Class members go to `excluded`. Rejected when 2+ names fail `usable_member`. |
| `member_value` | 5 | value | The revenue of one usable segment, geography or product member, FY t or Q1–Q3 of FY t, not restated. Item: amount (`unit`, `period`). |
| `filed_items` | 4 | set | The company's distinct 8-K items (not 9.01) filed in one calendar quarter, 2–8 items, at least one not 2.02/7.01/8.01. |

**aggregation (25)** (cohort scoped; question names no company)

| Template | Quota | Rule |
|---|---|---|
| `companies_in_country` | 6 | Country X (`GEO_VI` list, not US) in FY t, with states as in §2.3. |
| `companies_by_auditor` | 5 | Auditor F audits FY t (exactly one covering edge). Prefer non-Big-4 firms or small cohorts (sets ≤ 15). |
| `companies_filed_item` | 6 | Filed 8-K item I in calendar quarter Q. Items from `RARE_ITEMS = {1.01, 1.02, 1.05, 2.01, 2.03, 2.05, 2.06, 3.01, 4.01, 5.01, 5.02, 5.03, 5.07}`. No unknown state (every universe company files). |
| ~~`companies_net_loss`~~ DROPPED (R5) | 4 | `net_income` FY t < 0. A missing value is unknown. |
| `companies_on_exchange` | 4 | Listed on exchange E at FY t's period end (an edge covering it), within a small cohort. |

**ranking (20)**

| Template | Quota | Rule |
|---|---|---|
| `cohort_top` | 12 | Top k (k from `TOP_K`) of the cohort on metric m for FY t. Every cohort company has the FY t value (a missing company could be the top, so reject). Gaps ≥ 1% from rank 1 to k+1. Same-meaning concept rule; restated USD rows rejected. `order="asc"` on 3 of 12 ("lowest", for net income, debt or capex only). Metrics are spread over revenue, net_income, operating_cash_flow, total_assets, rd_expense, capex, buybacks, dividends_paid, long_term_debt, eps_diluted, goodwill. Rows: the k+1 values. |
| `named_ranking` | 8 | 3–4 named companies of one sector with spread deciles, metric m, FY t, gaps ≥ 1% (as v2 `ranking_options`, but from `metric_values`). |

**multi_hop (25)** (two hops over layer 1)

| Template | Quota | Shape | Rule |
|---|---|---|---|
| `shared_auditor_peers` | 7 | set | Anchor A (named) in cohort C; hop: A's auditor F for FY t; answer: other C companies audited by F in FY t. The hop auditor item has `hop=True`. |
| `auditor_and_country` | 6 | set | Within C: audited by F in FY t **and** reports revenue from country X in FY t. Unknown or ambiguous on either predicate means excluded. |
| ~~`top_company_attribute`~~ DROPPED (R5) | 6 | value | Hop: the cohort's top company on metric m for FY t (gap ≥ 1% to the second). Answer: its auditor for FY t or its exchange(s). `exact_needs_hops=True`. |
| `filter_then_rank` | 3 | value | Among C companies reporting revenue from country X in FY t, the one with the highest X revenue (member value, gap ≥ 1%). Items: company (answer) + amount. |
| ~~`referenced_filing`~~ DROPPED (R5) | 3 | value | Anchor A's FY t 10-K lists an exhibit (`filing_references`) whose description (first 120 characters, normalized) occurs once in that 10-K. Answer: the target filing's form and filing date (Silver `filings`). Works on 5 companies. |

**temporal_change (20)**

| Template | Quota | Shape | Rule |
|---|---|---|---|
| `metric_trend` | 8 | series | Metric m of A over FY t−2…t: 3 FY rows, same concept, none restated (USD). `change` = growth first → last, abs ≥ 5%. |
| `member_first_seen` | 5 | value (period) | The first FY with revenue rows for usable member M (Segment/Product/Geography). The company has same-label breakdown rows in ≥ `FIRST_SEEN_MARGIN` earlier FYs, so the corpus start is not the reason. Item: period `FY<t>`. Edge dates are not used (they are fact dates and can be in the future). |
| `member_last_seen` | 3 | value (period) | The last FY with revenue rows for M, while the company reports same-label breakdowns for ≥ 1 later FY. |
| `auditor_change` | 4 | value | Two AUDITED_BY edges of A whose spans do not overlap. Items: old auditor (hop), new auditor, period = FY of the new edge's `first_period_end`. Rare: a shortfall moves to `metric_trend`. |

The writer `hint` comes from each template, e.g. `auditor_of`: "auditor of {company}
for fiscal {t}"; `companies_filed_item`: "{cohort_label} filing an 8-K Item 5.02
(director or officer change) in Q1 2024 (January–March, calendar)".

### 2.8 Picking, spread, reproducibility

`sample_graph_tasks(data_dir, gold_dir, settings) -> list[EvalTask]`:

1. `tables = read_graph_tables(gold_dir, data_dir)`; `directory = company_directory(tables, bronze)`; `settings.exclude` is not used (graph tasks show no chunks; dev/test is separate).
2. For each template, in name order: candidates in a deterministic order (sorted params);
   `answer(...)`; keep the ones that pass the bounds. Each kept candidate has
   `dims = (sector, size_decile, fiscal_year, metric|edge|item_code, cohort kind, answer_size bucket {2-3, 4-7, 8-15})`.
3. Pick per template quota with the existing `Picker`: least-used value per dim within the
   question type, ties broken by `rank(seed, f"{template}:{params}")`. Caps:
   `MAX_ANCHOR_USES` per named company, `MAX_COHORT_USES` per cohort, no identical
   (template, params).
4. Shortfall: refill from the same type's other templates in quota order, then log
   `eval_sampling_shortfall` with per-template counts. `--min-relative`: as `aim_relative`,
   prefer candidates whose period is relative-eligible until the target is met
   (log `eval_sampling_relative_time`).
5. Tags (`graph_tags(candidate, directory, as_of)`):
   - every task: `graph`, `layer1`;
   - `set_answer` (set shape), `cohort` (cohort scoped), `two_hop` (multi_hop), `series`;
   - `fiscal_calendar`, `relative_time`, `calendar_period`;
   - `small_company` (any named/answer company with decile ≥ 8, universe ≥ 50);
   - `first_seen` (first/last seen).
6. Assemble: task IDs `g0001…` in type rotation (`_interleave` order);
   - `persona` from `PERSONAS` round robin; `mention_style` rotation over named companies (name/ticker/nickname when aliases exist); cohort-only tasks use `name`;
   - `companies` = named companies only (anchor, ranking list); `hint`, `cell`, `graph`, `tags`;
   - `split` stays None (hash at check time).
7. `split_batches` as now (`--batches 8`).

Command (500-company data):

```
uv run python scripts/evals/sample_testset.py --set-id v2 --plan v2graph --total 120 --seed 3 \
  --as-of 2026-12-15 --task-prefix g --out-dir evals/sets/v2/graph --batches 8 \
  --bronze-dir /media/bee/DATA/02_projects/LexiFin/data/bronze/sec_filings \
  --data-dir /media/bee/DATA/02_projects/LexiFin/data/silver/sec_filings \
  --gold-dir /media/bee/DATA/02_projects/LexiFin/data/gold
```

`scripts/evals/sample_testset.py`: only the `--plan` help text changes.

---

## 3. Writer brief and checks

### 3.1 Writer brief: append "v2graph additions" to `docs/plans/eval_v2_writer_prompt.md`

The paste instructions read `evals/sets/v2/graph/batches/` and `.../graph/drafts/` (task
IDs `g0001…`). Sketch:

> Graph tasks have **no passages**. `graph` holds the answer that code computed from the
> GraphRAG layer-1 tables: `items` (in order for `ranking`/`series`), `cohort_label`,
> `cohort` (companies the question ranges over), `excluded` (ambiguous, never name them),
> `rows` (the source rows; `shown` gives values, periods, filing dates, concepts) and
> `hint`. You word the question and the reference. **Never change, add, drop or reorder
> an answer item, and never compute anything.**
>
> - `question_en`: what the persona would ask. State the scope exactly:
>   - the cohort as `cohort_label` says, in everyday words ("S&P 500 utilities", "large-cap health care companies in the S&P 500");
>   - the period as the item `period`s say ("fiscal 2024"; cohorts: "in their fiscal 2024"; 8-K: "in Q1 2024 (January–March)");
>   - the predicate (auditor, country, 8-K item with its plain meaning and code, metric in plain words).
>
>   Do not name any answer company for `aggregation`, `cohort_top` or multi_hop sets. Name every company in `companies` per `mention_style`. Name `k` for top-k ("which three…").
> - Geography: ask which companies *report revenue from <country> as a separate line*, not
>   "operate in", because the key only counts disclosed breakdowns. Products and segments:
>   "which segments/product lines does X report revenue for in fiscal 2024".
> - First/last seen: "Since which fiscal year has X reported <member> as a segment?" or
>   "When did X last report…". Do not say "according to the data".
> - `question_vi`: the same question as a Vietnamese investor would write it. Same
>   scope/period/k; company, auditor, segment and product names stay as in English;
>   countries may be in Vietnamese.
> - `reference_answer` (English, 1–3 sentences; a list may run longer):
>   - name **every** item in `items` with its `label` (or a name in `names`), and nothing from `cohort` that is not an item;
>   - `ranking`: the items in order with values (≥ 3 significant digits, unit, fiscal label), lowest first only when `order="asc"`;
>   - `series`: every year's value and the direction, with `change` to 1 decimal ("rose 12.3%");
>   - multi_hop: also name the hop item ("Apple's auditor, Ernst & Young LLP, also audits …");
>   - `split_adjusted`: say so.
> - `evidence_quotes`: always `[]`.
> - `SKIP:` when the scope cannot be phrased naturally (e.g. a cohort label no person would
>   use) or a member name is unreadable.
>
> Review checklist (second sub-agent): every item is in the reference and no cohort
> non-item is; the order is right; scope, period and k are right in en and vi; no answer
> company leaks into an aggregation question; no 6+ word copy of a `rows.shown` description.

### 3.2 `check_testset` additions (`src/evals/checks.py`)

In the `check_testset` loop, `if task.graph is not None:` runs `groups = ()` (no
`evidence()`), `wording` (copy check already skipped without passages; `_no_period_needed`
is true when `params` has no `fiscal_year`/`quarter`), `graph_answer(task, draft, found)`
and `relative_wording`. It skips `answer_facts` and `computed_answer`.

`graph_answer` uses `graph_match` (§4.1):

| Check | Level | Rule |
|---|---|---|
| `graph_quotes_unexpected` | E | `evidence_quotes` not empty |
| `graph_item_missing` | E | the reference does not name an item (`item_named`; hops too) |
| `graph_wrong_named` | E | the reference names a cohort company that is not an item, or a distractor (excluded CIKs/members never count) |
| `ranking_order` | E | graph ranking: `ranking_holds_graph(reference, graph, question_en, question_vi)` |
| `series_values` / `series_direction` | E / E | each (period, value) stated / direction agrees with `change` (`states_direction`) |
| `graph_answer_in_question` | E | aggregation, `cohort_top` or a multi_hop set question (en or vi) names an answer company |
| `graph_period_missing` | E | `params` has `fiscal_year` and neither the year nor relative wording is in en/vi |
| `graph_k_missing` | W | top-k question does not state k (number word or digit) |
| `graph_predicate_missing` | W | the question does not name the predicate (auditor, country, item code/phrase, metric words) |
| `graph_scope_missing` | W | no word of the cohort label (sector name, SIC description word, size word) in `question_en` |
| `answer_number_unknown` | W | a reference number that is not an item value, item year, `change` or derived from two item values (`numbers.derived`) |

Existing `no_company`/`mention_style` warnings apply to `task.companies` unchanged.

`verify_graph(tasks, tables, directory) -> list[Issue]`: for each graph task, run
`answer_for(...)` from `template` + `params`. Error `graph_answer_stale` when it returns
None, or the items differ (label, value, order, CIK) or `excluded` differs. This guards
against layer-1 rebuilds between sampling and freezing, and at any later recheck.

`build_question`: `source="graph"` when `task.graph`, `evidence_groups=()`, copies `graph`,
`expected.ciks` = named companies.

`scripts/evals/check_testset.py`: when any task has `graph`, read
`read_graph_tables(gold_dir, data_dir)` and `company_directory(..., --bronze-dir)` (new
optional `--bronze-dir`, default `<data-dir>/bronze/sec_filings`) and prepend the
`verify_graph` errors. `load_blocks`/`load_chunks` get no blocks for graph tasks, and
`widen_evidence`/`prune_hard_negatives` are no-ops (they need an assertion test). Command:

```
uv run python scripts/evals/check_testset.py --set-dir evals/sets/v2/graph --assign-splits \
  --data-dir <silver> --gold-dir <gold> --bronze-dir <bronze>/sec_filings
```

`--assign-splits` uses the graph `set.json` seed (the same 40/60 hash rule; ~48 dev /
72 test, about 8–12 dev per type, so report counts). Then a non-Claude reviewer reads
every question with `graph.rows`, and a person reviews ≥ 30 (as v2 §5). Freeze:
`batches/` and `coverage.json` are deleted, as for v2.

---

## 4. Scoring

### 4.1 `src/evals/graph_match.py` (shared by checks, answer_eval, retrieval_eval)

```python
def item_named(text: str, item: AnswerItem) -> bool
#  company   : checks.names_company(text, item.company)   (names, aliases, distinctive words, tickers)
#  member/auditor/exchange: any(name_key(n) in folded(text)) for n in (label, *names), where
#              folded = _fold(text) with non-alphanumerics removed: "Linked In" = "LinkedIn",
#              suffixes ignored ("Google Cloud Segment" = "Google Cloud")
#  item_code : r"(?<![\d.])5\.02(?![\d])" or the EIGHT_K_ITEMS key phrase
#  amount    : states_expected(text, Expected(value, None, half)) with half = 3 significant digits
#              (so "$130.5 billion" states 130,497,000,000; vi "130,5 tỷ" through english_numbers)
#  period    : the year with a fiscal word or alone ("FY2023", "fiscal 2023", "năm tài chính 2023",
#              "2023"); a quarter also needs Q2/"second quarter"/"quý 2"
#  filing    : a date in numbers.dates(text) equal to value (or month+year of it) and the form token

def items_named(text: str, graph: GraphAnswer) -> list[bool]                # per item, hops included
def wrong_named(text: str, graph: GraphAnswer) -> list[str]                 # cohort non-items
#  (minus excluded) + distractors that the text names (company items by names_company)
def set_scores(text: str, graph: GraphAnswer) -> tuple[float, float | None, float]   # recall, precision, f1
#  recall    = named answers / answers (non-hop)
#  precision = named answers / (named answers + wrong named); None when nothing is named
#  f1        = 2PR/(P+R), 0 when recall is 0
def ranking_holds_graph(text: str, graph: GraphAnswer, *asked: str) -> bool
#  checks.in_order on the ranked companies, each placed by its mention nearest its value
#  (generalize checks._company_position to take (value, decimals) instead of XbrlFact);
#  reversed when asks_lowest(text, *asked) and the answer lists lowest first; for cohort_top,
#  no wrong company is placed before the last item
def series_holds(text: str, graph: GraphAnswer) -> bool                     # every value + direction
def answer_exact(text: str, graph: GraphAnswer, *asked: str) -> bool
#  value: the answer item named (and hops when exact_needs_hops); set: recall 1 and no wrong
#  named; ranking: ranking_holds_graph and every item named; series: series_holds
def item_covered(passages: Sequence[Mapping[str, Any]], item: AnswerItem, graph: GraphAnswer) -> bool
def coverage(passages, graph) -> list[bool]                                 # per item, hops included
```

`item_covered` uses the same rule for every config:

- A **structured passage** (`corpus in STRUCTURED_CORPORA = {"xbrl_metrics", "graph", "graph_layer1"}`) is read line by line. An item is covered when **one line**:
  1. names the item's subject: the passage `cik` equals the subject company's CIK, or the line names that company (`names_company`). For company items in aggregation/multi_hop sets the subject is the company; for member/amount/auditor items, the owning or anchor company;
  2. states the item's token: the member/auditor/exchange name, the amount, the item code, the filing date, or for set company items the predicate (`params["predicate"]` as a pseudo-item: country names + `GEO_VI`, auditor names, item code, exchange);
  3. when `item.period` is a fiscal label, contains it (`FY2024`, `FY2024 Q1`).
- A **text passage** (any other corpus) passes 1–2 over its whole text; `cik` equality counts as naming the company and the period is not checked. A native chunk of the company that states its auditor or the value covers the item, so native gets fair credit.

### 4.2 `answer_eval.py`

- `ANSWER_METRICS += ("answer.item_recall", "answer.set_precision", "answer.set_f1", "answer.exact")`. All four go in `OPTIONAL_KEYS` (shown only when a row has them; v1/v2 reports unchanged).
- `row_metrics` for a non-refused answer to a graph question:
  - `answer.item_recall` = `set_scores` recall for every shape;
  - `set_precision` and `set_f1` for the set shape only;
  - `answer.exact` for all shapes;
  - `answer.order`: `answer_order` uses `ranking_holds_graph` when `question.graph` is set (shape ranking);
  - `answer.value` stays None (graph types are not in `VALUE_TYPES`; amounts sit in `item_recall`/`exact`).

  A refusal gives `answer.false_refusal = 1`, the others None.
- `answer_row`: `groups_found` = `coverage(passages, question.graph)` for graph questions, and each stored passage's `evidence_groups` = indexes of the items it covers. `retrieval_split`, `answer.citation_evidence` ("cites a passage covering ≥ 1 item") and the found/missed tables then work unchanged.
- `_breakdown_keys` adds `answer.exact` and `answer.set_f1` when present. `render_report` adds a `template` breakdown (cell key) when any question has `graph`.
- The judge is unchanged: `chat.judge` compares with the English reference, which lists every item. Partial credit for an incomplete set is the judge's call, and the deterministic set F1 sits beside it.

### 4.3 `retrieval_eval.py`

- `evidence_chunks`: only questions with `evidence_groups` (`if q.evidence_groups`), so graph questions are not in `relevance`, and the ranx qrels and runs leave them out (the existing `qid in relevance` filter).
- `result_row`: stored passages also keep `cik` and `corpus` (new rows; old rows fall back to name matching). The plan also keeps `metrics` and, if the retriever exposes them, `cohort`/`graph_query`.
- `_row_metrics` for graph questions:
  - `context.answer_items` = mean of `coverage(row["passages"], graph)`, and `context.all_items` = 1.0 when all items are covered;
  - `query.company` is None when the question has a cohort and no named company;
  - `query.metric` (optional, new) = `params["metric"] in plan["metrics"]` when both exist;
  - `context.recall`, `filter_admits` and `hard_negative` are skipped. This also avoids the division by zero `len(groups) == 0` would cause today.
- `OPTIONAL_KEYS += (context.answer_items, context.all_items, query.metric)`; `OPTIONAL_BREAKDOWNS["template"] = "graph"` (the value comes from `cell["template"]`); `BREAKDOWN_COLUMNS["template"] = ("context.answer_items", "context.all_items", "query.company")`.
- `failures()`: for a graph question, `context.answer_items == 0`. `_failure` lists the uncovered item labels.

### 4.4 Per-type tables

The graph set's reports show the existing per-`question_type` tables (only the five graph
types), per `tag` (`set_answer`, `cohort`, `two_hop`, `series`, `relative_time`,
`fiscal_calendar`…), per `template`, and per split. Every cell shows its count (n ≈ 8–12
per type in dev).

---

## 5. Three-config comparison

| Config | Flags |
|---|---|
| native | none (today's retriever) |
| graph | `--metrics-gold-dir <gold> --graph-url $NEO4J_URI` + layer-1 passages (other effort) + **new `--no-text`** (`RetrieverSettings.text_search=False`: companies are still resolved and Qdrant is not searched) |
| combined | the same as graph without `--no-text` |

There is no existing flag that drops text passages. Without `--no-text`, "graph" equals
"combined". This is the one retriever flag this design needs; it belongs to the retrieval
effort.

Runs (same day, same servers, same query cache; `--today` from `graph/set.json`):

```
Q=evals/sets/v2/graph/questions.jsonl
eval_answers.py  --questions $Q --split dev --judge --label g_native
eval_answers.py  --questions $Q --split dev --judge --metrics-gold-dir $GOLD --graph-url $NEO4J --no-text --label g_graph
eval_answers.py  --questions $Q --split dev --judge --metrics-gold-dir $GOLD --graph-url $NEO4J --label g_combined
eval_answers.py  --compare evals/runs/*_g_native evals/runs/*_g_graph evals/runs/*_g_combined
eval_retrieval.py (same three) ; eval_retrieval.py --compare ...
```

Also run native vs combined on `v2/questions.jsonl` (dev) to check that text-type
questions do not regress (§8.3 "native ±0.03").

Code:

- `src/evals/runs.py`:
  - `structured_config(args) -> dict` = `{"metrics": bool, "graph": bool, "layer1": bool, "text": not args.no_text}`, written to `config.json` and added to both scripts' `RESUME_KEYS` (today the flags are not recorded, so runs cannot be told apart);
  - `paired_compare(run_dirs, rows_name, metric_rows, metrics, max_p) -> str`. Runs must share the questions sha, languages, split and limit; it keeps the (question, language) pairs scored in every run. Per metric: mean (n) per run, and the paired difference and p-value against the first run with a paired t-test (`scipy.stats.ttest_rel`). scipy is in `uv.lock` only through ranx, so it needs `uv add scipy` (**needs the user's go**). Fallback without it: a seeded sign-flip randomization test in numpy (10,000 draws). It also gives the same per `question_type` and per `template`.
- `eval_answers.py --compare RUN...`: metrics `answer.exact`, `answer.item_recall`, `answer.set_f1`, `answer.order`, `judge.correct`, `answer.false_refusal`, `answer.citation_evidence`; rows are re-scored with `row_metrics` from the stored `answers.jsonl` and the questions (`config.json` `questions.path`).
- `eval_retrieval.py --compare`: the existing ranx section (text questions), plus a `paired_compare` section on `context.answer_items`/`context.all_items` when the set has graph questions.

---

## 6. Interface assumptions for the layer-1 retrieval effort

Scoring expects this from the new passages (reconcile before both are coded):

1. `Passage.corpus = "graph_layer1"` (exported constant; `STRUCTURED_CORPORA` imports it). `form = "graph"`, and `chunk_ids` may be empty. `cik` is set for a single-company passage and is `""` for list or cohort passages.
2. `text` = a header line + one ` | `-separated row per fact, **each row self-contained**:
   - a multi-company passage names the company on the row (SEC or display name; ticker recommended);
   - members appear by `display_name` (or `clean_name`), auditors by display name, exchanges by display name and/or DEI code;
   - 8-K rows: item code + ISO filing date;
   - metric rows: `metrics.py` `_line` format (fiscal label `FY2024`/`FY2024 Q1`, period, full integer value, unit, concept);
   - every period-scoped row carries its fiscal label.
3. List queries return every company meeting the predicate within the cohort, up to a cap of at least `SET_MAX + 5` (20), with a note when truncated. Cohort rankings return at least k+2 sorted rows with a rank column.
4. A two-hop answer also delivers the hop rows (the anchor's auditor row, the top company's metric row), because coverage counts hop items.
5. The geography predicate resolves country names and aliases (including Vietnamese ones in a vi question) to `geo:country:X` and to company-scoped members whose names equal the country (Apple "Japan Segment"). Wider members ("Greater China") may be shown, but the key treats them as excluded.
6. Plan fields go in `RetrievalResult.plan` (`metrics` exists; add `cohort`, `graph_query`) for the optional `query.*` metrics.
7. `--no-text` as in §5.

---

## 7. File list

New:
- `src/evals/graph_data.py`, `src/evals/graph_templates.py`, `src/evals/sampling_graph.py`, `src/evals/graph_match.py`
- `tests/unit/evals/graph_world.py` (synthetic layer-1 builder), `test_graph_data.py`, `test_graph_templates.py`, `test_sampling_graph.py`, `test_graph_match.py`, `test_testset.py`
- `evals/sets/v2/graph/` (`set.json`, `tasks.jsonl`, `drafts/`, `questions.jsonl`, `check_report.md`)

Changed:
- `src/evals/testset.py` (§1), `sampling.py` (plan + dispatch), `checks.py` (§3.2; `_company_position` signature), `answer_eval.py` (§4.2), `retrieval_eval.py` (§4.3), `runs.py` (§5)
- `scripts/evals/sample_testset.py` (help), `check_testset.py` (`--bronze-dir`, `verify_graph`), `eval_answers.py` (`--compare`, structured config), `eval_retrieval.py` (structured config, compare section)
- `src/rag_engine/retrieval/factory.py` + `retriever.py`: `--no-text` (retrieval effort)
- Docs: `docs/evals.md` (v2graph flow + metrics), `docs/plans/eval_v2_writer_prompt.md` (v2graph section), AGENTS.md RAG eval bullet (one sentence + command), `docs/reports/graphrag_results.md` §8.4 when results exist
- Dependency (go needed): `uv add scipy`, or the numpy randomization fallback

---

## 8. Test plan

Fixtures: `tests/unit/evals/graph_world.py` builds `GraphTables` in Python. It holds
about 14 companies in 3 sectors with deciles and mixed FY ends: a utility cohort of 6
(SIC 4911), a semiconductor cohort of 5, an IT sector of 8. It includes the profile's
traps: CN + "China Including Hong Kong" + "Greater China" segment; two "Microsoft 365"
vintages in different source filings; Person/Customer A–H members; an aggregate segment;
a restated USD row and a pre-split EPS row; a co-registrant; a company with two
non-overlapping auditor edges and one with two overlapping edges; 8-K rows including 9.01;
a duplicated exhibit description. `world_gold(tmp_path)` writes the same rows to a tmp Gold
catalog through `LAYER1_TABLES` specs (as `test_metrics.test_from_gold`). No network and
no `data/`.

| File | Tests |
|---|---|
| `test_testset.py` | `test_tracked_sets_round_trip_byte_identical` (`v1.2/questions.jsonl`, `v2/{questions,tasks}.jsonl`, `v2/extra/tasks.jsonl` through `read_jsonl` + `jsonl_line`); `test_graph_task_needs_no_passages_but_a_graph`; `test_graph_answer_shape_validators` (ranking order, series change, row indexes, distractors without rows); `test_question_answerable_with_graph_only`; `test_graph_field_omitted_at_none` |
| `test_graph_data.py` | `test_read_graph_tables_from_tmp_gold` (needed columns only); `test_directory_sector_from_ivv_then_sic_and_universe_only`; `test_usable_member_filters` (Person, Customer A, "Three Six Five", generic, company-name member); `test_clean_name_and_name_key` ("Linked In Corporation" = "LinkedIn", " Segment" stripped); `test_fiscal_period_ends_from_metric_rows`; `test_fy_source_filing_and_newest_fy_respect_as_of` |
| `test_graph_templates.py` | one test per template on the world, plus: `test_country_membership_four_states` (CN yes, "China Including HK" ambiguous, no breakdown unknown → excluded); `test_excluded_share_rejects`; `test_segments_scoped_to_fy_filing_and_sum_checked`; `test_products_never_summed_vintages_not_mixed`; `test_auditor_overlap_is_ambiguous`; `test_cohort_top_needs_full_coverage_gap_same_meaning`; `test_restated_usd_rejected_split_eps_allowed`; `test_filed_items_calendar_quarter_without_9_01`; `test_first_seen_margin_and_last_seen_later_breakdown`; `test_auditor_change_non_overlapping`; `test_referenced_filing_unique_description`; `test_bounds` (cohort 5–40, set 2–15, share ≤ 0.6); `test_answer_for_recomputes_the_sampled_answer` |
| `test_sampling_graph.py` | `test_v2graph_quotas_sum_to_120_and_type_counts`; `test_deterministic_for_seed_and_differs_across_seeds`; `test_picker_spreads_sectors_deciles_caps_anchor_and_cohort`; `test_shortfall_refills_same_type_and_logs`; `test_tags` (graph/layer1/set_answer/cohort/two_hop/series/fiscal_calendar/calendar_period/relative_time against `as_of`); `test_relative_time_aim`; `test_assembled_tasks_validate_and_jsonl_round_trip` |
| `test_graph_match.py` | `test_item_named_per_kind` (ticker, alias, suffix-insensitive member, "EY", "NASDAQ", "5.02" not in "15.02"/"5.021", amounts to 3 significant digits incl. vi "tỷ", "Nhật Bản", fiscal labels en/vi, filing date formats); `test_set_scores` (P None when nothing named, F1 0); `test_wrong_named_ignores_excluded`; `test_ranking_holds_graph_lowest_and_cohort_intruder`; `test_series_holds_direction`; `test_answer_exact_per_shape_and_hops`; `test_item_covered_structured_line_level` (company and predicate on different lines do not count); `test_item_covered_text_passage_by_cik` |
| `test_checks.py` (add) | quotes on a graph draft is an error; missing item; wrong cohort company; excluded tolerated; ranking order; series values and direction; answer company in an aggregation question; period missing; `verify_graph` stale; `build_question` gives source graph with no evidence; `assign_splits` on graph questions; widen/prune no-ops |
| `test_answer_eval.py` (add) | `row_metrics` for each graph shape (`answer.value` None, `answer.order` via graph); `groups_found`/passage `evidence_groups` from coverage; report shows graph metrics and the template breakdown only when present (a v1 report test stays unchanged) |
| `test_retrieval_eval.py` (add) | graph questions are left out of `evidence_chunks`/qrels/ranx; no ZeroDivision; `context.answer_items`/`all_items`; `failures()` for graph rows; `query.company` None for cohort questions |
| `test_runs.py` (add) | `structured_config` recorded and a resume rejects a change; `paired_compare` refuses different sets or pairs and computes means/p on a toy pair of runs |

What the 5-company data can and cannot exercise:

- **Local smoke (manual, not CI).** Use the scratch layer-1 Gold already built at
  `scratchpad/gold` (or rebuild with `build_layer1.py --data-dir data --gold-dir <tmp>`).
  Run the sampler with `--plan v2graph --total 120` on `data/` and expect a large logged
  shortfall. Exercised:
  - relation: `auditor_of`, `segments_of`, `geographies_of`, `products_of`, `member_value`, `filed_items`;
  - temporal: `metric_trend`, Microsoft/NVIDIA first/last seen products and segments;
  - `referenced_filing` (Amazon credit agreements);
  - `named_ranking` (IT has 3 companies);
  - `check_testset` + `verify_graph` on a few hand drafts, and `item_named` on real names.
- **500-company Gold only:**
  - every cohort template (aggregation, `cohort_top`, `shared_auditor_peers`, `auditor_and_country`, `top_company_attribute`, `filter_then_rank`), since 5 companies give one company per sector except IT, all on NASDAQ, 3/5 audited by EY;
  - `auditor_change` (none locally); `exchanges_of` with ≥ 2 exchanges;
  - calibrating `COHORT_*`/`SET_*`/`EXCLUDED_MAX_SHARE` against real state shares, relative-time counts, tag balance;
  - the real writer pass, the reviewer pass, the freeze;
  - the 3-config runs (need the 500-company Qdrant + Kaggle embedding/rerank/generator servers + Neo4j).

  The DATA drive was not mounted during this design, so none of these numbers are measured.

---

## 9. Open points for the user

1. A separate `v2/graph/questions.jsonl` (recommended) vs merging into `v2/questions.jsonl`, which would change its sha and invalidate the frozen run comparisons.
2. `uv add scipy` for paired t-tests vs the numpy randomization test.
3. `--no-text` in the retriever (required for a true graph-only config).
4. Acquisition, Customer and Person questions are left out until layer 2 (noise per the profile).
5. `as_of` for the graph set: the date of sampling (proposed 2026-12-15). The 500-company data ends 2026-09-29, so relative quarters are limited to Q3 2026 or earlier.
