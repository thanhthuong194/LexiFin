# GraphRAG layer 1: spec (implemented 2026-12-07)

Deterministic graph + metrics table built from Silver, no LLM. Plan context: `docs/reports/graphrag_results.md` §4, §9 (step 1).
Profiled on homepc 500-company Silver, 2026-12-07 (read-only DuckDB over the Iceberg Parquet files; `scripts/graph_rag/profile_silver.py`).

**Status.** Built; the current model and rules are `docs/data/graph_rag_model.md`, results `docs/reports/graphrag_results.md` §4. §2 (evidence) still holds. The implementation is simpler than §3–§8 below: 7 tables (one `metric_values` for company totals and members instead of `company_metrics` + `dimension_values`; `members.local_names` instead of `member_spellings`); readable member IDs `<cik>:<label>:<name>` / `geo:<vocabulary>:<code>`, not hashes; one rules TOML + geography CSV; no derived metrics, no `decimals` column; no rules version: every build replaces all tables. Value choice prefers a concept on a face statement, then concept order, then the latest filing.

## 1. Goal and scope

- In: Company, Filing, 8-K event, XBRL dimension members (segment, product, geography, customer, acquisition, litigation, person, investee), exhibit references, co-registrants, values on edges, `company_metrics`.
- Out (later steps): LLM extraction (layer 2), EX-21 subsidiaries (needs a Silver stage), Neo4j load (step 2), router.
- Done when: Gold `graph_rag.*` built on 500 companies, audit 0 FAIL, coverage report reviewed.

## 2. Profiling findings (500 companies)

### 2.1 What changes from the first estimate

| Topic | Finding | Rule it forces |
|---|---|---|
| Member identity | A member concept is versioned per filing namespace (`google.com/20211231`, `…/20240630`): segments have 31,753 `concept_id`s for 3,341 (company, local name) pairs (×9.5) | Key on local name, never `concept_id`/namespace |
| Member renames | Same segment renamed across years: `GoogleCloudMember` → `GoogleCloudSegmentMember`, `MidWestMember`/`MidwestMemberMember`, `DatacenterMember`/`DataCenterMember` | Normalize: drop `Member`/`Segment(s)`, case-fold, strip non-alphanumerics. Segments 3,341 → 3,069 (−8%), products 5,460 → 5,396 |
| Labels | Standard-member labels are garbage for display (`U [S]`, `C A`, `C [A]`, `Non Us [Member]`); same member, different labels across filings: geography 1,178/4,231, products 271/5,460 | Never key on labels. Display name: code tables for standard members, latest label (minus ` [Member]`) for extension members |
| Geography | Mixed vocabularies: ISO country (96 codes, 389 companies), US state `stpr` (52, ~69 companies), srt regions (9), us-gaap (`NonUsMember`, `EMEAMember`), extension (1,007, incl. cities of REIT markets and catch-alls) | Key = (vocabulary, code). `CA` is Canada in `country` and California in `stpr`: vocabulary is part of the key |
| Aggregate members | `AllOtherSegmentsMember` (95 companies), `CorporateAndOtherMember` (80), `OtherCountriesMember` (57), `ReportableSegmentMember` (43), `Other*` | Kept as edge values with `member_role = aggregate`, never as entity nodes |
| Anonymous counterparties | Customers: `OneCustomerMember` (35), `CustomerOne/Two/A/B…`; ~29% (328/1,143) match anonymous patterns. Acquisitions: `SeriesOfIndividuallyImmaterial…` (86), `A2022AcquisitionsMember`…; 383/3,900 | `member_role = anonymous`; node kept per company (value and share are useful), flagged for layer 2 to name |
| Customer axis is mixed | Also holds customer classes (`CommercialMember`, `ResidentialMember`, `USGovernmentMember`) besides named customers (`McKessonCorporationMember`, `WalmartIncMember`, `TaiwanSemiconductor…`) | `member_role = class` vs `named` vs `anonymous` (rules file, pattern-based) |
| Multi-dimension contexts | 56% of dimensioned contexts carry ≥2 axes (2.18M contexts with 1 axis, 2.78M with 2–9) | Edge values only from (a) one-axis contexts, (b) segment + `ConsolidationItemsAxis = OperatingSegmentsMember` (355 companies). Segment revenue coverage: one-axis 1,366/2,672 company-segments, operating form 1,688/2,006 |
| Segment × product | 252k contexts, 278 companies | Optional edge `Segment → Product` (product revenue inside a segment); phase 1b |
| Co-registrants | 600 CIKs: 500 filers + 100 that only co-file (utility subsidiaries, REIT operating partnerships, Carnival plc) | Company node for all 600, `is_universe` flag; edge `CO_REGISTRANT` with the filer |
| Fiscal years | Header `fiscal_year_end` varies for 71 companies (52/53-week years: AMD 1225…1231, NVIDIA 0125…0131, J&J 0101…1231); FY length 363–370 days | Fiscal year from DEI (`DocumentFiscalYearFocus`, all 500 companies), not the header (§4.2) |
| Duplicated values | 4.20M (company, concept, period) keys; 357k appear in several filings; 30.5k with different values across filings (restatements, discontinued ops: AIG revenue 2022 54.4B / 56.4B / 30.0B); 18.7k with different values inside one filing (rounded text vs table: 8,588,000,000 vs 8,588,148,000) | Inside a filing: highest `decimals`. Across filings: latest filing is `value`, earliest is `value_first_reported` |
| Revenue concepts | 529/3,400 company-years tag several revenue concepts with different values (`Revenues` total vs `RevenueFromContractWithCustomer…` part) | Fixed priority per metric (§4.1); concept used is stored |
| 8-K | 31,030 8-Ks, 92 without an item; 26 codes (9.01 in 25,102 = exhibits only) | Event node per code except 9.01 |
| Exhibit references | 107,817 references to another filing, 33,283 target a filing in the corpus → 17,941 filing pairs | Edge `REFERENCES` only for targets in the corpus; others counted |

### 2.2 Candidate axes (companies / company-member pairs)

| Axis | Companies | Pairs (raw) | Node? |
|---|---|---|---|
| `StatementBusinessSegmentsAxis` | 456 | 3,341 | Segment |
| `ProductOrServiceAxis` | 448 | 5,460 | Product |
| `StatementGeographicalAxis` | 452 | 4,231 | Geography (global) |
| `BusinessAcquisitionAxis` | 435 | 3,900 | Acquisition |
| `ScheduleOfEquityMethodInvestmentEquityMethodInvesteeNameAxis` | 303 | 2,479 | Investee |
| `LegalEntityAxis` | 324 | 2,368 | LegalEntity (mostly co-registrants/subsidiaries) |
| `IndividualAxis` | 310 | 2,104 | Person |
| `LitigationCaseAxis` | 244 | 1,525 | LegalCase |
| `CounterpartyNameAxis` | 244 | 1,154 | Counterparty |
| `MajorCustomersAxis` | 245 | 1,143 | Customer |

The other ~1,780 axes are accounting structure (`StatementEquityComponentsAxis`, `RangeAxis`, `FairValueByFairValueHierarchyLevelAxis`, `DebtInstrumentAxis`…) and become no nodes. The axis list is a config file, not code.

### 2.3 Metric coverage, FY ending in 2025 (no dimension, us-gaap/dei)

equity 500, total assets 500, cash 497, net income 494, operating cash flow 494, income tax 488, revenue 488, diluted shares 479, EPS 477, pretax income 468, SBC 462, shares outstanding 461, goodwill 448, long-term debt 432, capex 422, current assets/liabilities 420, D&A 418, buybacks 398, operating income 382, dividends paid 376, interest expense 361, total liabilities 361, dividends per share 350, cost of revenue 287, SG&A 274, R&D 214, gross profit 186, net interest income 50, premiums earned 25, deposits 24, employees 13.
Revenue missing for 6: 2 banks (Truist, Synchrony), APA, Equity Residential, 2 new spin-off CIKs without a 10-K yet. Revised by >5% across filings: revenue 531 keys, net income 373, EPS 389.

## 3. Graph model

### 3.1 Nodes

| Label | Key | Source | Est. count |
|---|---|---|---|
| `Company` | `cik` | `filing_entities` (latest name, SIC, state; `is_universe`) | 600 |
| `Filing` | `filing_id` | `filings` | 40,819 |
| `Industry` | `sic` | `filing_entities.sic`, `sic_description` | ~190 |
| `EventType` | 8-K item code | `sections.section_code` | 25 |
| `Segment`, `Product`, `Customer`, `Acquisition`, `Investee`, `LegalEntity`, `Person`, `LegalCase`, `Counterparty` | `member_id = sha256(cik, axis_class, norm_name)` (company-scoped) | `xbrl_dimensions` + `xbrl_concepts` | ≤ 3,069 / 5,396 / 1,113 / 3,859 / 2,453 / 2,296 / 2,004 / 1,507 / 1,138 before dropping aggregates |
| `Geography` | `(vocabulary, code)`: `country:CN`, `stpr:CA`, `srt:EuropeMember`, `us-gaap:NonUsMember`, `ext:<cik>:<norm_name>` | same | ~180 global + ~1,000 company-scoped |

Member node attributes: `axis`, `local_names` (all spellings seen), `display_name`, `member_role` (entity / aggregate / anonymous / class), `first_period`, `last_period`.

### 3.2 Edges

| Type | From → To | Source | Attributes |
|---|---|---|---|
| `FILED` | Company → Filing | `filings` | form, filing_date |
| `CO_REGISTRANT` | Company → Company | `filing_entities` (2+ CIKs in one filing) | filings count, first/last date |
| `IN_INDUSTRY` | Company → Industry | `filing_entities` | |
| `REPORTS_EVENT` | Filing → EventType | `sections` (8-K items, not 9.01) | |
| `REFERENCES` | Filing → Filing | `exhibits.href` accession in corpus | exhibit number, description |
| `HAS_SEGMENT`, `SELLS`, `OPERATES_IN`, `HAS_CUSTOMER`, `ACQUIRED`, `INVESTS_IN`, `HAS_ENTITY`, `HAS_PERSON`, `PARTY_TO`, `HAS_COUNTERPARTY` | Company → member node | dimension seen in any context of the company | first/last period, filings count |
| `SEGMENT_SELLS` (1b) | Segment → Product | segment × product contexts | |

Values live in `dimension_values` (one row per member × concept × period), referenced by edge, not stored on the edge list.

## 4. Rules

### 4.1 `company_metrics`

- One row per (cik, metric, fiscal period); fiscal period FY or Q1–Q4. FY: 350–380 days (or instant at FY end); Q: 80–100 days. 6M/9M are not stored.
- Metric map is data (`config/graph_rag/metrics.toml`): metric → ordered concepts, unit kind (USD, USD/share, shares), period type, sign. The first concept wins, then the latest filing (restatements win): filing first let a later statement's fallback concept (equity with NCI, cash with restricted cash) replace the period's own concept on ~7k rows; the concept used is stored. Revenue order: `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `…IncludingAssessedTax`, `RevenuesNetOfInterestExpense`, `RegulatedAndUnregulatedOperatingRevenue`, then bank/insurer fallbacks.
- Derived metrics (code, flagged `derived`): gross profit = revenue − cost of revenue when not tagged; Q4 = FY − Q1 − Q2 − Q3 only when the three quarters exist (optional).
- Initial set: the 30 metrics of §2.3 minus employees (13 companies); bank/insurer metrics kept with their coverage shown.
- Columns: `cik, metric, fiscal_year, fiscal_period, period_start, period_end, value, unit, value_first_reported, concept, decimals, source_fact_id, source_filing_id, n_filings, derived`.

### 4.2 Fiscal period

- Per filing, DEI gives `DocumentFiscalYearFocus`, `DocumentFiscalPeriodFocus`, `DocumentPeriodEndDate`.
- Company offset = mode of (`DocumentFiscalYearFocus` − year of `DocumentPeriodEndDate` shifted back 15 days, plus 1 after the year-end month) over its 10-K and 10-Q filings (10-K only gave CrowdStrike the wrong year: 3 of its 5 10-Ks say the year before; handles NVIDIA FY2025 ending 2025-01-26 and J&J years ending 2023-01-01).
- Any period end → fiscal year = year(end − 15 days) + offset; quarter from position within the fiscal year.
- Check: for every filing, the computed FY of `DocumentPeriodEndDate` equals `DocumentFiscalYearFocus` (report mismatches).

### 4.3 Member normalization and roles

- `norm_name` = local name minus `Member`, `Segment(s)`, case-folded, non-alphanumerics removed.
- `member_role` by ordered regex rules in `config/graph_rag/members.toml` (aggregate, anonymous, class), per axis. Unmatched = entity.
- Geography: vocabulary from namespace (`/country/`, `/stpr/`, `fasb.org/srt`, `fasb.org/us-gaap`, else extension). Display names for country/state codes from a checked-in ISO 3166 / USPS table.

### 4.4 Values and duplicates

- Edge values: facts on a one-axis context, or segment + `OperatingSegmentsMember`; numeric, no other axis.
- Same key inside one filing → highest `decimals`, then tie → keep and count as conflict.
- Across filings → latest `filing_date` wins; `value_first_reported` from the earliest.

## 5. Generalising beyond the dev sample

Lesson from Bronze → Silver (5 companies fine, 500 broke): rules are written against the 500-company data, the 5-company data only tests code.

- Develop and review rules on homepc 500-company Silver (read-only, memory-capped DuckDB; whole profile ~25 min).
- No per-company branches in code: every special case is a row in `metrics.toml`, `members.toml`, `axes.toml`.
- Nothing crashes on unexpected data: unknown member patterns become `entity`, missing metrics become coverage gaps. Every build writes `coverage.md`: per metric companies covered / missing (with names), per axis node counts by role, FY mismatches, conflicts.
- Gate on the coverage report as well as the audit: review it before calling a build done.
- Unit tests on small synthetic rows for each rule; one integration test on the fixture Silver; digest pinned like `test_chunks_from_fixture_silver`.

## 6. Gold tables (`graph_rag`, Gold catalog)

| Table | Grain | Est. rows |
|---|---|---|
| `companies` | CIK | 600 |
| `filing_events` | filing × 8-K item | ~40,900 |
| `members` | member node (company-scoped or global geography) | ~20,000–24,000 |
| `member_spellings` | member × local name seen | ~25,000 |
| `company_member_edges` | company × member × edge type | ~24,000 |
| `dimension_values` | member × concept × period | ~190,000 |
| `company_metrics` | company × metric × fiscal period | ~250,000 |
| `filing_references` | filing pair | ~17,900 |
| `co_registrants` | CIK pair | ~220 |

Each table has a `rules_version` table property (as Silver/chunks); a rule change bumps it and the build refuses to append to a table with another version (purge + rebuild, ~15 min).

## 7. Audit (`graph.layer1_consistency`)

- Keys unique; every edge endpoint exists; every `source_fact_id`/`filing_id` exists in Silver.
- Counts match Silver recount: filings, 8-K items, distinct (cik, axis, norm_name).
- Every `company_metrics.value` equals its source fact's `numeric_value`.
- FY mapping: mismatches vs DEI ≤ 1% of filings (WARN above, list).
- Coverage (WARN, not FAIL): revenue, net income, total assets FY latest ≥ 95% of universe.

## 8. Files to write

| File | Purpose |
|---|---|
| `config/graph_rag/axes.toml` | Axis → node label, edge type |
| `config/graph_rag/members.toml` | Role regexes per axis |
| `config/graph_rag/metrics.toml` | Metric → ordered concepts, unit, period |
| `config/graph_rag/geo_codes.csv` | ISO 3166 + USPS names |
| `src/data_pipeline/contracts/graph_rag/layer1.py` | Arrow schemas and row contracts of the 9 tables |
| `src/data_pipeline/storage/graph_rag/layer1.py` | Table specs (keys, partition, rules version) |
| `src/data_pipeline/storage/iceberg.py` | + `parquet_files(table)` for DuckDB reads (one helper, read-only) |
| `src/data_pipeline/transforms/graph_rag/members.py` | `norm_name`, role, geography vocabulary |
| `src/data_pipeline/transforms/graph_rag/periods.py` | Fiscal-year offset and period labels |
| `src/data_pipeline/transforms/graph_rag/rules.py` | Load and validate the TOML/CSV config |
| `src/data_pipeline/pipelines/graph_rag/layer1.py` | DuckDB SQL over Silver → Arrow → Gold, in table order |
| `src/data_pipeline/quality/graph_rag/layer1_audit.py` | §7 checks + `coverage.md` |
| `scripts/graph_rag/build_layer1.py` | `--data-dir --gold-dir [--check-only] [--memory 4GB]` |
| `tests/unit/graph_rag/test_members.py`, `test_periods.py`, `test_rules.py` | Rule tests |
| `tests/integration/graph_rag/test_layer1_fixture.py` | Fixture Silver build + audit, pinned digest |
| `docs/data/graph_rag_model.md` | Model doc (like `native_rag_model.md`) |

No new dependency (DuckDB, PyIceberg, pyarrow already in).

## 9. Roadmap (step 1)

| # | Work | Exit |
|---|---|---|
| 1a | Config files + transforms + unit tests | Rules reproduce §2 counts on the profile output |
| 1b | Pipeline + Gold tables on local 5 companies | Integration test green |
| 1c | Audit + coverage report | 0 FAIL locally |
| 1d | Build on homepc 500 companies | 0 FAIL; coverage reviewed; fix rules from the report (expect 1–2 rounds) |
| 1e | Fill §4 "Thực tế" of `graphrag_results.md` | Measured node/edge counts replace projections |

Then step 2 (Neo4j load, XBRL tool, router), discussed separately.

## 10. Decisions for review

1. Member node scope: company-scoped for everything except standard geography (proposed). Cross-company matching of extension members (e.g. two companies' `AsiaPacificSegmentMember`) is left to layer 2 entity resolution.
2. Keep anonymous customers/acquisitions as nodes flagged `anonymous` (proposed) or drop them.
3. Phase 1b `SEGMENT_SELLS` now or later.
4. Quarterly metrics in `company_metrics` from the start (proposed: yes, FY + Q; derived Q4 later).
