# GraphRAG layer 1: data model

Deterministic graph and metric values built from Silver XBRL, 8-K items, exhibit indexes and SEC headers; no LLM. Code: `src/data_pipeline/pipelines/graph_rag/layer1.py` (SQL steps), rules: `config/graph_rag_layer1.toml` + `config/graph_rag_geo_names.csv`, audit: `src/data_pipeline/quality/graph_rag/layer1_audit.py`. Why each rule exists (500-company profile): `docs/plans/graphrag_layer1_spec.md` §2.

Every build replaces all seven Gold tables (`graph_rag.*`, Gold catalog); there is no incremental state.

## Tables

| Table | Grain / key | Notes |
|---|---|---|
| `companies` | `cik` | Every CIK of `filing_entities`: filers (`is_universe`) and co-registrants. Latest name, SIC, state; fiscal calendar (`fiscal_year_end_month`, `fiscal_year_offset`) |
| `members` | `member_id` | One graph node per XBRL member of a key axis (`axes` in the rules): label, axis, vocabulary, display name, role, every local name seen |
| `company_members` | (`cik`, `member_id`) | Edge company → member (`edge`: `HAS_SEGMENT`, `SELLS`, `OPERATES_IN`…), first/last period end, filings |
| `metric_values` | (`cik`, `member_id`, `metric`, `fiscal_year`, `fiscal_period`) | One value per company total (`member_id` null) or member, metric and fiscal period (FY, Q1–Q4); concept used, `value_first_reported`, source fact and filing |
| `filing_events` | (`filing_id`, `item`) | 8-K items (`5.02`…), 9.01 (exhibits only) left out |
| `filing_references` | (`filing_id`, `target_filing_id`) | Exhibit Index entry whose SEC URL names another corpus filing's accession folder |
| `co_registrants` | (`filer_cik`, `cik`) | CIKs sharing a filing with its filer |

## Rules

- **Member ID.** Standard geography (vocabulary `country`, `stpr`, `srt`, `us-gaap`) is shared by all companies: `geo:<vocabulary>:<local name>` (`geo:country:CA` Canada and `geo:stpr:CA` California differ). Everything else is company-scoped: `<cik>:<label>:<normalized name>`, the local name without a trailing `(Segment)Member` and legal suffix (`Inc`, `LLC`, `Corp`, `Ltd`, `plc`; not `LP`), case and punctuation, so renames across years (`GoogleCloudMember` → `GoogleCloudSegmentMember`, `Zynga` → `ZyngaInc`) merge. Never the concept ID or namespace (versioned per filing) nor the label (drifts, `U [S]`).
- **Display name.** Country and US state codes from the CSV; otherwise the standard label of the latest filing's concept without ` [Member]`.
- **Role.** First matching regex of `roles` on the latest local name: `aggregate` (all other, corporate, eliminations, rest of world, non-US/international), `anonymous` (customer A, one customer, third largest tenant, 2022 acquisitions, series of individually immaterial), `class` (customer classes, generic product/service), else `entity`. Sample of the 500-company build: ~1/25 aggregate and 0/30 anonymous wrong; `entity` keeps some generic names (`DIYCustomer`), the cheaper error. Graph consumers keep only `entity` as named nodes.
- **Values of a member.** Only facts on a context with that one key axis, alone or with `ConsolidationItemsAxis = OperatingSegmentsMember`; facts with any other axis are not attributed.
- **Metrics.** Each metric is an ordered list of us-gaap concepts with a unit (`USD`, `USD/shares`, `shares`) and period type.
- **Fiscal calendar.** From each company's DEI: `fiscal_year_end_month` = month of the latest 10-K period end moved back 15 days (52/53-week years ending in early January count as December), `fiscal_year_offset` = mode over its 10-K and 10-Q filings of `DocumentFiscalYearFocus` − `year(s) + (month(s) > end month)` (a few filings are mislabelled, e.g. CrowdStrike 10-Ks 2023–2025). A period ending on date `d` (shifted `s = d − 15 days`) has fiscal year `year(s) + offset + (month(s) > end month)` and quarter `round(((month(s) − end month) mod 12) / 3) mod 4` (0 = year end). CIKs without a 10-K use the header `fiscal_year_end`.
- **Fiscal period.** Durations of 350–380 days ending at the year end are FY (10-Qs also report trailing twelve months, which are dropped); 80–115 days are Q1–Q4 (Kroger's first quarter is 16 weeks); instants take their quarter, the year end being FY, only on a day some duration of the company ends (not an acquisition date). Other durations (6 and 9 months) are dropped.
- **One value per key.** A concept on a face statement of its filing first (presentation role `<n> - Statement - …`: a listed concept found only in the notes is often a part, e.g. General Mills' joint-venture revenue tagged without its axis, or another measure, e.g. utility contract revenue), then concept order, the latest filing (restatements win), plain member context, highest `decimals` (INF first), fact ID. `value_first_reported` takes the same order from the earliest filing. Fallback concepts differ in meaning (cash with restricted cash, equity with NCI): `concept` says which one. Members of one company may come from different filings (restatement vintages): sum them only within one `source_filing_id`.

## Audit (`scripts/graph_rag/build_layer1.py`)

FAIL: duplicate keys; an edge, member, metric or co-registrant whose company or member is missing; a filing event or reference to a filing not in Silver; a metric value whose Silver fact is missing or has another value, concept or period; computed fiscal labels disagreeing with the filers' DEI on more than 2% of 10-K/10-Q filings. WARN: any such disagreement; universe companies without revenue, net income or total assets for their latest fiscal year (below 95%). The coverage report (`<gold-dir>/graph_rag_layer1_coverage.md`) lists members by label and role, metric coverage, the companies missing core metrics and the fiscal-label mismatches.
