"""GraphRAG layer 1: graph nodes, edges and metric values from Silver, no LLM.

One DuckDB connection reads the Silver Parquet files read-only, builds every
table with SQL and the rules of `config/graph_rag_layer1.toml`, then the Gold
tables are replaced as a whole. Model and rules: docs/data/graph_rag_model.md.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import duckdb
import pyarrow as pa
from pyiceberg.catalog import Catalog

from src.data_pipeline.pipelines.graph_rag.rules import (
    UNIT_EXPRESSIONS,
    Layer1Rules,
)
from src.data_pipeline.storage.graph_rag.layer1 import LAYER1_TABLES
from src.data_pipeline.storage.iceberg import (
    open_gold_catalog,
    open_silver_catalog_read_only,
    parquet_files,
)

SILVER_TABLES = (
    "filings",
    "filing_entities",
    "sections",
    "exhibits",
    "xbrl_instances",
    "xbrl_contexts",
    "xbrl_units",
    "xbrl_concepts",
    "xbrl_facts",
    "xbrl_dimensions",
    "xbrl_labels",
    "xbrl_networks",
    "xbrl_relationships",
)

# A fiscal year of 350-380 days (52/53-week years measured 363-370 days on
# 500-company Silver), a quarter of 80-115 (Kroger's first quarter: 16 weeks).
FY_DAYS = (350, 380)
QUARTER_DAYS = (80, 115)

# Fiscal year and quarter (0 = year end) of a date for a company calendar.
# Dates move back 15 days so 52/53-week years ending in early January count
# in December.
_MACROS = """
CREATE OR REPLACE MACRO fiscal_year(d, fye_month, fy_offset) AS
    year(d - 15) + fy_offset + CASE WHEN month(d - 15) > fye_month THEN 1 ELSE 0 END;
CREATE OR REPLACE MACRO fiscal_quarter(d, fye_month) AS
    CAST(round(((month(d - 15) - fye_month + 12) % 12) / 3.0) AS INTEGER) % 4;
"""

_US_GAAP = "http://fasb.org/us-gaap/%"
_DEI = "http://xbrl.sec.gov/dei/%"
_SPACES = r"[\s\x{00A0}]+"  # RE2: whitespace and no-break space


def connect(
    memory_limit: str, temp_dir: Path, threads: int | None = None
) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection capped at `memory_limit`, spilling to `temp_dir`."""

    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET temp_directory = '{temp_dir}'")
    con.execute(f"SET threads = {threads or os.cpu_count() or 1}")
    con.execute("SET preserve_insertion_order = false")
    return con


def register_tables(
    con: duckdb.DuckDBPyConnection,
    catalog: Catalog,
    namespace: str,
    names: tuple[str, ...],
    prefix: str = "",
) -> None:
    """Expose each Iceberg table's current data files as DuckDB view `<prefix><name>`."""

    for name in names:
        table = catalog.load_table(f"{namespace}.{name}")
        files = parquet_files(table)
        if not files:  # an empty table has no data file
            con.register(f"{prefix}{name}", table.schema().as_arrow().empty_table())
            continue
        listing = ", ".join(f"'{path}'" for path in files)
        con.execute(
            f"CREATE OR REPLACE VIEW {prefix}{name} AS SELECT * FROM read_parquet([{listing}])"
        )


def register_rules(con: duckdb.DuckDBPyConnection, rules: Layer1Rules) -> None:
    """The rules as DuckDB tables `axes`, `roles`, `metric_concepts`, `geo_names`, `exchanges`."""

    tables = {
        "axes": [axis.model_dump() for axis in rules.axes],
        "roles": [
            {
                "priority": i,
                "role": r.role,
                "labels": list(r.labels),
                "pattern": r.pattern,
            }
            for i, r in enumerate(rules.roles)
        ],
        "metric_concepts": [
            {
                "metric": m.metric,
                "concept": concept,
                "concept_rank": rank,
                "unit": m.unit,
                "unit_expression": UNIT_EXPRESSIONS[m.unit],
                "period_type": m.period,
            }
            for m in rules.metrics
            for rank, concept in enumerate(m.concepts)
        ],
        "geo_names": [
            {"vocabulary": vocabulary, "code": code, "name": name}
            for (vocabulary, code), name in rules.geo_names.items()
        ],
        "exchanges": [
            {"priority": i, **exchange.model_dump()}
            for i, exchange in enumerate(rules.exchanges)
        ],
    }
    schemas = {
        "roles": pa.schema(
            [
                ("priority", pa.int32()),
                ("role", pa.string()),
                ("labels", pa.list_(pa.string())),
                ("pattern", pa.string()),
            ]
        )
    }
    for name, rows in tables.items():
        arrow = pa.Table.from_pylist(rows, schema=schemas.get(name))
        con.register(f"{name}_source", arrow)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * FROM {name}_source"
        )
        con.unregister(f"{name}_source")


# Step by step; every step is a temp table the next ones and the tests read.
_STEPS: tuple[tuple[str, str], ...] = (
    (
        "inst",
        """
        SELECT i.instance_id, f.filing_id, f.cik, f.form, f.filing_date
        FROM xbrl_instances i JOIN filings f USING (filing_id)
        """,
    ),
    (
        # DEI of each 10-K/10-Q: the filer's own fiscal year and period labels.
        "dei",
        f"""
        SELECT inst.filing_id, inst.cik, inst.form, inst.filing_date,
               max(TRY_CAST(f.normalized_value AS INTEGER))
                   FILTER (WHERE co.local_name = 'DocumentFiscalYearFocus') AS fy_focus,
               max(f.normalized_value)
                   FILTER (WHERE co.local_name = 'DocumentFiscalPeriodFocus') AS fp_focus,
               max(TRY_CAST(f.normalized_value AS DATE))
                   FILTER (WHERE co.local_name = 'DocumentPeriodEndDate') AS period_end
        FROM xbrl_facts f
        JOIN xbrl_concepts co ON co.concept_id = f.concept_id
        JOIN inst ON inst.instance_id = f.instance_id
        WHERE inst.form IN ('10-K', '10-Q') AND co.namespace_uri LIKE '{_DEI}'
          AND co.local_name IN ('DocumentFiscalYearFocus', 'DocumentFiscalPeriodFocus', 'DocumentPeriodEndDate')
        GROUP BY ALL
        """,
    ),
    (
        # Fiscal calendar per CIK: month the year ends in (latest 10-K, moved
        # back 15 days) and the offset of the company's year label (mode over
        # its 10-Ks and 10-Qs: some filers mislabel a few, e.g. CrowdStrike
        # 10-Ks 2023-2025 say the year before). CIKs without a 10-K use the
        # header's fiscal_year_end and offset 0.
        "calendar",
        """
        WITH labeled AS (
            SELECT cik, form, filing_date, fy_focus, period_end
            FROM dei WHERE fy_focus IS NOT NULL AND period_end IS NOT NULL
        ), fye AS (
            SELECT cik, arg_max(month(period_end - 15), filing_date) AS fye_month
            FROM labeled WHERE form = '10-K' GROUP BY cik
        ), from_10k AS (
            SELECT cik, any_value(fye_month) AS fye_month,
                   mode(fy_focus - fiscal_year(period_end, fye_month, 0)) AS fy_offset
            FROM labeled JOIN fye USING (cik) GROUP BY cik
        ), from_header AS (
            SELECT cik, arg_max(fiscal_year_end, filing_date) AS mmdd
            FROM filing_entities WHERE regexp_matches(fiscal_year_end, '^(0[1-9]|1[0-2])[0-3][0-9]$')
            GROUP BY cik
        ), header_month AS (
            SELECT cik, CASE WHEN CAST(right(mmdd, 2) AS INTEGER) <= 15
                             THEN (CAST(left(mmdd, 2) AS INTEGER) + 10) % 12 + 1
                             ELSE CAST(left(mmdd, 2) AS INTEGER) END AS fye_month
            FROM from_header
        )
        SELECT c.cik, coalesce(k.fye_month, h.fye_month, 12) AS fye_month, coalesce(k.fy_offset, 0) AS fy_offset
        FROM (SELECT DISTINCT cik FROM filing_entities) c
        LEFT JOIN from_10k k USING (cik) LEFT JOIN header_month h USING (cik)
        """,
    ),
    (
        "companies",
        """
        SELECT e.cik,
               arg_max(e.company_name, e.filing_date) AS company_name,
               arg_max(e.sic, e.filing_date) AS sic,
               arg_max(e.sic_description, e.filing_date) AS sic_description,
               arg_max(e.state_of_incorporation, e.filing_date) AS state_of_incorporation,
               e.cik IN (SELECT cik FROM filings) AS is_universe,
               any_value(cal.fye_month) AS fiscal_year_end_month,
               any_value(cal.fy_offset) AS fiscal_year_offset
        FROM filing_entities e JOIN calendar cal USING (cik)
        GROUP BY e.cik
        """,
    ),
    (
        # One row per context: dimension count, key-axis count, and whether it
        # is a segment's "operating segments" view (ConsolidationItemsAxis).
        "context_dims",
        """
        SELECT d.context_key, count(*) AS n_dims,
               count(*) FILTER (WHERE ax.local_name IN (SELECT axis FROM axes)) AS n_key,
               bool_or(ax.local_name = 'ConsolidationItemsAxis'
                       AND m.local_name = 'OperatingSegmentsMember') AS operating
        FROM xbrl_dimensions d
        JOIN xbrl_concepts ax ON ax.concept_id = d.dimension_concept_id
        LEFT JOIN xbrl_concepts m ON m.concept_id = d.member_concept_id
        GROUP BY d.context_key
        """,
    ),
    (
        # Every key-axis member occurrence, with its member ID: standard
        # geography is shared by all companies, anything else is scoped to the
        # company and keyed by the normalized local name (drops a trailing
        # (Segment)Member and legal suffix, case and punctuation: renames
        # across years merge). LP stays: an LLC and an LP of one name differ.
        "key_dims",
        """
        WITH raw AS (
            SELECT d.context_key, inst.cik, inst.filing_id, inst.filing_date,
                   coalesce(c.end_date, c.instant_date) AS period_end,
                   a.label, a.edge, a.axis, m.local_name AS member, d.member_concept_id,
                   CASE WHEN m.is_extension THEN 'extension'
                        WHEN m.namespace_uri LIKE '%/country/%' THEN 'country'
                        WHEN m.namespace_uri LIKE '%/stpr/%' THEN 'stpr'
                        WHEN m.namespace_uri LIKE 'http://fasb.org/srt/%' THEN 'srt'
                        WHEN m.namespace_uri LIKE 'http://fasb.org/us-gaap/%' THEN 'us-gaap'
                        ELSE 'other' END AS vocabulary
            FROM xbrl_dimensions d
            JOIN xbrl_concepts ax ON ax.concept_id = d.dimension_concept_id
            JOIN axes a ON a.axis = ax.local_name
            JOIN xbrl_concepts m ON m.concept_id = d.member_concept_id
            JOIN xbrl_contexts c ON c.context_key = d.context_key
            JOIN inst ON inst.instance_id = c.instance_id
        ), normalized AS (
            SELECT *, lower(regexp_replace(regexp_replace(regexp_replace(
                       member, '((Segments?)?Member)+$', ''),
                       '(Inc|LLC|Corp|Corporation|Ltd|Limited|Plc|PLC)$', ''),
                       '[^A-Za-z0-9]', '', 'g')) AS norm
            FROM raw
        )
        SELECT *,
               CASE WHEN label = 'Geography' AND vocabulary IN ('country', 'stpr', 'srt', 'us-gaap')
                    THEN 'geo:' || vocabulary || ':' || member
                    ELSE cik || ':' || label || ':' || CASE WHEN norm = '' THEN lower(member) ELSE norm END
               END AS member_id
        FROM normalized
        """,
    ),
    (
        "member_latest",
        """
        SELECT member_id, any_value(label) AS label, arg_max(axis, filing_date) AS axis,
               arg_max(vocabulary, filing_date) AS vocabulary,
               CASE WHEN starts_with(member_id, 'geo:') THEN NULL ELSE any_value(cik) END AS cik,
               arg_max(member, filing_date) AS latest_member,
               arg_max(member_concept_id, filing_date) AS latest_concept_id,
               list(DISTINCT member ORDER BY member) AS local_names
        FROM key_dims GROUP BY member_id
        """,
    ),
    (
        # Audit firms (10-K DEI AuditorFirmId/AuditorName, required for years
        # ending after 2021-12-15) and listing exchanges (DEI
        # SecurityExchangeName on any cover page) of each filing, as nodes
        # shared by all companies: `auditor:pcaob:<PCAOB firm ID>` and
        # `exchange:<DEI code>`. A filing may name several firms (auditor
        # change, co-registrants), each in its own context: IDs and names
        # (deduped ignoring case and punctuation) pair within a context, in
        # document order when their counts match, otherwise the ID keeps no
        # name. A name without an ID takes the ID other filings pair with it,
        # else `auditor:name:<name>`. Most exchange names stay text (Arelle
        # lacks the ixt-sec transform): the `exchanges` rules map them to a
        # code; DEI `NONE` and unmatched text are dropped.
        "dei_parties",
        f"""
        WITH facts AS (
            SELECT inst.cik, inst.filing_id, inst.filing_date, f.context_key, co.local_name,
                   f.fact_order, coalesce(c.end_date, c.instant_date) AS period_end, f.normalized_value,
                   trim(regexp_replace(coalesce(f.normalized_value, f.raw_value), '{_SPACES}', ' ', 'g')) AS value,
                   trim(regexp_replace(f.raw_value, '{_SPACES}', ' ', 'g')) AS raw
            FROM xbrl_facts f
            JOIN xbrl_concepts co ON co.concept_id = f.concept_id
            JOIN xbrl_contexts c ON c.context_key = f.context_key
            JOIN inst ON inst.instance_id = f.instance_id
            WHERE co.namespace_uri LIKE '{_DEI}'
              AND co.local_name IN ('AuditorFirmId', 'AuditorName', 'SecurityExchangeName')
        ), audit_filings AS (
            SELECT cik, filing_id, filing_date, max(period_end) AS period_end
            FROM facts WHERE local_name <> 'SecurityExchangeName' GROUP BY ALL
        ), ids AS (
            SELECT filing_id, context_key, value AS firm_id,
                   row_number() OVER (PARTITION BY filing_id, context_key ORDER BY min(fact_order), value) AS n
            FROM facts WHERE local_name = 'AuditorFirmId' AND regexp_matches(value, '^[0-9]+$')
            GROUP BY filing_id, context_key, value
        ), names AS (
            SELECT filing_id, context_key, lower(regexp_replace(value, '[^A-Za-z0-9]', '', 'g')) AS name_key,
                   arg_min(value, fact_order) AS name,
                   row_number() OVER (PARTITION BY filing_id, context_key ORDER BY min(fact_order), name_key) AS n
            FROM facts WHERE local_name = 'AuditorName' AND regexp_matches(value, '[A-Za-z]')
            GROUP BY filing_id, context_key, name_key
        ), counts AS (
            SELECT filing_id, context_key, count(*) FILTER (WHERE kind = 'id') AS n_ids,
                   count(*) FILTER (WHERE kind = 'name') AS n_names
            FROM (SELECT filing_id, context_key, 'id' AS kind FROM ids
                  UNION ALL SELECT filing_id, context_key, 'name' FROM names)
            GROUP BY ALL
        ), paired AS (
            SELECT i.filing_id, CAST(CAST(i.firm_id AS BIGINT) AS VARCHAR) AS firm_id, m.name_key, m.name
            FROM ids i JOIN counts c USING (filing_id, context_key)
            LEFT JOIN names m ON m.filing_id = i.filing_id AND m.context_key = i.context_key
                 AND m.n = i.n AND c.n_ids = c.n_names
        ), name_ids AS (
            -- The firm ID most filings pair with a name, for names without one.
            SELECT name_key, arg_max(firm_id, (n, firm_id)) AS firm_id
            FROM (SELECT name_key, firm_id, count(*) AS n FROM paired
                  WHERE name_key IS NOT NULL GROUP BY ALL)
            GROUP BY name_key
        ), auditors AS (
            SELECT filing_id, 'auditor:pcaob:' || firm_id AS member_id, name FROM paired
            UNION ALL
            SELECT m.filing_id, coalesce('auditor:pcaob:' || r.firm_id, 'auditor:name:' || m.name_key), m.name
            FROM names m JOIN counts c USING (filing_id, context_key) LEFT JOIN name_ids r USING (name_key)
            WHERE c.n_ids = 0
        ), listings AS (
            SELECT cik, filing_id, filing_date, period_end, raw,
                   CASE WHEN normalized_value IS NOT NULL THEN nullif(normalized_value, 'NONE')
                        ELSE (SELECT e.code FROM exchanges e WHERE regexp_matches(raw, e.pattern, 'i')
                              ORDER BY e.priority LIMIT 1) END AS code
            FROM facts WHERE local_name = 'SecurityExchangeName'
        )
        SELECT a.cik, a.filing_id, a.filing_date, a.period_end, d.member_id, 'Auditor' AS label,
               CASE WHEN starts_with(d.member_id, 'auditor:pcaob:') THEN 'AuditorFirmId' ELSE 'AuditorName' END AS axis,
               'AUDITED_BY' AS edge, d.name AS display_name, d.name AS local_name
        FROM auditors d JOIN audit_filings a USING (filing_id)
        UNION ALL
        SELECT l.cik, l.filing_id, l.filing_date, l.period_end, 'exchange:' || l.code, 'Exchange',
               'SecurityExchangeName', 'LISTED_ON', coalesce(e.name, l.code), l.raw
        FROM listings l LEFT JOIN exchanges e USING (code) WHERE l.code IS NOT NULL
        """,
    ),
    (
        "members",
        """
        WITH labels AS (
            SELECT concept_id, min(regexp_replace(label_text, '\\s*\\[Member\\]$', '')) AS label_text
            FROM xbrl_labels
            WHERE role_uri = 'http://www.xbrl.org/2003/role/label' AND language LIKE 'en%'
              AND concept_id IN (SELECT latest_concept_id FROM member_latest)
            GROUP BY concept_id
        )
        SELECT m.member_id, m.cik, m.label, m.axis, m.vocabulary,
               coalesce(g.name, l.label_text, m.latest_member) AS display_name,
               coalesce((SELECT r.role FROM roles r
                         WHERE (len(r.labels) = 0 OR list_contains(r.labels, m.label))
                           AND regexp_matches(m.latest_member, r.pattern)
                         ORDER BY r.priority LIMIT 1), 'entity') AS role,
               m.local_names
        FROM member_latest m
        LEFT JOIN geo_names g ON g.vocabulary = m.vocabulary AND g.code = m.latest_member
        LEFT JOIN labels l ON l.concept_id = m.latest_concept_id
        UNION ALL
        -- Display name: the name the most filings use for the node.
        SELECT d.member_id, NULL, any_value(d.label), any_value(d.axis), 'dei',
               coalesce(any_value(n.display_name), 'PCAOB firm ' || replace(d.member_id, 'auditor:pcaob:', '')),
               'entity',
               coalesce(list(DISTINCT d.local_name ORDER BY d.local_name) FILTER (WHERE d.local_name IS NOT NULL), [])
        FROM dei_parties d
        LEFT JOIN (SELECT member_id, arg_max(display_name, (n, display_name)) AS display_name
                   FROM (SELECT member_id, display_name, count(DISTINCT filing_id) AS n FROM dei_parties
                         WHERE display_name IS NOT NULL GROUP BY ALL)
                   GROUP BY member_id) n USING (member_id)
        GROUP BY d.member_id
        """,
    ),
    (
        "company_members",
        """
        SELECT cik, member_id, any_value(edge) AS edge, min(period_end) AS first_period_end,
               max(period_end) AS last_period_end, count(DISTINCT filing_id) AS filings
        FROM key_dims GROUP BY cik, member_id
        UNION ALL
        SELECT cik, member_id, any_value(edge), min(period_end), max(period_end),
               count(DISTINCT filing_id)
        FROM dei_parties GROUP BY cik, member_id
        """,
    ),
    (
        # Contexts whose values belong to one member: a single key axis, alone
        # or with ConsolidationItemsAxis = OperatingSegmentsMember (rank 1).
        "value_contexts",
        """
        SELECT k.context_key, k.member_id, CASE WHEN c.n_dims = 1 THEN 0 ELSE 1 END AS context_rank
        FROM key_dims k JOIN context_dims c USING (context_key)
        WHERE c.n_key = 1 AND (c.n_dims = 1 OR (c.n_dims = 2 AND c.operating))
        """,
    ),
    (
        # Concepts on a face financial statement of each instance (EDGAR role
        # definitions read "<n> - Statement - <title>"). A listed concept
        # found only in the notes is often a part (General Mills' joint
        # venture revenue tagged without its axis) or another measure (utility
        # contract revenue beside total operating revenue).
        "statement_concepts",
        """
        SELECT DISTINCT n.instance_id, r.target_concept_id AS concept_id
        FROM xbrl_networks n JOIN xbrl_relationships r USING (network_id)
        WHERE n.linkbase_type = 'presentation' AND n.role_definition LIKE '% - Statement - %'
        """,
    ),
    (
        "metric_facts",
        f"""
        SELECT f.fact_id, inst.cik, inst.filing_id, inst.filing_date, v.member_id,
               coalesce(v.context_rank, 0) AS context_rank, s.concept_id IS NOT NULL AS on_statement,
               mc.metric, mc.concept, mc.concept_rank, mc.unit, c.period_type, c.start_date,
               coalesce(c.end_date, c.instant_date) AS period_end,
               CAST(f.numeric_value AS DOUBLE) AS value,
               CASE WHEN f.decimals = 'INF' THEN 1000
                    ELSE coalesce(TRY_CAST(f.decimals AS INTEGER), -1000) END AS precision
        FROM xbrl_facts f
        JOIN xbrl_concepts co ON co.concept_id = f.concept_id
        JOIN metric_concepts mc ON mc.concept = co.local_name
        JOIN xbrl_contexts c ON c.context_key = f.context_key
        JOIN xbrl_units u ON u.unit_key = f.unit_key
        JOIN inst ON inst.instance_id = f.instance_id
        LEFT JOIN value_contexts v ON v.context_key = f.context_key
        LEFT JOIN statement_concepts s ON s.instance_id = f.instance_id AND s.concept_id = f.concept_id
        WHERE co.namespace_uri LIKE '{_US_GAAP}' AND f.numeric_value IS NOT NULL
          AND u.normalized_expression = mc.unit_expression AND c.period_type = mc.period_type
          AND (v.member_id IS NOT NULL OR (c.segment_xml IS NULL AND c.scenario_xml IS NULL))
        """,
    ),
    (
        # Fiscal period of each fact: FY for a year ending at the fiscal year
        # end (10-Qs also report trailing twelve months), Q1-Q4 for a
        # quarter; instants take their quarter, Q4 being the year end (FY),
        # when a duration of the company ends that day (not an acquisition date).
        "labeled_facts",
        f"""
        WITH period_ends AS (
            SELECT DISTINCT cik, period_end FROM metric_facts WHERE period_type = 'duration'
        ), dated AS (
            SELECT m.*, fiscal_year(m.period_end, cal.fye_month, cal.fy_offset) AS fiscal_year,
                   fiscal_quarter(m.period_end, cal.fye_month) AS q,
                   date_diff('day', m.start_date, m.period_end) AS days,
                   p.period_end IS NOT NULL AS at_period_end
            FROM metric_facts m JOIN calendar cal USING (cik)
            LEFT JOIN period_ends p USING (cik, period_end)
        )
        SELECT *, CASE
            WHEN period_type = 'instant' AND at_period_end THEN CASE WHEN q = 0 THEN 'FY' ELSE 'Q' || q END
            WHEN days BETWEEN {FY_DAYS[0]} AND {FY_DAYS[1]} AND q = 0 THEN 'FY'
            WHEN days BETWEEN {QUARTER_DAYS[0]} AND {QUARTER_DAYS[1]}
                THEN 'Q' || CASE WHEN q = 0 THEN 4 ELSE q END
            END AS fiscal_period
        FROM dated
        """,
    ),
    (
        # One value per (company, member, metric, fiscal period): a concept on
        # a face statement, the first concept of the metric, then the latest
        # filing (restatements win), the plain member context, the most precise
        # fact. value_first_reported: same order from the earliest filing.
        # Filing first would let a later statement's fallback concept (equity
        # with NCI, cash with restricted cash) replace the period's own one.
        "metric_values",
        """
        WITH ranked AS (
            SELECT *,
                   row_number() OVER (PARTITION BY cik, member_id, metric, fiscal_year, fiscal_period
                                      ORDER BY on_statement DESC, concept_rank, filing_date DESC, context_rank, precision DESC, fact_id)
                       AS latest_rank,
                   first_value(value) OVER (PARTITION BY cik, member_id, metric, fiscal_year, fiscal_period
                                            ORDER BY on_statement DESC, concept_rank, filing_date, context_rank, precision DESC, fact_id)
                       AS value_first_reported,
                   count(DISTINCT filing_id) OVER (PARTITION BY cik, member_id, metric, fiscal_year, fiscal_period)
                       AS filings
            FROM labeled_facts WHERE fiscal_period IS NOT NULL
        )
        SELECT cik, member_id, metric, fiscal_year, fiscal_period,
               CASE WHEN period_type = 'duration' THEN start_date END AS period_start, period_end,
               value, unit, concept, value_first_reported, filings,
               fact_id AS source_fact_id, filing_id AS source_filing_id
        FROM ranked WHERE latest_rank = 1
        """,
    ),
    (
        "filing_events",
        """
        SELECT DISTINCT s.filing_id, f.cik, f.filing_date,
               regexp_replace(s.section_code, '^ITEM\\s+', '') AS item
        FROM sections s JOIN filings f USING (filing_id)
        WHERE f.form = '8-K' AND s.section_kind = 'item' AND s.section_code IS NOT NULL
          AND s.section_code <> 'ITEM 9.01'
        """,
    ),
    (
        # Exhibit Index entries pointing to another filing of the corpus by
        # its accession folder in the SEC URL.
        "filing_references",
        """
        SELECT e.filing_id, t.filing_id AS target_filing_id,
               arg_min(e.exhibit_number, e.exhibit_ordinal) AS exhibit_number,
               arg_min(e.description, e.exhibit_ordinal) AS description
        FROM exhibits e
        JOIN filings t ON replace(t.accession_number, '-', '')
                          = regexp_extract(e.href, '/Archives/edgar/data/[0-9]+/([0-9]{18})/', 1)
        WHERE e.resolved_document_id IS NULL AND t.filing_id <> e.filing_id
        GROUP BY e.filing_id, t.filing_id
        """,
    ),
    (
        "co_registrants",
        """
        SELECT f.cik AS filer_cik, e.cik, count(DISTINCT f.filing_id) AS filings,
               min(f.filing_date) AS first_filing_date, max(f.filing_date) AS last_filing_date
        FROM filing_entities e JOIN filings f USING (filing_id)
        WHERE e.cik <> f.cik
        GROUP BY f.cik, e.cik
        """,
    ),
)


def run_steps(
    con: duckdb.DuckDBPyConnection, names: tuple[str, ...] | None = None
) -> dict[str, float]:
    """Run the steps (all, or `names` in order) as temp tables; seconds per step."""

    con.execute(_MACROS)
    seconds: dict[str, float] = {}
    for name, sql in _STEPS:
        if names is not None and name not in names:
            continue
        started = perf_counter()
        con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS {sql}")
        seconds[name] = round(perf_counter() - started, 1)
    return seconds


def gold_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pa.Table]:
    """The built temp tables in their Gold schemas; a null in a required column raises."""

    tables: dict[str, pa.Table] = {}
    for table in LAYER1_TABLES:
        schema = table.spec.arrow_schema
        arrow = con.execute(
            f"SELECT {', '.join(schema.names)} FROM {table.name}"
        ).to_arrow_table()
        for field in schema:
            if not field.nullable and arrow.column(field.name).null_count:
                raise ValueError(f"{table.name}.{field.name} has nulls")
        tables[table.name] = arrow.cast(schema)
    return tables


def write_gold(gold_dir: Path, tables: dict[str, pa.Table]) -> None:
    """Replace every layer-1 Gold table with the given rows."""

    with open_gold_catalog(gold_dir) as catalog:
        for table in LAYER1_TABLES:
            if catalog.table_exists(table.spec.identifier):
                catalog.purge_table(table.spec.identifier)
            iceberg, _ = table.spec.open(catalog, gold_dir)
            iceberg.append(tables[table.name])


@dataclass(frozen=True)
class Layer1Summary:
    rows: dict[str, int]
    seconds: dict[str, float]


def build_layer1(
    con: duckdb.DuckDBPyConnection, data_dir: Path, gold_dir: Path, rules: Layer1Rules
) -> Layer1Summary:
    """Build every layer-1 table from the Silver under `data_dir` into Gold."""

    with open_silver_catalog_read_only(data_dir) as catalog:
        register_tables(con, catalog, "sec_filings", SILVER_TABLES)
    register_rules(con, rules)
    seconds = run_steps(con)
    tables = gold_tables(con)
    started = perf_counter()
    write_gold(gold_dir, tables)
    seconds["write_gold"] = round(perf_counter() - started, 1)
    return Layer1Summary({name: t.num_rows for name, t in tables.items()}, seconds)
