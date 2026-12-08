"""Audit of the layer-1 Gold tables against Silver, plus a coverage report.

FAIL: duplicate keys, edges to missing nodes or filings, a metric value that
differs from its source fact, fiscal labels disagreeing with the filers' own
DEI labels on more than 2% of 10-K/10-Q filings. WARN: any such
disagreement, and universe companies missing revenue, net income or total
assets for their latest fiscal year (over 5%). The coverage report lists
what is missing so the rules can be reviewed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.data_pipeline.pipelines.graph_rag.layer1 import (
    SILVER_TABLES,
    register_tables,
    run_steps,
)
from src.data_pipeline.quality.native_rag.audit import AuditReport
from src.data_pipeline.storage.graph_rag.tables import LAYER1_TABLES
from src.data_pipeline.storage.iceberg import (
    open_gold_catalog_read_only,
    open_silver_catalog_read_only,
)

CALENDAR_FAIL_SHARE = 0.02
COVERAGE_WARN_SHARE = 0.95
CORE_METRICS = ("revenue", "net_income", "total_assets")

_ORPHANS = {
    "company_members.cik": "SELECT cik FROM g_company_members EXCEPT SELECT cik FROM g_companies",
    "company_members.member_id": (
        "SELECT member_id FROM g_company_members EXCEPT SELECT member_id FROM g_members"
    ),
    "metric_values.cik": "SELECT cik FROM g_metric_values EXCEPT SELECT cik FROM g_companies",
    "metric_values.member_id": (
        "SELECT member_id FROM g_metric_values WHERE member_id IS NOT NULL"
        " EXCEPT SELECT member_id FROM g_members"
    ),
    "members.cik": (
        "SELECT cik FROM g_members WHERE cik IS NOT NULL EXCEPT SELECT cik FROM g_companies"
    ),
    "co_registrants.cik": (
        "SELECT cik FROM g_co_registrants UNION SELECT filer_cik FROM g_co_registrants"
        " EXCEPT SELECT cik FROM g_companies"
    ),
    "filing_events.filing_id": (
        "SELECT filing_id FROM g_filing_events EXCEPT SELECT filing_id FROM filings"
    ),
    "filing_references.filing_id": (
        "SELECT filing_id FROM g_filing_references UNION"
        " SELECT target_filing_id FROM g_filing_references EXCEPT SELECT filing_id FROM filings"
    ),
}

# Fiscal year and period computed from the company calendar for each 10-K/10-Q
# DEI period end, next to the filer's own labels.
_CALENDAR = """
    WITH labeled AS (
        SELECT d.filing_id, d.form, d.period_end, d.fy_focus, d.fp_focus,
               fiscal_year(d.period_end, c.fiscal_year_end_month, c.fiscal_year_offset) AS fiscal_year,
               fiscal_quarter(d.period_end, c.fiscal_year_end_month) AS q
        FROM dei d JOIN g_companies c USING (cik)
        WHERE d.fy_focus IS NOT NULL AND d.period_end IS NOT NULL
    )
    SELECT filing_id, form, period_end, fy_focus, fp_focus, fiscal_year,
           CASE WHEN q = 0 THEN 'FY' ELSE 'Q' || q END AS fiscal_period
    FROM labeled
    ORDER BY filing_id
"""

# Latest fiscal year per universe company (with a full-year duration value:
# a later 10-Q already carries the year-end balance sheet), and which core
# metrics it has for that year.
_LATEST_FY = """
    WITH latest AS (
        SELECT cik, max(fiscal_year) AS fiscal_year FROM g_metric_values
        WHERE member_id IS NULL AND fiscal_period = 'FY' AND period_start IS NOT NULL
        GROUP BY cik
    )
    SELECT c.cik, c.company_name, l.fiscal_year, m.metric
    FROM g_companies c LEFT JOIN latest l USING (cik)
    LEFT JOIN g_metric_values m ON m.cik = c.cik AND m.fiscal_year = l.fiscal_year
         AND m.fiscal_period = 'FY' AND m.member_id IS NULL
    WHERE c.is_universe
"""


def _register_gold(con: duckdb.DuckDBPyConnection, gold_dir: Path) -> None:
    with open_gold_catalog_read_only(gold_dir) as catalog:
        names = tuple(table.name for table in LAYER1_TABLES)
        register_tables(con, catalog, "graph_rag", names, prefix="g_")


def _rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple[object, ...]]:
    return con.execute(sql).fetchall()


def _check_keys(con: duckdb.DuckDBPyConnection, report: AuditReport) -> None:
    for table in LAYER1_TABLES:
        key = ", ".join(table.key)
        duplicates = _rows(
            con,
            f"SELECT {key}, count(*) FROM g_{table.name} GROUP BY ALL HAVING count(*) > 1",
        )
        report.add(
            f"keys_unique.{table.name}", [str(d) for d in duplicates], f"key ({key})"
        )


def _check_orphans(con: duckdb.DuckDBPyConnection, report: AuditReport) -> None:
    for name, sql in _ORPHANS.items():
        orphans = [str(row[0]) for row in _rows(con, sql)]
        report.add(f"resolves.{name}", orphans, f"{len(orphans)} unresolved")


def _check_values(con: duckdb.DuckDBPyConnection, report: AuditReport) -> None:
    wrong = _rows(
        con,
        """
        SELECT m.source_fact_id, m.value, m.concept, m.period_end
        FROM g_metric_values m
        LEFT JOIN xbrl_facts f ON f.fact_id = m.source_fact_id
        LEFT JOIN xbrl_concepts co ON co.concept_id = f.concept_id
        LEFT JOIN xbrl_contexts c ON c.context_key = f.context_key
        WHERE f.fact_id IS NULL OR CAST(f.numeric_value AS DOUBLE) <> m.value
           OR co.local_name <> m.concept
           OR coalesce(c.end_date, c.instant_date) <> m.period_end
           OR c.start_date IS DISTINCT FROM m.period_start
        """,
    )
    report.add(
        "metric_values.match_source",
        [str(row) for row in wrong],
        f"{len(wrong)} values whose Silver fact is missing or has another value, concept or period",
    )


def _check_calendar(con: duckdb.DuckDBPyConnection, report: AuditReport) -> list[str]:
    labeled = _rows(con, _CALENDAR)
    total = len(labeled)
    rows = [r for r in labeled if (r[5], r[6]) != (r[3], r[4])]
    share = len(rows) / total if total else 0.0
    samples = [str(row) for row in rows]
    report.add(
        "fiscal_calendar.matches_dei",
        samples,
        f"{len(rows)}/{total} 10-K/10-Q filings ({share:.2%}) disagree with their DEI labels",
        warn=share <= CALENDAR_FAIL_SHARE,
    )
    return samples


def _check_coverage(
    con: duckdb.DuckDBPyConnection, report: AuditReport
) -> dict[str, list[str]]:
    rows = _rows(con, _LATEST_FY)
    companies = {(cik, name) for cik, name, _, _ in rows}
    missing: dict[str, list[str]] = {}
    for metric in CORE_METRICS:
        have = {cik for cik, _, _, m in rows if m == metric}
        missing[metric] = sorted(
            f"{name} ({cik})" for cik, name in companies if cik not in have
        )
        share = 1 - len(missing[metric]) / len(companies) if companies else 0.0
        report.add(
            f"coverage.{metric}",
            missing[metric] if share < COVERAGE_WARN_SHARE else [],
            f"{share:.1%} of {len(companies)} universe companies have it for their latest FY",
            warn=True,
        )
    return missing


def _coverage_markdown(
    con: duckdb.DuckDBPyConnection, missing: dict[str, list[str]], calendar: list[str]
) -> str:
    def table(sql: str) -> str:
        return str(con.execute(sql).df().to_markdown(index=False))

    parts = [
        "# GraphRAG layer 1: coverage",
        "## Members by label and role",
        table(
            "SELECT label, role, count(*) AS members, count(DISTINCT cik) AS companies"
            " FROM g_members GROUP BY ALL ORDER BY label, members DESC"
        ),
        "## Metrics (company totals)",
        table(
            "SELECT metric, count(DISTINCT cik) AS companies,"
            " count(DISTINCT cik) FILTER (WHERE fiscal_period = 'FY' AND fiscal_year = 2025) AS fy2025,"
            " min(fiscal_year) AS first_fy, max(fiscal_year) AS last_fy, count(*) AS rows,"
            " count(*) FILTER (WHERE value <> value_first_reported) AS revised"
            " FROM g_metric_values WHERE member_id IS NULL GROUP BY metric ORDER BY companies DESC"
        ),
        "## Metrics by member (company members with a value)",
        table(
            "SELECT mb.label, v.metric, count(DISTINCT v.member_id) AS members,"
            " count(DISTINCT v.cik) AS companies, count(*) AS rows"
            " FROM g_metric_values v JOIN g_members mb USING (member_id)"
            " GROUP BY ALL ORDER BY rows DESC LIMIT 30"
        ),
    ]
    for metric, names in missing.items():
        parts += [
            f"## Missing {metric} for the latest FY ({len(names)})",
            "\n".join(f"- {n}" for n in names),
        ]
    parts += [
        f"## Fiscal label mismatches ({len(calendar)})",
        "\n".join(f"- {c}" for c in calendar[:50]),
    ]
    return "\n\n".join(parts) + "\n"


def audit_layer1(
    con: duckdb.DuckDBPyConnection, data_dir: Path, gold_dir: Path, coverage_path: Path
) -> AuditReport:
    """Check the stored layer-1 tables; write the coverage report to `coverage_path`."""

    with open_silver_catalog_read_only(data_dir) as catalog:
        register_tables(con, catalog, "sec_filings", SILVER_TABLES)
    _register_gold(con, gold_dir)
    run_steps(con, ("inst", "dei"))
    report = AuditReport()
    _check_keys(con, report)
    _check_orphans(con, report)
    _check_values(con, report)
    calendar = _check_calendar(con, report)
    missing = _check_coverage(con, report)
    coverage_path.write_text(
        _coverage_markdown(con, missing, calendar), encoding="utf-8"
    )
    return report
