"""Arrow schemas of the GraphRAG layer-1 Gold tables (`graph_rag.*`).

Model and rules: docs/data/graph_rag_model.md. Member IDs are readable
strings: `<cik>:<label>:<normalized name>` for company-scoped members,
`geo:<vocabulary>:<code>` for standard geography shared by all companies,
`auditor:pcaob:<firm ID>` and `exchange:<DEI code>` for DEI cover-page nodes.
"""

from __future__ import annotations

import pyarrow as pa


def _field(name: str, kind: pa.DataType, *, nullable: bool = False) -> pa.Field:
    return pa.field(name, kind, nullable=nullable)


COMPANIES_SCHEMA = pa.schema(
    [
        _field("cik", pa.string()),
        _field("company_name", pa.string()),
        _field("sic", pa.string(), nullable=True),
        _field("sic_description", pa.string(), nullable=True),
        _field("state_of_incorporation", pa.string(), nullable=True),
        # False for co-registrants that never file alone (subsidiaries,
        # operating partnerships).
        _field("is_universe", pa.bool_()),
        # Fiscal calendar: month (1-12) the fiscal year ends in, and the
        # company's offset between the calendar year of that end and its own
        # fiscal year label (docs/data/graph_rag_model.md).
        _field("fiscal_year_end_month", pa.int32()),
        _field("fiscal_year_offset", pa.int32()),
    ]
)

MEMBERS_SCHEMA = pa.schema(
    [
        _field("member_id", pa.string()),
        # null for shared nodes (standard geography, auditors, exchanges)
        _field("cik", pa.string(), nullable=True),
        _field("label", pa.string()),
        _field("axis", pa.string()),
        _field(
            "vocabulary", pa.string()
        ),  # country, stpr, srt, us-gaap, extension, dei
        _field("display_name", pa.string()),
        _field("role", pa.string()),  # entity, aggregate, anonymous, class
        _field("local_names", pa.list_(pa.string())),
    ]
)

COMPANY_MEMBERS_SCHEMA = pa.schema(
    [
        _field("cik", pa.string()),
        _field("member_id", pa.string()),
        _field("edge", pa.string()),
        _field("first_period_end", pa.date32()),
        _field("last_period_end", pa.date32()),
        _field("filings", pa.int32()),
    ]
)

METRIC_VALUES_SCHEMA = pa.schema(
    [
        _field("cik", pa.string()),
        _field("member_id", pa.string(), nullable=True),  # null = company total
        _field("metric", pa.string()),
        _field("fiscal_year", pa.int32()),
        _field("fiscal_period", pa.string()),  # FY, Q1, Q2, Q3, Q4
        _field("period_start", pa.date32(), nullable=True),  # null for instants
        _field("period_end", pa.date32()),
        _field("value", pa.float64()),
        _field("unit", pa.string()),
        _field("concept", pa.string()),
        _field("value_first_reported", pa.float64()),
        _field("filings", pa.int32()),
        _field("source_fact_id", pa.string()),
        _field("source_filing_id", pa.string()),
    ]
)

FILING_EVENTS_SCHEMA = pa.schema(
    [
        _field("filing_id", pa.string()),
        _field("cik", pa.string()),
        _field("filing_date", pa.date32()),
        _field("item", pa.string()),  # 8-K item code, e.g. 5.02
    ]
)

FILING_REFERENCES_SCHEMA = pa.schema(
    [
        _field("filing_id", pa.string()),
        _field("target_filing_id", pa.string()),
        _field("exhibit_number", pa.string(), nullable=True),
        _field("description", pa.string(), nullable=True),
    ]
)

CO_REGISTRANTS_SCHEMA = pa.schema(
    [
        _field("filer_cik", pa.string()),
        _field("cik", pa.string()),
        _field("filings", pa.int32()),
        _field("first_filing_date", pa.date32()),
        _field("last_filing_date", pa.date32()),
    ]
)
