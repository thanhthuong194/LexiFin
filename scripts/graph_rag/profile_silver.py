"""Read-only profile of Silver for GraphRAG layer 1 (node and edge identity).

Each query answers one question behind a rule of docs/plans/graphrag_layer1_spec.md
section 2. Writes one CSV per query and summary.md to --out; never writes Silver.
On 500-company Silver: ~25 min (the facts joins), DuckDB capped by --memory.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from time import perf_counter

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.layer1 import (
    SILVER_TABLES,
    connect,
    register_tables,
)
from src.data_pipeline.storage.iceberg import open_silver_catalog_read_only

# Every dimension row with its axis, member, company and filing (dims); key-axis
# members with their standard label and normalized names (kml).
VIEWS = r"""
    CREATE OR REPLACE TEMP VIEW inst AS
    SELECT i.instance_id, f.filing_id, f.cik, f.form, f.filing_date, f.report_date
    FROM xbrl_instances i JOIN filings f USING (filing_id);

    CREATE OR REPLACE TEMP VIEW dims AS
    SELECT d.context_key, d.context_element, d.member_type,
           c.instance_id, inst.cik, inst.form, inst.filing_date,
           ax.local_name AS axis, ax.namespace_uri AS axis_ns, ax.is_extension AS axis_ext,
           m.local_name AS member, m.namespace_uri AS member_ns, m.is_extension AS member_ext,
           d.member_concept_id, d.typed_member_value,
           ctx_dims.n_dims
    FROM xbrl_dimensions d
    JOIN xbrl_contexts c USING (context_key)
    JOIN inst USING (instance_id)
    JOIN xbrl_concepts ax ON ax.concept_id = d.dimension_concept_id
    LEFT JOIN xbrl_concepts m ON m.concept_id = d.member_concept_id
    JOIN (SELECT context_key, count(*) AS n_dims FROM xbrl_dimensions GROUP BY 1) ctx_dims USING (context_key);
    CREATE OR REPLACE TEMP TABLE dims_m AS SELECT * FROM dims;
    CREATE OR REPLACE TEMP VIEW dims AS SELECT * FROM dims_m;
    CREATE OR REPLACE TEMP TABLE km AS
    SELECT DISTINCT cik, axis, member, member_ext, member_ns, member_concept_id, year(filing_date) AS yr, form
    FROM dims WHERE axis IN ('StatementBusinessSegmentsAxis','ProductOrServiceAxis','StatementGeographicalAxis','MajorCustomersAxis','BusinessAcquisitionAxis','LitigationCaseAxis','IndividualAxis','CounterpartyNameAxis','ScheduleOfEquityMethodInvestmentEquityMethodInvesteeNameAxis','LegalEntityAxis') AND member IS NOT NULL;

    -- standard label of each member concept (per namespace version)
    CREATE OR REPLACE TEMP TABLE mlabel AS
    SELECT concept_id, min(label_text) AS label
    FROM xbrl_labels
    WHERE role_uri = 'http://www.xbrl.org/2003/role/label' AND language LIKE 'en%'
      AND concept_id IN (SELECT DISTINCT member_concept_id FROM km)
    GROUP BY 1;

    CREATE OR REPLACE TEMP TABLE kml AS
    SELECT km.*, mlabel.label,
           lower(regexp_replace(regexp_replace(member, '(Segments?|Member|Reportable|Operating)', '', 'g'), '[^A-Za-z0-9]', '', 'g')) AS norm_name,
           lower(regexp_replace(regexp_replace(coalesce(mlabel.label, member), '(?i)\b(segments?|member|reportable|operating|\[member\])\b', '', 'g'), '[^A-Za-z0-9]', '', 'g')) AS norm_label
    FROM km LEFT JOIN mlabel ON mlabel.concept_id = km.member_concept_id;
"""

QUERIES: dict[str, str] = {
    "company_counts": """
        SELECT (SELECT count(DISTINCT cik) FROM filings) AS filer_ciks,
               (SELECT count(DISTINCT cik) FROM filing_entities) AS all_entity_ciks,
               (SELECT count(*) FROM filings) AS filings,
               (SELECT count(DISTINCT filing_id) FROM xbrl_instances) AS filings_with_xbrl

    """,
    "entity_roles": """
        SELECT entity_role, count(*) AS n, count(DISTINCT cik) AS ciks
        FROM filing_entities GROUP BY 1 ORDER BY 2 DESC

    """,
    "cik_not_filer": """
        SELECT count(DISTINCT e.cik) AS ciks_only_in_entities
        FROM filing_entities e WHERE e.cik NOT IN (SELECT cik FROM filings)

    """,
    "company_name_changes": """
        SELECT n_names, count(*) AS ciks FROM (
          SELECT cik, count(DISTINCT company_name) AS n_names
          FROM filing_entities WHERE cik IN (SELECT cik FROM filings) GROUP BY 1)
        GROUP BY 1 ORDER BY 1

    """,
    "fiscal_year_end_per_cik": """
        SELECT n_fye, count(*) AS ciks FROM (
          SELECT cik, count(DISTINCT fiscal_year_end) AS n_fye
          FROM filing_entities WHERE cik IN (SELECT cik FROM filings) GROUP BY 1)
        GROUP BY 1 ORDER BY 1

    """,
    "fiscal_year_end_values": """
        SELECT fiscal_year_end, count(DISTINCT cik) AS ciks
        FROM filing_entities WHERE cik IN (SELECT cik FROM filings)
        GROUP BY 1 ORDER BY 2 DESC LIMIT 30

    """,
    "dei_entity_vs_filer": """
        SELECT count(*) AS contexts,
               count(*) FILTER (WHERE ltrim(c.entity_identifier,'0') <> ltrim(inst.cik,'0')) AS entity_differs
        FROM xbrl_contexts c JOIN inst USING (instance_id)

    """,
    "axis_overview": """
        SELECT axis, axis_ns LIKE '%fasb.org/us-gaap%' AS us_gaap, axis_ns LIKE '%fasb.org/srt%' AS srt,
               bool_or(axis_ext) AS any_ext,
               count(DISTINCT cik) AS companies,
               count(DISTINCT cik || '|' || coalesce(member, typed_member_value)) AS company_members,
               count(*) AS dim_rows
        FROM dims GROUP BY 1,2,3 ORDER BY companies DESC LIMIT 80

    """,
    "axis_extension_share": """
        SELECT axis_ext, count(DISTINCT axis) AS axes, count(DISTINCT cik) AS companies, count(*) AS rows
        FROM dims GROUP BY 1

    """,
    "extension_axes_by_name": """
        SELECT regexp_extract(axis, '(Segment|Product|Geograph|Region|Customer|Acquisition|Litigation|Individual|Debt)', 1) AS kind,
               count(DISTINCT axis) AS axes, count(DISTINCT cik) AS companies
        FROM dims WHERE axis_ext GROUP BY 1 ORDER BY 3 DESC

    """,
    "dims_per_context": """
        SELECT n_dims, count(DISTINCT context_key) AS contexts FROM dims GROUP BY 1 ORDER BY 1

    """,
    "key_axis_member_ns": """
        SELECT axis,
               CASE WHEN member_ext THEN 'extension'
                    WHEN member_ns LIKE '%/country/%' THEN 'country'
                    WHEN member_ns LIKE '%fasb.org/srt%' THEN 'srt'
                    WHEN member_ns LIKE '%fasb.org/us-gaap%' THEN 'us-gaap'
                    WHEN member_ns IS NULL THEN 'typed'
                    ELSE 'other:' || member_ns END AS member_source,
               count(DISTINCT cik) AS companies,
               count(DISTINCT coalesce(member, typed_member_value)) AS distinct_members,
               count(DISTINCT cik || '|' || coalesce(member, typed_member_value)) AS company_members
        FROM dims
        WHERE axis IN ('StatementBusinessSegmentsAxis','ProductOrServiceAxis','StatementGeographicalAxis',
                       'MajorCustomersAxis','BusinessAcquisitionAxis','LitigationCaseAxis','IndividualAxis',
                       'ConsolidationItemsAxis','SegmentReportingInformationLineItems','DebtInstrumentAxis',
                       'SubsegmentsAxis','ConcentrationRiskByTypeAxis','ConcentrationRiskByBenchmarkAxis',
                       'RevenueFromContractWithCustomerAxis','LegalEntityAxis','ScheduleOfEquityMethodInvestmentEquityMethodInvesteeNameAxis',
                       'EquityMethodInvestmentNonconsolidatedInvesteeAxis','CounterpartyNameAxis','LineOfCreditFacilityAxis',
                       'AwardTypeAxis','TitleOfIndividualAxis','RelatedPartyTransactionsByRelatedPartyAxis')
        GROUP BY 1,2 ORDER BY 1, companies DESC

    """,
    "top_members_segment": """
        SELECT member, member_ext, count(DISTINCT cik) AS companies FROM dims
        WHERE axis='StatementBusinessSegmentsAxis' GROUP BY 1,2 ORDER BY 3 DESC LIMIT 40

    """,
    "top_members_product": """
        SELECT member, member_ext, count(DISTINCT cik) AS companies FROM dims
        WHERE axis='ProductOrServiceAxis' GROUP BY 1,2 ORDER BY 3 DESC LIMIT 60

    """,
    "top_members_geo": """
        SELECT member, member_ns, member_ext, count(DISTINCT cik) AS companies FROM dims
        WHERE axis='StatementGeographicalAxis' GROUP BY 1,2,3 ORDER BY 4 DESC LIMIT 80

    """,
    "geo_member_source": """
        SELECT CASE WHEN member_ext THEN 'extension'
                    WHEN member_ns LIKE '%/country/%' THEN 'country'
                    WHEN member_ns LIKE '%fasb.org/srt%' THEN 'srt'
                    WHEN member_ns LIKE '%fasb.org/us-gaap%' THEN 'us-gaap' ELSE 'other' END AS src,
               count(DISTINCT member) AS members, count(DISTINCT cik) AS companies,
               count(DISTINCT cik||'|'||member) AS company_members
        FROM dims WHERE axis='StatementGeographicalAxis' GROUP BY 1 ORDER BY 4 DESC

    """,
    "top_members_customer": """
        SELECT member, member_ext, count(DISTINCT cik) AS companies FROM dims
        WHERE axis='MajorCustomersAxis' GROUP BY 1,2 ORDER BY 3 DESC LIMIT 60

    """,
    "top_members_acquisition": """
        SELECT member, member_ext, count(DISTINCT cik) AS companies FROM dims
        WHERE axis='BusinessAcquisitionAxis' GROUP BY 1,2 ORDER BY 3 DESC LIMIT 40

    """,
    "member_years_span": """
        SELECT axis, n_years, count(*) AS company_members FROM (
          SELECT axis, cik, member, count(DISTINCT year(filing_date)) AS n_years
          FROM dims WHERE axis IN ('StatementBusinessSegmentsAxis','ProductOrServiceAxis','StatementGeographicalAxis','MajorCustomersAxis')
            AND member IS NOT NULL GROUP BY 1,2,3)
        GROUP BY 1,2 ORDER BY 1,2

    """,
    "segment_with_other_axis": """
        SELECT o.axis AS other_axis, count(DISTINCT s.context_key) AS contexts, count(DISTINCT s.cik) AS companies
        FROM dims s JOIN dims o ON o.context_key = s.context_key AND o.axis <> s.axis
        WHERE s.axis='StatementBusinessSegmentsAxis' GROUP BY 1 ORDER BY 2 DESC LIMIT 25

    """,
    "member_label_roles": """
        SELECT l.role_uri, count(DISTINCT l.concept_id) AS concepts
        FROM xbrl_labels l WHERE l.concept_id IN (SELECT DISTINCT member_concept_id FROM dims WHERE member_concept_id IS NOT NULL)
        GROUP BY 1 ORDER BY 2 DESC LIMIT 15

    """,
    "member_label_conflicts": """
        SELECT n_labels, count(*) AS members FROM (
          SELECT l.concept_id, count(DISTINCT l.label_text) AS n_labels
          FROM xbrl_labels l
          WHERE l.role_uri LIKE '%/role/label' AND l.concept_id IN (SELECT DISTINCT member_concept_id FROM dims WHERE member_ext)
          GROUP BY 1) GROUP BY 1 ORDER BY 1

    """,
    "concepts_on_segment_contexts": """
        SELECT co.local_name, count(DISTINCT inst.cik) AS companies, count(*) AS facts
        FROM xbrl_facts f
        JOIN (SELECT DISTINCT context_key FROM dims WHERE axis='StatementBusinessSegmentsAxis' AND n_dims=1) s USING (context_key)
        JOIN xbrl_concepts co USING (concept_id)
        JOIN inst ON inst.instance_id = f.instance_id
        WHERE f.numeric_value IS NOT NULL
        GROUP BY 1 ORDER BY 2 DESC LIMIT 40

    """,
    "nodim_fact_counts": """
        SELECT count(*) AS facts,
               count(*) FILTER (WHERE c.segment_xml IS NULL AND c.scenario_xml IS NULL) AS nodim_facts,
               count(*) FILTER (WHERE f.numeric_value IS NOT NULL) AS numeric_facts
        FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key)

    """,
    "top_nodim_concepts_10k": """
        SELECT co.local_name, count(DISTINCT inst.cik) AS companies
        FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key) JOIN xbrl_concepts co USING (concept_id) JOIN inst ON inst.instance_id = f.instance_id
        WHERE c.segment_xml IS NULL AND c.scenario_xml IS NULL AND f.numeric_value IS NOT NULL AND inst.form='10-K'
          AND NOT co.is_extension
        GROUP BY 1 ORDER BY 2 DESC LIMIT 120

    """,
    "duration_days_10k": """
        SELECT CASE WHEN d < 80 THEN '<80' WHEN d < 100 THEN 'Q(80-99)' WHEN d < 170 THEN '100-169'
                    WHEN d < 200 THEN 'H(170-199)' WHEN d < 260 THEN '200-259' WHEN d < 290 THEN '9M(260-289)'
                    WHEN d < 350 THEN '290-349' WHEN d <= 380 THEN 'FY(350-380)' ELSE '>380' END AS bucket,
               count(*) AS facts
        FROM (SELECT date_diff('day', c.start_date, c.end_date) AS d
              FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key)
              WHERE c.period_type='duration' AND c.segment_xml IS NULL AND c.scenario_xml IS NULL)
        GROUP BY 1 ORDER BY 1

    """,
    "nodim_duplicates": """
        WITH v AS (
          SELECT inst.cik, f.concept_id, c.period_type, c.start_date, c.end_date, c.instant_date,
                 f.unit_key IS NOT NULL AS has_unit, f.numeric_value, inst.filing_id
          FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key) JOIN inst ON inst.instance_id = f.instance_id
          WHERE c.segment_xml IS NULL AND c.scenario_xml IS NULL AND f.numeric_value IS NOT NULL)
        SELECT count(*) AS keys,
               count(*) FILTER (WHERE n_filings > 1) AS keys_in_many_filings,
               count(*) FILTER (WHERE n_values > 1) AS keys_with_conflicting_values
        FROM (SELECT cik, concept_id, start_date, end_date, instant_date,
                     count(DISTINCT filing_id) AS n_filings, count(DISTINCT numeric_value) AS n_values
              FROM v GROUP BY 1,2,3,4,5)

    """,
    "conflict_examples": """
        WITH v AS (
          SELECT inst.cik, co.local_name, c.start_date, c.end_date, c.instant_date, f.numeric_value, inst.filing_id, inst.form, inst.filing_date
          FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key) JOIN inst ON inst.instance_id = f.instance_id JOIN xbrl_concepts co USING (concept_id)
          WHERE c.segment_xml IS NULL AND c.scenario_xml IS NULL AND f.numeric_value IS NOT NULL
            AND co.local_name IN ('Revenues','RevenueFromContractWithCustomerExcludingAssessedTax','NetIncomeLoss','Assets'))
        SELECT cik, local_name, start_date, end_date, instant_date,
               count(DISTINCT numeric_value) AS n_values, count(DISTINCT filing_id) AS n_filings,
               list(DISTINCT numeric_value) AS vals
        FROM v GROUP BY 1,2,3,4,5 HAVING count(DISTINCT numeric_value) > 1
        ORDER BY n_values DESC LIMIT 30

    """,
    "conflicts_within_one_filing": """
        SELECT count(*) AS keys FROM (
          SELECT inst.filing_id, f.concept_id, c.start_date, c.end_date, c.instant_date
          FROM xbrl_facts f JOIN xbrl_contexts c USING (context_key) JOIN inst ON inst.instance_id = f.instance_id
          WHERE c.segment_xml IS NULL AND c.scenario_xml IS NULL AND f.numeric_value IS NOT NULL
          GROUP BY 1,2,3,4,5 HAVING count(DISTINCT f.numeric_value) > 1)

    """,
    "dei_fiscal_focus": """
        SELECT co.local_name, count(DISTINCT inst.cik) AS companies, count(*) AS facts
        FROM xbrl_facts f JOIN xbrl_concepts co USING (concept_id) JOIN inst USING (instance_id)
        WHERE co.local_name IN ('DocumentFiscalYearFocus','DocumentFiscalPeriodFocus','CurrentFiscalYearEndDate',
                                'DocumentPeriodEndDate','AmendmentFlag','EntityCentralIndexKey','TradingSymbol','DocumentType')
        GROUP BY 1 ORDER BY 1

    """,
    "event_codes": """
        SELECT s.section_code, count(*) AS items, count(DISTINCT f.cik) AS companies
        FROM sections s JOIN filings f USING (filing_id)
        WHERE f.form LIKE '8-K%' AND s.section_kind = 'item'
        GROUP BY 1 ORDER BY 2 DESC

    """,
    "8k_without_items": """
        SELECT count(*) AS eightk,
               count(*) FILTER (WHERE filing_id NOT IN (SELECT filing_id FROM sections WHERE section_kind='item')) AS no_item
        FROM filings WHERE form LIKE '8-K%'

    """,
    "exhibit_refs": """
        WITH e AS (
          SELECT e.filing_id, e.href, regexp_extract(e.href, '/Archives/edgar/data/[0-9]+/([0-9]{18})/', 1) AS acc18
          FROM exhibits e WHERE e.href IS NOT NULL AND e.resolved_document_id IS NULL)
        SELECT count(*) AS refs,
               count(*) FILTER (WHERE acc18 <> '') AS with_accession,
               count(*) FILTER (WHERE replace(f.accession_number,'-','') IS NOT NULL) AS target_in_corpus,
               count(DISTINCT (e.filing_id, f.filing_id)) FILTER (WHERE f.filing_id IS NOT NULL) AS filing_pairs
        FROM e LEFT JOIN filings f ON replace(f.accession_number,'-','') = e.acc18

    """,
    "exhibit_number_kinds": """
        SELECT split_part(exhibit_number, '.', 1) AS major, count(*) AS entries FROM exhibits GROUP BY 1 ORDER BY 2 DESC LIMIT 20

    """,
    "identity_by_key": """
        SELECT axis,
               count(DISTINCT cik||'|'||member) AS by_local_name,
               count(DISTINCT cik||'|'||norm_name) AS by_norm_name,
               count(DISTINCT cik||'|'||coalesce(label,member)) AS by_label,
               count(DISTINCT cik||'|'||norm_label) AS by_norm_label,
               count(DISTINCT cik||'|'||member_concept_id) AS by_concept_id,
               count(*) FILTER (WHERE label IS NULL) AS rows_without_label
        FROM kml GROUP BY 1 ORDER BY 2 DESC

    """,
    "rename_examples": """
        SELECT cik, axis, norm_label, list(DISTINCT member) AS members, list(DISTINCT yr ORDER BY yr) AS years
        FROM kml WHERE axis IN ('StatementBusinessSegmentsAxis','ProductOrServiceAxis')
        GROUP BY 1,2,3 HAVING count(DISTINCT member) > 1
        ORDER BY random() LIMIT 40

    """,
    "label_drift_examples": """
        SELECT cik, axis, member, list(DISTINCT label) AS labels
        FROM kml WHERE axis IN ('StatementBusinessSegmentsAxis','ProductOrServiceAxis','StatementGeographicalAxis')
        GROUP BY 1,2,3 HAVING count(DISTINCT norm_label) > 1 ORDER BY random() LIMIT 30

    """,
    "label_drift_counts": """
        SELECT axis, count(*) AS company_members,
               count(*) FILTER (WHERE n > 1) AS with_label_drift
        FROM (SELECT cik, axis, member, count(DISTINCT norm_label) AS n FROM kml GROUP BY 1,2,3)
        GROUP BY 1 ORDER BY 2 DESC

    """,
    "generic_members": """
        SELECT axis, member, count(DISTINCT cik) AS companies
        FROM kml
        WHERE regexp_matches(member, '^(AllOther|CorporateAndOther|Corporate|ReportableSegment|TotalSegments?|Other|Eliminat|Intersegment|SegmentReconciling|OperatingSegments|Consolidat|Total)')
           OR regexp_matches(member, '(Customer(One|Two|Three|Four|Five|[A-H])|(One|Two|Three|Largest|Other)Customers?|SeriesOfIndividuallyImmaterial|^A?20[0-9]{2}Acquisitions?|Acquisitions20[0-9]{2}|OtherAcquisitions?)Member$')
        GROUP BY 1,2 ORDER BY 3 DESC LIMIT 80

    """,
    "anonymous_share": """
        SELECT axis,
               count(DISTINCT cik||'|'||member) AS company_members,
               count(DISTINCT cik||'|'||member) FILTER (WHERE regexp_matches(member,
                 '(Customer(One|Two|Three|Four|Five|Six|[A-H])|(One|Two|Three|Four|Largest|Other|Significant|Major)Customers?|^Customer|SeriesOfIndividuallyImmaterial|A?20[0-9]{2}Acquisitions?|Acquisitions?20[0-9]{2}|OtherAcquisitions?|Individually|Various)')) AS anonymous_like
        FROM kml WHERE axis IN ('MajorCustomersAxis','BusinessAcquisitionAxis','CounterpartyNameAxis','LitigationCaseAxis')
        GROUP BY 1

    """,
    "customer_named_examples": """
        SELECT member, label, count(DISTINCT cik) AS companies FROM kml
        WHERE axis='MajorCustomersAxis' AND NOT regexp_matches(member,
          '(Customer|Customers|Commercial|Industrial|Residential|Wholesale|Retail|Government|Other|Segment|Channel)')
        GROUP BY 1,2 ORDER BY 3 DESC LIMIT 50

    """,
    "acquisition_named_examples": """
        SELECT member, label, cik FROM kml
        WHERE axis='BusinessAcquisitionAxis' AND NOT regexp_matches(member, '(Acquisition|Immaterial|Other|Various)')
        ORDER BY random() LIMIT 40

    """,
    "geo_standard_members": """
        SELECT CASE WHEN member_ns LIKE '%/country/%' THEN 'country' WHEN member_ns LIKE '%/stpr/%' THEN 'us_state'
                    WHEN member_ns LIKE '%fasb.org/srt%' THEN 'srt' WHEN member_ns LIKE '%fasb.org/us-gaap%' THEN 'us-gaap'
                    WHEN member_ext THEN 'extension' ELSE 'other' END AS src,
               member, any_value(label) AS label, count(DISTINCT cik) AS companies
        FROM kml WHERE axis='StatementGeographicalAxis' AND NOT member_ext
        GROUP BY 1,2 ORDER BY 4 DESC LIMIT 80

    """,
    "geo_extension_examples": """
        SELECT member, any_value(label) AS label, count(DISTINCT cik) AS companies FROM kml
        WHERE axis='StatementGeographicalAxis' AND member_ext GROUP BY 1 ORDER BY 3 DESC LIMIT 80

    """,
    "segment_consolidation_members": """
        SELECT o.member, count(DISTINCT s.context_key) AS contexts, count(DISTINCT s.cik) AS companies
        FROM dims s JOIN dims o ON o.context_key = s.context_key AND o.axis = 'ConsolidationItemsAxis'
        WHERE s.axis='StatementBusinessSegmentsAxis' AND s.n_dims = 2
        GROUP BY 1 ORDER BY 2 DESC LIMIT 20

    """,
    "segment_revenue_coverage": """
        WITH seg_ctx AS (
          SELECT s.context_key, s.cik, s.member,
                 CASE WHEN s.n_dims = 1 THEN 'pure'
                      WHEN s.n_dims = 2 AND EXISTS (SELECT 1 FROM dims o WHERE o.context_key = s.context_key
                           AND o.axis='ConsolidationItemsAxis' AND o.member='OperatingSegmentsMember') THEN 'operating'
                      ELSE 'other' END AS kind
          FROM dims s WHERE s.axis='StatementBusinessSegmentsAxis'),
        rev AS (
          SELECT DISTINCT f.context_key FROM xbrl_facts f JOIN xbrl_concepts co USING (concept_id)
          WHERE co.local_name IN ('Revenues','RevenueFromContractWithCustomerExcludingAssessedTax',
                                  'RevenueFromContractWithCustomerIncludingAssessedTax','SalesRevenueNet')
            AND f.numeric_value IS NOT NULL)
        SELECT kind, count(DISTINCT cik||'|'||member) AS company_segments,
               count(DISTINCT cik||'|'||member) FILTER (WHERE context_key IN (SELECT context_key FROM rev)) AS with_revenue
        FROM seg_ctx GROUP BY 1

    """,
    "cofiler_examples": """
        SELECT e.cik, any_value(e.company_name) AS name, count(DISTINCT e.filing_id) AS filings,
               any_value(f.cik) AS with_filer
        FROM filing_entities e JOIN filings f USING (filing_id)
        WHERE e.cik NOT IN (SELECT cik FROM filings)
        GROUP BY 1 ORDER BY 3 DESC LIMIT 30

    """,
    "fye_multi_examples": """
        SELECT cik, any_value(company_name) AS name, list(DISTINCT fiscal_year_end ORDER BY fiscal_year_end) AS fyes
        FROM filing_entities WHERE cik IN (SELECT cik FROM filings)
        GROUP BY 1 HAVING count(DISTINCT fiscal_year_end) > 1 ORDER BY random() LIMIT 20

    """,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Silver for GraphRAG layer 1")
    parser.add_argument("--data-dir", type=Path, required=True, help="Silver root")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--memory", default="4GB", help="DuckDB memory limit")
    parser.add_argument("--only", nargs="*", help="Run only these queries")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        con = connect(args.memory, Path(tmp))
        with open_silver_catalog_read_only(args.data_dir) as catalog:
            register_tables(con, catalog, "sec_filings", SILVER_TABLES)
        con.execute(VIEWS)
        summary = [f"# Layer-1 profile of {args.data_dir}", ""]
        for name, sql in QUERIES.items():
            if args.only and name not in args.only:
                continue
            started = perf_counter()
            frame = con.execute(sql).df()
            frame.to_csv(args.out / f"{name}.csv", index=False)
            seconds = perf_counter() - started
            summary += [
                f"## {name} ({seconds:.0f}s)",
                "",
                frame.to_markdown(index=False),
                "",
            ]
            (args.out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
            print(name, f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
