from __future__ import annotations

from typing import Any

import pytest

from src.evals.graph_data import Directory, GraphTables, graph_tables
from src.evals.graph_templates import (
    COHORT_MAX,
    COHORT_MIN,
    SET_MAX,
    SET_MAX_SHARE,
    SET_MIN,
    TEMPLATES,
    _inside,
    _revenue_of,
    answer_for,
    cohort_of,
    cohorts,
    country_states,
    quarter_span,
    same_meaning,
)
from src.evals.sampling import GRAPH_TYPE_QUOTAS
from src.evals.testset import GraphAnswer
from tests.unit.evals.graph_world import (
    BZX,
    EY,
    GT,
    NYSE,
    S1,
    S2,
    S3,
    S4,
    S5,
    U1,
    U2,
    U3,
    U4,
    U5,
    U6,
    W1,
    W2,
    W3,
    world_directory,
    world_rows,
    world_tables,
)

pytestmark = pytest.mark.unit

TABLES = world_tables()
DIRECTORY = world_directory(TABLES)
IT, UTILITIES = "sector:Information Technology", "sector:Utilities"


def answer(template: str, **params: str) -> GraphAnswer | None:
    return answer_for(TABLES, DIRECTORY, template, params)


def found(template: str, **params: str) -> GraphAnswer:
    result = answer(template, **params)
    assert result is not None
    return result


def labels(result: GraphAnswer) -> list[str]:
    return [item.label for item in result.answers]


def ciks(result: GraphAnswer) -> list[str]:
    return [item.company.cik for item in result.answers if item.company]


def test_quotas_match_r5() -> None:
    assert sum(t.quota for t in TEMPLATES.values()) == 120
    for qtype, quota in GRAPH_TYPE_QUOTAS.items():
        assert sum(t.quota for t in TEMPLATES.values() if t.qtype == qtype) == quota


def test_cohorts_universe_only_and_deduped() -> None:
    keys = [c.key for c in cohorts(TABLES, DIRECTORY)]
    assert keys == [IT, UTILITIES, "sic:3674", "sic:4911"]  # sic2 equal to sic
    utilities = cohort_of(TABLES, DIRECTORY, UTILITIES)
    assert utilities is not None
    assert "0000000107" not in utilities.ciks
    assert cohort_of(TABLES, DIRECTORY, "sic:7372") is None  # 3 < COHORT_MIN


def test_auditor_of() -> None:
    result = found("auditor_of", cik=W1, fiscal_year="2024")
    assert labels(result) == ["Deloitte & Touche LLP"]
    assert result.items[0].names == ("Deloitte",)  # spellings deduped by key
    assert result.items[0].period == "FY2024"
    assert [r.table for r in result.rows] == ["members", "company_members"]
    changed = found("auditor_of", cik=U5, fiscal_year="2024")
    assert [d.label for d in changed.distractors] == ["PricewaterhouseCoopers LLP"]


def test_auditor_overlap_is_ambiguous() -> None:
    assert answer("auditor_of", cik=U6, fiscal_year="2025") is None
    assert (
        found("auditor_of", cik=U6, fiscal_year="2022")
        .items[0]
        .label.startswith("Deloitte")
    )
    result = found(
        "companies_by_auditor", cohort=UTILITIES, fiscal_year="2025", auditor=EY
    )
    assert U6 in result.excluded
    assert ciks(result) == [U1, U2, U4]


def test_exchanges_of() -> None:
    result = found("exchanges_of", cik=U1)
    assert result.shape == "set"
    assert {i.label for i in result.items} == {
        "New York Stock Exchange",
        "NYSE Chicago (Chicago Stock Exchange)",
    }
    assert "NYSE" in next(i for i in result.items if i.label.startswith("New")).names
    assert answer("exchanges_of", cik=U2) is None  # NYSE only now; CHX ended 2022
    s3 = found("exchanges_of", cik=S3)
    assert BZX.removeprefix("exchange:") in s3.items[0].names


def test_segments_scoped_to_fy_filing_and_sum_checked() -> None:
    result = found("segments_of", cik=W1, fiscal_year="2025")
    assert labels(result) == ["Cloud", "Personal Computing", "Productivity"]
    assert result.excluded == (f"{W1}:Segment:corporateandother",)
    assert answer("segments_of", cik=S3, fiscal_year="2024") is None  # 70% of total


def _add_member(
    rows: dict[str, list[dict[str, Any]]],
    like: str,
    member_id: str,
    name: str,
    values: list[tuple[str, int, float]],
) -> None:
    """A copy of member `like` with (metric, FY, value) rows copied from its
    revenue row of that FY."""

    template = next(m for m in rows["members"] if m["member_id"] == like)
    rows["members"].append(
        template | {"member_id": member_id, "display_name": name, "local_names": []}
    )
    for metric, year, amount in values:
        other = next(
            r
            for r in rows["metric_values"]
            if r["member_id"] == like and r["fiscal_year"] == year
        )
        rows["metric_values"].append(
            other
            | {
                "member_id": member_id,
                "metric": metric,
                "value": amount,
                "value_first_reported": amount,
                "source_fact_id": f"fact:{member_id}:{metric}:{year}",
            }
        )


def test_member_set_membership_by_any_metric_r2() -> None:
    # As retrieval's `_qualifies`: an FY t row of any metric qualifies (shown
    # by that row without revenue); a distractor has no FY t row of any metric.
    rows = world_rows()
    cloud = f"{W1}:Segment:cloud"
    _add_member(
        rows,
        cloud,
        f"{W1}:Segment:devices",
        "Devices",
        [("operating_income", 2025, 5.0), ("revenue", 2023, 9.0)],
    )
    _add_member(
        rows, cloud, f"{W1}:Segment:legacy", "Legacy", [("operating_income", 2023, 1.0)]
    )
    tables = graph_tables(**rows)
    result = answer_for(
        tables,
        world_directory(tables),
        "segments_of",
        {"cik": W1, "fiscal_year": "2025"},
    )
    assert result is not None
    assert labels(result) == ["Cloud", "Devices", "Personal Computing", "Productivity"]
    devices = result.items[1]
    assert [result.rows[i].key.get("metric") for i in devices.rows][1:] == [
        "operating_income"
    ]
    assert [d.label for d in result.distractors] == ["Legacy"]


def test_filter_then_rank_value_prefers_shared_geo_member() -> None:
    # Two exact "Japan" members: geo:country:JP wins over a larger company-
    # scoped one, as retrieval's `_best_value` (member_preference).
    rows = world_rows()
    jp = "geo:country:JP"
    own = f"{W2}:Geography:japan"
    template = next(m for m in rows["members"] if m["member_id"] == jp)
    rows["members"].append(
        template | {"member_id": own, "cik": W2, "vocabulary": "extension"}
    )
    for row in [r for r in rows["metric_values"] if r["member_id"] == jp]:
        if row["cik"] == W2:
            rows["metric_values"].append(
                row | {"member_id": own, "value": row["value"] * 3}
            )
    tables = graph_tables(**rows)
    judged = country_states(tables, W2, 2024)["JP"]
    assert judged[0] == "yes" and len(judged[1]) == 2
    chosen = _revenue_of(tables, judged, 2024)
    assert chosen is not None and chosen.member_id == jp


def test_distractor_inside_an_item_label() -> None:  # v2graph g0061 Carnival
    assert _inside("Australia", ["Australia And Asia", "Europe"])
    assert not _inside("Austria", ["Australia And Asia"])


def test_geographies_of() -> None:
    assert answer("geographies_of", cik=U4, fiscal_year="2024") is None  # US only
    result = found("geographies_of", cik=S1, fiscal_year="2025")
    assert labels(result) == ["China", "Taiwan", "United States"]


def test_products_never_summed_vintages_not_mixed() -> None:
    assert answer("products_of", cik=W1, fiscal_year="2023") is None  # R25
    result = found("products_of", cik=W1, fiscal_year="2025")
    assert labels(result) == [
        "Linked In",
        "Vector 365 Commercial Cloud",
        "Xbox Content",
    ]
    # The old vintage "Vector 365 Commercial" is inside an item label: naming
    # the item would name it, so it is no distractor.
    assert result.distractors == ()
    assert "LinkedIn" not in result.items[0].names  # same key as the label
    s1 = found("products_of", cik=S1, fiscal_year="2025")
    assert labels(s1) == ["Automotive", "Data Center", "Gaming"]
    assert s1.excluded == (f"{S1}:Product:products",)
    assert [d.label for d in s1.distractors] == ["Crypto Mining"]


def test_member_value_and_restated_rejected() -> None:
    result = found(
        "member_value",
        cik=S1,
        member_id=f"{S1}:Product:datacenter",
        fiscal_year="2026",
        fiscal_period="Q2",
    )
    item = result.items[0]
    assert (item.kind, item.value, item.unit, item.period) == (
        "amount",
        "33000000000",
        "USD",
        "FY2026 Q2",
    )
    assert (
        answer("member_value", cik=W2, member_id=f"{W2}:Product:matrixcloud",
               fiscal_year="2024", fiscal_period="FY")
        is None
    )  # fmt: skip


def test_filed_items_calendar_quarter_without_9_01() -> None:
    result = found("filed_items", cik=S1, quarter="2024-Q1")
    assert [i.value for i in result.items] == ["2.02", "5.02", "8.01"]
    assert result.items[1].names == ("director or officer change",)
    assert result.items[0].period == "2024-Q1"
    assert answer("filed_items", cik=S2, quarter="2024-Q1") is None  # common only
    assert answer("filed_items", cik=S1, quarter="2026-Q4") is None  # not covered
    assert quarter_span("2024-Q4") == (
        quarter_span("2024-Q4")[0].replace(month=10),
        quarter_span("2024-Q4")[1].replace(month=12, day=31),
    )


def test_country_membership_four_states() -> None:
    def state(cik: str) -> str:
        return country_states(TABLES, cik, 2024)["CN"][0]

    assert state(S1) == "yes"
    assert state(S2) == "ambiguous"  # China Including Hong Kong
    assert state(S3) == "ambiguous"  # Greater China segment
    assert state(S5) == "unknown"  # no breakdown
    assert state(W1) == "no"
    assert country_states(TABLES, S3, 2024)["JP"][0] == "yes"  # Japan Segment
    assert country_states(TABLES, U6, 2024)["CA"][0] == "yes"  # Canada Segment


def test_companies_in_country() -> None:
    result = found(
        "companies_in_country", cohort=UTILITIES, fiscal_year="2024", country="CA"
    )
    assert ciks(result) == [U1, U2, U6]
    assert result.excluded == (U5,)
    assert {c.cik for c in result.cohort} == {U1, U2, U3, U4, U6}
    assert result.params["predicate"] == "country:CA"
    assert all(i.period == "FY2024" and i.rows for i in result.items)


def test_excluded_share_rejects() -> None:
    # CN in IT: S2, S3 ambiguous and S5 unknown = 3 of 8 > 30%
    assert (
        answer("companies_in_country", cohort=IT, fiscal_year="2024", country="CN")
        is None
    )


def test_companies_by_auditor() -> None:
    result = found(
        "companies_by_auditor", cohort=UTILITIES, fiscal_year="2023", auditor=EY
    )
    assert ciks(result) == [U1, U2, U4]
    assert result.params["predicate"] == EY
    assert (
        answer("companies_by_auditor", cohort=UTILITIES, fiscal_year="2023", auditor=GT)
        is None
    )


def test_companies_filed_item() -> None:
    result = found(
        "companies_filed_item", cohort=UTILITIES, quarter="2024-Q2", item="5.02"
    )
    assert ciks(result) == [U1, U3]
    assert result.params["predicate"] == "item:5.02"
    assert (
        answer("companies_filed_item", cohort=UTILITIES, quarter="2024-Q2", item="2.02")
        is None
    )


def test_companies_on_exchange() -> None:
    result = found(
        "companies_on_exchange", cohort=IT, fiscal_year="2025", exchange=NYSE
    )
    assert ciks(result) == [S4, W3]
    assert (
        answer(
            "companies_on_exchange", cohort=UTILITIES, fiscal_year="2025", exchange=NYSE
        )
        is None
    )


def test_cohort_top_needs_full_coverage_gap_same_meaning() -> None:
    result = found(
        "cohort_top",
        cohort=UTILITIES,
        fiscal_year="2024",
        metric="revenue",
        k="3",
        order="desc",
    )
    assert ciks(result) == [U6, U5, U4]
    assert result.order == "desc"
    assert len(result.rows) == 4  # k + 1 values
    low = found(
        "cohort_top",
        cohort=UTILITIES,
        fiscal_year="2024",
        metric="capex",
        k="3",
        order="asc",
    )
    assert ciks(low) == [U1, U2, U3]
    assert (
        answer(
            "cohort_top",
            cohort=UTILITIES,
            fiscal_year="2024",
            metric="revenue",
            k="3",
            order="asc",
        )
        is None
    )
    # S1 has no FY2021: a missing company could be the top
    assert (
        answer(
            "cohort_top",
            cohort=IT,
            fiscal_year="2021",
            metric="revenue",
            k="3",
            order="desc",
        )
        is None
    )
    # U2 and U3 net income FY2022 0.4% apart
    assert (
        answer(
            "cohort_top",
            cohort=UTILITIES,
            fiscal_year="2022",
            metric="net_income",
            k="5",
            order="desc",
        )
        is None
    )
    row = TABLES.metrics[(U1, None, "revenue", 2024, "FY")]
    assert same_meaning("revenue", [row])
    cash = row._replace(metric="cash", concept="CashAndCashEquivalentsAtCarryingValue")
    assert same_meaning("cash", [cash])
    assert not same_meaning(
        "cash",
        [
            cash._replace(
                concept="CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
            )
        ],
    )


def test_restated_usd_rejected_split_eps_allowed() -> None:
    # U3 revenue FY2023 restated by 2%
    assert (
        answer(
            "cohort_top",
            cohort=UTILITIES,
            fiscal_year="2023",
            metric="revenue",
            k="3",
            order="desc",
        )
        is None
    )
    assert answer("metric_trend", cik=U3, metric="revenue", fiscal_year="2024") is None
    # S2 EPS FY2022 is split-adjusted, not restated
    result = found("metric_trend", cik=S2, metric="eps_diluted", fiscal_year="2024")
    assert result.params["split_adjusted"] == "1"


def test_named_ranking() -> None:
    result = found(
        "named_ranking", ciks=f"{S1}|{S4}|{W2}", metric="revenue", fiscal_year="2024"
    )
    assert ciks(result) == [W2, S4, S1]
    assert result.cohort == ()  # anchors left out
    hint = TEMPLATES["named_ranking"].hint(result, DIRECTORY)
    names = [DIRECTORY.refs[c].name for c in (S1, S4, W2)]  # params order, not ranked
    assert [hint.index(n) for n in names] == sorted(hint.index(n) for n in names)
    assert (
        answer(
            "named_ranking",
            ciks=f"{S1}|{U1}|{W2}",
            metric="revenue",
            fiscal_year="2024",
        )
        is None
    )


def test_shared_auditor_peers() -> None:
    result = found("shared_auditor_peers", cohort=UTILITIES, cik=U1, fiscal_year="2023")
    hop = result.items[0]
    assert hop.hop and hop.label == "Ernst & Young LLP"
    assert ciks(result) == [U2, U4]
    assert U1 not in {c.cik for c in result.cohort}
    assert result.params["predicate"] == EY


def test_auditor_and_country() -> None:
    result = found(
        "auditor_and_country", cohort=IT, fiscal_year="2024", auditor=EY, country="JP"
    )
    assert ciks(result) == [S3, W2]
    assert result.excluded == (S5,)
    assert result.params["predicate"] == f"{EY}|country:JP"


def test_filter_then_rank() -> None:
    result = found("filter_then_rank", cohort=IT, fiscal_year="2024", country="JP")
    assert len(result.items) == 1
    item = result.items[0]
    assert item.kind == "company" and item.value is not None and item.period == "FY2024"
    assert item.company is not None and item.company.cik in {S3, S4, W2}
    assert len(result.rows) == 2


def test_metric_trend() -> None:
    result = found("metric_trend", cik=U1, metric="revenue", fiscal_year="2025")
    assert [i.period for i in result.items] == ["FY2023", "FY2024", "FY2025"]
    assert result.change == "21"
    assert (
        answer("metric_trend", cik=U2, metric="total_assets", fiscal_year="2025")
        is None
    )


def test_first_seen_margin_and_last_seen_later_breakdown() -> None:
    first = found("member_first_seen", cik=S1, member_id=f"{S1}:Product:automotive")
    assert first.items[0].value == "FY2024"
    assert first.rows[first.items[0].rows[0]].table == "members"
    assert answer("member_first_seen", cik=S1, member_id=f"{S1}:Product:gaming") is None
    last = found("member_last_seen", cik=S1, member_id=f"{S1}:Product:cryptomining")
    assert last.items[0].value == "FY2023"
    assert answer("member_last_seen", cik=S1, member_id=f"{S1}:Product:gaming") is None


def test_auditor_change_non_overlapping() -> None:
    result = found("auditor_change", cik=U5)
    old, new, period = result.items
    assert (old.hop, old.label, old.period) == (
        True,
        "PricewaterhouseCoopers LLP",
        "FY2022",
    )
    assert (new.hop, new.label, new.period) == (True, "Grant Thornton LLP", "FY2023")
    assert period.kind == "period" and period.value == "FY2023" and not period.hop
    assert answer("auditor_change", cik=U6) is None  # overlapping


def test_bounds() -> None:
    for name, template in TEMPLATES.items():
        for params in template.candidates(TABLES, DIRECTORY):
            result = answer_for(TABLES, DIRECTORY, name, params)
            if result is None or "cohort" not in params or result.shape != "set":
                continue
            assert COHORT_MIN <= len(result.cohort) <= COHORT_MAX
            assert SET_MIN <= len(result.answers) <= SET_MAX
            assert len(result.answers) <= SET_MAX_SHARE * len(result.cohort)


def test_answer_for_recomputes_the_sampled_answer() -> None:
    result = found(
        "companies_in_country", cohort=UTILITIES, fiscal_year="2024", country="CA"
    )
    assert answer_for(TABLES, DIRECTORY, result.template, result.params) == result
    assert answer_for(TABLES, DIRECTORY, "nope", {}) is None
    assert answer_for(TABLES, DIRECTORY, "auditor_of", {"cik": U1}) is None
    smaller = Directory(
        refs={c: r for c, r in DIRECTORY.refs.items() if c != U6},
        deciles=DIRECTORY.deciles,
        display=DIRECTORY.display,
    )
    drifted = answer_for(TABLES, smaller, result.template, result.params)
    assert drifted != result


def test_drop_of_a_row_changes_the_answer() -> None:
    metrics = {
        k: v for k, v in TABLES.metrics.items() if k[:2] != (U2, "geo:country:CA")
    }
    tables = GraphTables(
        TABLES.companies, TABLES.members, TABLES.edges, metrics, TABLES.events
    )
    result = answer_for(tables, DIRECTORY, "companies_in_country",
                        {"cohort": UTILITIES, "fiscal_year": "2024", "country": "CA"})  # fmt: skip
    assert result is None or U2 not in ciks(result)
