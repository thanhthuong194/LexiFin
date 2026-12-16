from __future__ import annotations

from typing import Any

import pytest

from src.evals.graph_match import (
    STRUCTURED_CORPORA,
    answer_exact,
    coverage,
    covered_items,
    item_covered,
    item_named,
    predicate_named,
    ranking_holds_graph,
    series_holds,
    set_scores,
    wrong_named,
)
from src.evals.graph_templates import answer_for
from src.evals.testset import AnswerItem, CompanyRef, GraphAnswer, GraphRow
from src.rag_engine.layer1_terms import load_aliases
from src.rag_engine.retrieval.graph_facts import (
    COHORT_HEAD,
    COHORT_TAIL,
    EVENTS_HEADER,
    LAYER1_CORPUS,
    MEMBER_HEADER,
    RANK_HEAD,
    RANK_TAIL,
    CohortFilter,
    FactAsk,
    Layer1Graph,
    Layer1Request,
)
from src.rag_engine.retrieval.metrics import METRICS_CORPUS
from src.rag_engine.retrieval.relations import GRAPH_CORPUS
from tests.unit.evals.graph_world import (
    S1,
    U1,
    U5,
    W1,
    profiles,
    world_directory,
    world_rows,
    world_tables,
)

pytestmark = pytest.mark.unit

TABLES = world_tables()
DIRECTORY = world_directory(TABLES)
UTILITIES, IT = "sector:Utilities", "sector:Information Technology"
DEERE = CompanyRef(cik="0000315189", name="DEERE & CO", tickers=("DE",))
OTHER = CompanyRef(cik="0000000999", name="OTHER WIDGETS INC", tickers=("OTH",))
ROW = GraphRow(table="members", key={"member_id": "m"})


def found(template: str, **params: str) -> GraphAnswer:
    result = answer_for(TABLES, DIRECTORY, template, params)
    assert result is not None
    return result


def item(kind: str, label: str, **fields: Any) -> AnswerItem:
    return AnswerItem.model_validate(
        {"kind": kind, "label": label, "rows": (0,)} | fields
    )


def answer(*items: AnswerItem, **fields: Any) -> GraphAnswer:
    values = {"template": "t", "params": {}, "shape": "set", "items": items}
    return GraphAnswer.model_validate(values | {"rows": (ROW,)} | fields)


def passage(text: str, *, cik: str = "", corpus: str = LAYER1_CORPUS) -> dict[str, str]:
    return {"text": text, "cik": cik, "corpus": corpus}


def cohort_text(condition: str, *lines: str) -> str:
    header = " | ".join([*COHORT_HEAD, condition, *COHORT_TAIL])
    return "\n".join(
        ["conditions: ...; period FY2024 (fiscal)", "3 match", header, *lines]
    )


def test_structured_corpora_are_the_three_constants() -> None:
    assert {METRICS_CORPUS, LAYER1_CORPUS, GRAPH_CORPUS} == STRUCTURED_CORPORA


def test_item_named_per_kind() -> None:
    alpha = DIRECTORY.refs[U1]
    company = item("company", "Alpha Power", company=alpha)
    assert item_named("APW grew", company)
    assert item_named("Alpha Power Co. reported", company)
    assert not item_named("apw grew", company)  # tickers are case-sensitive
    ey = item("auditor", "Ernst & Young LLP", names=("EY", "Ernst & Young"))
    assert item_named("audited by EY.", ey)
    assert item_named("Kiểm toán: Ernst & Young", ey)
    assert not item_named("the key metric", ey)
    cloud = item("member", "Google Cloud", names=("Cloud",))
    assert item_named("the Google Cloud Segment grew", cloud)
    linked = item("member", "Linked In")
    assert item_named("LinkedIn revenue", linked)
    mac = item("member", "Mac")
    assert not item_named("macroeconomic conditions", mac)
    assert item_named("Mac revenue fell", mac)
    nasdaq = item("exchange", "The Nasdaq Stock Market LLC", names=("NASDAQ",))
    assert item_named("listed on NASDAQ", nasdaq)
    code = item(
        "item_code", "Item 5.02", names=("director or officer change",), value="5.02"
    )
    assert item_named("Item 5.02 (officers)", code)
    assert item_named("a director or officer change", code)
    assert not item_named("Item 15.02 and 5.021", code)
    amount = item("amount", "130,497,000,000 USD", value="130497000000")
    assert item_named("revenue of $130.5 billion", amount)
    assert item_named("$130 billion", amount)
    assert item_named("doanh thu 130,5 tỷ USD", amount)
    assert not item_named("$131 billion", amount)
    year = item("period", "FY2023", value="FY2023")
    assert item_named("since fiscal 2023", year)
    assert item_named("từ năm tài chính 2023", year)
    assert item_named("FY2023", year)
    assert not item_named("FY2022", year)
    quarter = item("period", "FY2025 Q2", value="FY2025 Q2")
    assert item_named("in the second quarter of fiscal 2025", quarter)
    assert item_named("quý 2 năm 2025", quarter)
    assert not item_named("in fiscal 2025", quarter)


def test_predicate_geo_vi_whole_words() -> None:
    gb = answer(
        item("company", "Other", company=OTHER), params={"predicate": "country:GB"}
    )
    assert predicate_named("revenue from the UK", gb)
    assert predicate_named("doanh thu từ Vương quốc Anh", gb)
    assert not predicate_named("doanh thu bị ảnh hưởng", gb)
    assert not predicate_named("revenue from Ukraine", gb)
    fr = answer(
        item("company", "Other", company=OTHER), params={"predicate": "country:FR"}
    )
    assert not predicate_named("rủi ro pháp lý", fr)
    assert predicate_named("doanh thu ở nước Pháp", fr)
    assert not predicate_named("doanh thu ở nước Pháp", fr, answer=False)
    assert predicate_named("revenue in France", fr, answer=False)


def test_set_scores() -> None:
    graph = found(
        "companies_in_country", cohort=UTILITIES, fiscal_year="2024", country="CA"
    )
    assert set_scores("No company.", graph) == (0.0, None, 0.0)
    recall, precision, f1 = set_scores("Alpha Power and Gamma Energy", graph)
    assert recall == pytest.approx(1 / 3)
    assert precision == 0.5
    assert f1 == pytest.approx(2 * 0.5 / 3 / (0.5 + 1 / 3))
    assert set_scores("Gamma Energy", graph) == (0.0, 0.0, 0.0)
    exact = "Alpha Power, Beta Electric and Zeta Light"
    assert set_scores(exact, graph) == (1.0, 1.0, 1.0)
    assert answer_exact(exact, graph)
    assert not answer_exact(exact + " and Gamma Energy", graph)


def test_wrong_named_ignores_excluded_and_anchors() -> None:
    graph = found(
        "companies_in_country", cohort=UTILITIES, fiscal_year="2024", country="CA"
    )
    assert graph.excluded == (U5,)
    assert wrong_named("Epsilon Grid too", graph) == []
    assert wrong_named("Gamma Energy too", graph) == ["GAMMA ENERGY CORP"]
    assert wrong_named("Gamma Energy too", graph, anchors={"0000000103"}) == []
    audit = found("auditor_of", cik=U5, fiscal_year="2024")
    assert audit.distractors
    assert wrong_named(audit.distractors[0].label, audit) == [
        audit.distractors[0].label
    ]


def test_ranking_holds_graph_lowest_and_cohort_intruder() -> None:
    graph = found(
        "cohort_top",
        cohort=UTILITIES,
        fiscal_year="2024",
        metric="revenue",
        k="3",
        order="desc",
    )
    text = "Zeta Light ($286.2B), Epsilon Grid ($255.6B), Delta Utilities ($224.9B)."
    assert ranking_holds_graph(text, graph)
    assert answer_exact(text, graph)
    backwards = "Delta Utilities, Epsilon Grid, Zeta Light"
    assert not ranking_holds_graph(backwards, graph)
    assert ranking_holds_graph(backwards, graph, "Which have the lowest revenue?")
    intruder = "Zeta Light, Gamma Energy, Epsilon Grid, Delta Utilities"
    assert not ranking_holds_graph(intruder, graph)
    assert ranking_holds_graph(text + " Gamma Energy came fourth.", graph)
    assert not ranking_holds_graph("Zeta Light, Epsilon Grid", graph)


def test_series_holds_direction() -> None:
    graph = found("metric_trend", cik=U1, metric="revenue", fiscal_year="2025")
    text = (
        "Revenue rose from $121.0B (FY2023) to $133.1B (FY2024) and $146.4B (FY2025)."
    )
    assert series_holds(text, graph)
    assert answer_exact(text, graph)
    assert not series_holds(text.replace("rose", "went"), graph)
    assert not series_holds(text.replace("$133.1B", "$140B"), graph)


def test_answer_exact_per_shape_and_hops() -> None:
    value = found("auditor_of", cik=W1, fiscal_year="2024")
    assert answer_exact("Deloitte audits it.", value)
    assert not answer_exact("KPMG audits it.", value)
    top = found("filter_then_rank", cohort=IT, fiscal_year="2024", country="JP")
    assert not answer_exact("Matrix Cloud leads.", top)  # needs the amount too
    assert answer_exact("Matrix Cloud, with $125.1 billion.", top)
    peers = found("shared_auditor_peers", cohort=UTILITIES, cik=U1, fiscal_year="2023")
    named = peers.items[0]
    assert named.hop
    assert answer_exact("Beta Electric and Delta Utilities.", peers)  # hops not needed
    assert set_scores("EY: Beta Electric and Delta Utilities.", peers)[0] == 1.0


def test_item_covered_structured_line_level() -> None:
    graph = found(
        "companies_in_country", cohort=UTILITIES, fiscal_year="2024", country="CA"
    )
    alpha = graph.items[0]
    same_line = cohort_text(
        "geographies: Canada",
        "Alpha Power (APW) | 4911 | Utilities | Canada [Geography] 2021-12-31..2025-12-31 | FY2024 | –",
    )
    assert item_covered([passage(same_line)], alpha, graph)
    split = cohort_text(
        "geographies: Canada",
        "Alpha Power (APW) | 4911 | Utilities | Mexico [Geography] | FY2024 | –",
        "Other Widgets (OTH) | 4911 | Utilities | Canada [Geography] | FY2024 | –",
    )
    assert not item_covered([passage(split)], alpha, graph)
    wrong_year = same_line.replace("| FY2024 |", "| FY2023 |")
    assert not item_covered([passage(wrong_year)], alpha, graph)
    in_metrics = passage(same_line, corpus=METRICS_CORPUS)
    assert item_covered([in_metrics], alpha, graph)


def test_ticker_does_not_match_a_member_id_on_a_cohort_line() -> None:
    deere = AnswerItem(kind="company", label="Deere", company=DEERE, rows=(0,))
    graph = answer(deere, params={"predicate": "country:DE"})
    text = cohort_text(
        "geographies: Germany",
        "Other Widgets (OTH) | 3523 | Industrials | Germany geo:country:DE | – | –",
    )
    assert not item_covered([passage(text)], deere, graph)
    own = text.replace("Other Widgets (OTH)", "Deere (DE)")
    assert item_covered([passage(own)], deere, graph)


def test_item_covered_ranking_line_by_amount() -> None:
    graph = found(
        "cohort_top",
        cohort=UTILITIES,
        fiscal_year="2024",
        metric="revenue",
        k="3",
        order="desc",
    )
    header = " | ".join([*RANK_HEAD, *RANK_TAIL])
    line = (
        "1 | Zeta Light | 4911 | revenue | FY2024 | 2024-01-01 to 2024-12-31"
        " | 286,165,000,000 | USD | Revenues"
    )
    text = f"conditions: sector = Utilities\n6 match\n{header}\n{line}"
    assert coverage([passage(text)], graph) == [True, False, False]


def test_item_covered_member_and_auditor_periods() -> None:
    audit = found("auditor_of", cik=W1, fiscal_year="2024")
    line = (
        "Deloitte & Touche LLP | Auditor auditor:pcaob:34 | entity | 2021-06-30"
        " | 2025-06-30 | FY2021 | FY2025 | 4 | – | –"
    )
    text = f"{MEMBER_HEADER}\n{line}"
    assert item_covered([passage(text, cik=W1)], audit.items[0], audit)
    assert not item_covered([passage(text, cik=U1)], audit.items[0], audit)
    old = text.replace("FY2025 | 4", "FY2023 | 4")
    assert not item_covered([passage(old, cik=W1)], audit.items[0], audit)

    seen = found("member_first_seen", cik=S1, member_id=f"{S1}:Product:automotive")
    row = "Automotive | Product | entity | 2024-01-28 | 2026-01-25 | FY2024 | FY2026 | 3 | – | –"
    member = f"{MEMBER_HEADER}\n{row}"
    assert coverage([passage(member, cik=S1)], seen) == [True]
    later = member.replace("| FY2024 |", "| FY2025 |")
    assert coverage([passage(later, cik=S1)], seen) == [False]


def test_item_covered_events_by_calendar_quarter() -> None:
    graph = found("filed_items", cik=S1, quarter="2024-Q1")
    lines = [
        "2 8-K items in the window",
        EVENTS_HEADER,
        "2024-03-01 | 5.02 | Departure of Directors | https://www.sec.gov/x",
        "2024-04-02 | 8.01 | Other Events | https://www.sec.gov/y",
    ]
    covered = coverage([passage("\n".join(lines), cik=S1)], graph)
    assert covered == [False, True, False]


def test_item_covered_text_passage_by_cik() -> None:
    audit = found("auditor_of", cik=W1, fiscal_year="2024")
    text = "Report of Independent Registered Public Accounting Firm ... /s/ Deloitte & Touche LLP"
    native = {"text": text, "cik": W1, "corpus": "sec_filings"}
    assert item_covered([native], audit.items[0], audit)
    assert not item_covered([native | {"cik": U1}], audit.items[0], audit)
    assert covered_items(native, audit) == [0]
    trend = found("metric_trend", cik=U1, metric="revenue", fiscal_year="2025")
    table = {"text": "Revenues | 146,410 | 133,100", "cik": U1, "corpus": "sec_filings"}
    assert coverage([table], trend) == [False, True, True]  # in millions


def test_coverage_through_layer1_graph_passages() -> None:
    graph = Layer1Graph.from_rows(
        world_rows(), aliases=load_aliases(), profiles=profiles()
    )
    request = Layer1Request(
        companies=((U1, "Alpha Power"),),
        facts=(FactAsk("auditors"),),
        cohort=(
            CohortFilter("sector", ("Utilities",)),
            CohortFilter("auditors", like_company="Alpha Power"),
        ),
        fiscal_years=(2023,),
    )
    passages, _ = graph.passages(request, None)
    rows = [p.as_dict() for p in passages]
    peers = found("shared_auditor_peers", cohort=UTILITIES, cik=U1, fiscal_year="2023")
    assert coverage(rows, peers) == [True, True, True]
    cohort_only = [r for r in rows if not r["cik"]]
    assert coverage(cohort_only, peers) == [False, True, True]
