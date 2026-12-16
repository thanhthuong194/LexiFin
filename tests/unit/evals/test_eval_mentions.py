from __future__ import annotations

import pytest

from src.evals.mentions import (
    _fold,
    asks_lowest,
    company_name,
    in_order,
    mention_positions,
    name_phrases,
    names_company,
)
from src.evals.testset import CompanyRef

pytestmark = pytest.mark.unit

HORMEL = CompanyRef(cik="0000048465", name="HORMEL FOODS CORP /DE/", tickers=("HRL",))
DISNEY = CompanyRef(cik="0001744489", name="WALT DISNEY CO/", tickers=("DIS",))


def test_fold_keeps_length_and_maps_d_stroke() -> None:
    assert _fold("Đức đã") == "duc da"
    assert len(_fold("Nhật Bản")) == len("Nhật Bản")


def test_names_and_phrases() -> None:
    assert company_name("VALERO ENERGY CORP/TX") == "valero energy"
    assert "hormel" in name_phrases(HORMEL)
    assert names_company("Hormel's sales", HORMEL)
    assert names_company("HRL rose", HORMEL)
    assert not names_company("hrl rose", HORMEL)
    assert mention_positions("Disney, then DIS", DISNEY) == [0, 13]


def test_in_order_with_values_and_lowest() -> None:
    text = "Disney earned $5.0 billion; Hormel $1.2 billion. Disney leads."
    assert in_order(text, [DISNEY, HORMEL], [("5000000000", None), None])
    assert in_order(text, [HORMEL, DISNEY])  # no values: last mentions
    assert not in_order(text, [HORMEL, DISNEY], [None, ("5000000000", None)])
    assert in_order("Hormel, then Disney", [DISNEY, HORMEL], reverse=True)
    assert asks_lowest("Which has the lowest debt?")
    assert asks_lowest("Công ty nào thấp nhất?")
