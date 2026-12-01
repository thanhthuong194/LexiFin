from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.data_pipeline.contracts.ingestion import FilingManifestEntry, FormType
from src.data_pipeline.pipelines.sec_state import ManifestLedger

pytestmark = pytest.mark.unit

CIK = "0000320193"
OTHER_CIK = "0000789019"


def _entry(
    accession: str,
    *,
    status: str = "success",
    cik: str = CIK,
    form: FormType = "10-K",
    run_id: str = "run-1",
) -> FilingManifestEntry:
    return FilingManifestEntry.model_validate(
        {
            "run_id": run_id,
            "filing_id": f"{cik}:{form}:{accession}",
            "cik": cik,
            "accession_number": accession,
            "form": form,
            "status": status,
            "error": "boom" if status == "failed" else None,
            "recorded_at": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )


def test_entries_keep_insertion_order_after_extend() -> None:
    first, second, third = _entry("a-1"), _entry("a-2"), _entry("a-3", form="10-Q")
    ledger = ManifestLedger([first])

    ledger.extend([second, third])

    assert ledger.entries == [first, second, third]


def test_form_entries_isolate_by_company_and_form() -> None:
    k1 = _entry("a-1")
    q1 = _entry("a-2", form="10-Q")
    other = _entry("a-3", cik=OTHER_CIK)
    k2 = _entry("a-4", status="failed")
    ledger = ManifestLedger([k1, q1, other, k2])

    assert ledger.form_entries(CIK, "10-K") == (k1, k2)
    assert ledger.form_entries(CIK, "10-Q") == (q1,)
    assert ledger.form_entries(OTHER_CIK, "10-K") == (other,)
    assert ledger.form_entries(OTHER_CIK, "8-K") == ()


def test_latest_success_is_last_success_even_if_a_failure_follows() -> None:
    old = _entry("a-1", run_id="run-1")
    new = _entry("a-1", run_id="run-2")
    failed = _entry("a-1", status="failed", run_id="run-3")
    ledger = ManifestLedger([old, new])
    ledger.extend([failed])

    assert ledger.latest_success(CIK, "10-K", "a-1") is new
    # keyed by form too
    assert ledger.latest_success(CIK, "10-Q", "a-1") is None


def test_failed_only_accession_has_no_latest_success() -> None:
    ledger = ManifestLedger(
        [_entry("a-1", status="failed"), _entry("a-1", status="failed")]
    )

    assert ledger.latest_success(CIK, "10-K", "a-1") is None
    assert len(ledger.form_entries(CIK, "10-K")) == 2


def test_empty_ledger() -> None:
    ledger = ManifestLedger([])

    assert ledger.entries == []
    assert ledger.form_entries(CIK, "10-K") == ()
    assert ledger.latest_success(CIK, "10-K", "a-1") is None
