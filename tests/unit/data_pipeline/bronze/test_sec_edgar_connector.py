from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import sec_edgar_downloader._Downloader as downloader_module

from src.data_pipeline.connectors.sec_filings import sec_edgar
from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    create_downloader,
    inspect_filing_directory,
    iter_accession_directories,
    parse_company_tickers,
)
from src.data_pipeline.storage.bronze import FileHashCache

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"{not json", "not valid JSON"),
        (b"\xff\xfe\x00", "not valid JSON"),
        (b"[]", "must be a JSON object"),
        (b'"text"', "must be a JSON object"),
        (b"{}", "contains no rows"),
        # Non-object rows are skipped; nothing usable left.
        (b'{"0": 1, "1": "x", "2": null}', "contains no rows"),
        (b'{"0": {"ticker": "AAA", "title": "A"}}', "invalid row"),
        (b'{"0": {"cik_str": "abc", "ticker": "AAA", "title": "A"}}', "invalid row"),
        (b'{"0": {"cik_str": null, "ticker": "AAA", "title": "A"}}', "invalid row"),
        (b'{"0": {"cik_str": 1, "title": "A"}}', "invalid row"),
    ],
)
def test_parse_company_tickers_rejects_bad_payloads(raw: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_company_tickers(raw)


def test_parse_company_tickers_pads_cik_strips_text_and_skips_non_objects() -> None:
    raw = json.dumps(
        {
            "0": {"cik_str": 320193, "ticker": " AAPL ", "title": " Apple Inc. "},
            "1": "garbage",
            "2": {"cik_str": "789019", "ticker": "MSFT", "title": "Microsoft"},
        }
    ).encode()

    frame = parse_company_tickers(raw)

    assert frame.to_dicts() == [
        {"ticker": "AAPL", "company_name": "Apple Inc.", "cik": "0000320193"},
        {"ticker": "MSFT", "company_name": "Microsoft", "cik": "0000789019"},
    ]


def test_create_downloader_builds_the_pinned_adapter_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Downloader.__init__ fetches SEC's ticker map; stub that call only.
    seen: list[str] = []

    def fake_mapping(user_agent: str) -> dict[str, str]:
        seen.append(user_agent)
        return {}

    monkeypatch.setattr(downloader_module, "get_ticker_to_cik_mapping", fake_mapping)

    downloader = create_downloader(" LexiFin ", " test@example.com ", tmp_path)

    assert isinstance(downloader, downloader_module.Downloader)
    assert downloader.download_folder == tmp_path
    assert seen == [" LexiFin   test@example.com "]


@pytest.mark.parametrize(("company", "email"), [("", "a@b.c"), ("Co", "  ")])
def test_create_downloader_rejects_missing_identity_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, company: str, email: str
) -> None:
    def no_network(_user_agent: str) -> dict[str, str]:
        raise AssertionError("must not reach SEC")

    monkeypatch.setattr(downloader_module, "get_ticker_to_cik_mapping", no_network)

    with pytest.raises(ValueError, match="SEC_COMPANY_NAME and SEC_EMAIL"):
        create_downloader(company, email, tmp_path)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (b"<SEC-HEADER>\n<FILING-DATE>20260115\n", date(2026, 1, 15)),
        (b"FILED AS OF DATE:\t\t20250302\n", date(2025, 3, 2)),
        (b"<SEC-HEADER>\nno date here\n", None),
    ],
)
def test_filing_date_from_header_or_none(
    tmp_path: Path, header: bytes, expected: date | None
) -> None:
    path = tmp_path / "full-submission.txt"
    path.write_bytes(header)

    assert sec_edgar._filing_date(path) == expected


def test_filing_date_only_reads_the_first_100k_bytes(tmp_path: Path) -> None:
    path = tmp_path / "full-submission.txt"
    path.write_bytes(b" " * 100_000 + b"<FILING-DATE>20260115\n")

    assert sec_edgar._filing_date(path) is None


def test_inspect_filing_directory_without_date_and_skips_empty_primary(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "acc-1"
    folder.mkdir()
    (folder / "full-submission.txt").write_bytes(b"no header date")
    (folder / "primary-document.html").write_bytes(b"")

    filing = inspect_filing_directory(folder, tmp_path, FileHashCache())

    assert filing.accession_number == "acc-1"
    assert filing.filing_date is None
    assert [artifact.role for artifact in filing.artifacts] == ["full_submission"]
    assert filing.artifacts[0].relative_path == "acc-1/full-submission.txt"


@pytest.mark.parametrize("contents", [None, b""])
def test_inspect_filing_directory_rejects_missing_or_empty_submission(
    tmp_path: Path, contents: bytes | None
) -> None:
    folder = tmp_path / "acc-1"
    folder.mkdir()
    if contents is not None:
        (folder / "full-submission.txt").write_bytes(contents)

    with pytest.raises(ValueError, match="Missing or empty filing submission"):
        inspect_filing_directory(folder, tmp_path, FileHashCache())


def test_iter_accession_directories_missing_root_and_sorted_dirs(
    tmp_path: Path,
) -> None:
    assert tuple(iter_accession_directories(tmp_path, "0000000001", "10-K")) == ()

    form_root = tmp_path / "sec-edgar-filings" / "0000000001" / "10-K"
    for name in ("b", "a"):
        (form_root / name).mkdir(parents=True)
    (form_root / "stray.txt").write_text("x")

    found = iter_accession_directories(tmp_path, "0000000001", "10-K")

    assert [path.name for path in found] == ["a", "b"]
