#!/usr/bin/env python3
"""Download arXiv metadata for cond-mat.stat-mech in fixed year windows."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SEARCH_URL = "https://export.arxiv.org/api/query"
MAX_PAGE_SIZE = 2000
MAX_QUERY_RESULTS = 30000
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
VERSION_SUFFIX_RE = re.compile(r"v\d+$")
WHITESPACE_RE = re.compile(r"\s+")
RETRY_DELAYS = (3.0, 9.0, 27.0)
RETRIABLE_HTTP_STATUS_CODES = {500, 502, 503, 504}

PAPER_FIELDS = [
    "paper_id",
    "paper_id_base",
    "entry_id_url",
    "title",
    "summary",
    "published",
    "updated",
    "published_year",
    "pdf_url",
    "doi",
    "journal_ref",
    "comment",
    "primary_category",
    "all_categories",
    "is_primary_stat_mech",
    "author_count",
    "author_names",
    "has_any_affiliation",
    "chunk_label",
    "chunk_start_year",
    "chunk_end_year",
]

INCIDENCE_FIELDS = [
    "paper_id",
    "paper_id_base",
    "chunk_label",
    "chunk_start_year",
    "chunk_end_year",
    "published_year",
    "author_position",
    "author_name",
    "author_key",
    "author_affiliation",
]


@dataclass(frozen=True)
class YearWindow:
    start_year: int
    end_year: int

    @property
    def label(self) -> str:
        return f"{self.start_year}_{self.end_year}"

    @property
    def start_bound(self) -> str:
        return f"{self.start_year}01010000"

    @property
    def end_bound(self) -> str:
        return f"{self.end_year}12312359"

    def split(self) -> tuple["YearWindow", "YearWindow"]:
        midpoint = (self.start_year + self.end_year) // 2
        if midpoint < self.start_year or midpoint >= self.end_year:
            raise ValueError(f"Window {self.label} cannot be split further.")
        return (
            YearWindow(self.start_year, midpoint),
            YearWindow(midpoint + 1, self.end_year),
        )

    @property
    def can_split(self) -> bool:
        return self.start_year < self.end_year


class ArxivFetchError(RuntimeError):
    def __init__(self, *, start: int, max_results: int, status_code: int | None, cause: Exception) -> None:
        self.start = start
        self.max_results = max_results
        self.status_code = status_code
        self.cause = cause
        super().__init__(f"arXiv request failed for start={start}, max_results={max_results}: {cause}")


class ArxivClient:
    def __init__(self, user_agent: str, sleep_seconds: float) -> None:
        self.user_agent = user_agent
        self.sleep_seconds = sleep_seconds
        self._last_request_ts: float | None = None

    def fetch(self, search_query: str, start: int, max_results: int) -> tuple[int, list[ET.Element]]:
        max_results = min(max_results, MAX_PAGE_SIZE)
        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        url = f"{SEARCH_URL}?{urlencode(params)}"
        request = Request(url, headers={"User-Agent": self.user_agent})

        for attempt, delay in enumerate((0.0, *RETRY_DELAYS), start=1):
            if delay:
                time.sleep(delay)
            self._respect_rate_limit()
            try:
                with urlopen(request, timeout=90) as response:
                    payload = response.read()
                self._last_request_ts = time.monotonic()
                root = ET.fromstring(payload)
                total = int(root.findtext(f"{OPENSEARCH}totalResults", default="0"))
                entries = root.findall(f"{ATOM}entry")
                return total, entries
            except (HTTPError, URLError, TimeoutError) as exc:
                if attempt == len(RETRY_DELAYS) + 1:
                    status_code = exc.code if isinstance(exc, HTTPError) else None
                    raise ArxivFetchError(
                        start=start,
                        max_results=max_results,
                        status_code=status_code,
                        cause=exc,
                    ) from exc
        raise RuntimeError("Unreachable state in fetch retry loop.")

    def _respect_rate_limit(self) -> None:
        if self._last_request_ts is None:
            return
        elapsed = time.monotonic() - self._last_request_ts
        remaining = self.sleep_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download arXiv metadata for cond-mat.stat-mech in fixed year windows."
    )
    parser.add_argument("--category", default="cond-mat.stat-mech")
    parser.add_argument("--start-year", type=int, default=1990)
    parser.add_argument("--end-year", type=int, default=datetime.now(tz=timezone.utc).year)
    parser.add_argument("--window-years", type=int, default=5)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--sleep-seconds", type=float, default=3.1)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing chunk CSV files and only download missing windows.",
    )
    parser.add_argument(
        "--user-agent",
        default="stat-mech-hypergraph/0.1 (mailto:replace-with-contact@example.org)",
        help="Set a descriptive User-Agent with contact information for arXiv.",
    )
    parser.add_argument(
        "--primary-only-query",
        action="store_true",
        help="Only keep records whose primary category matches the requested category.",
    )
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must be <= --end-year")
    if args.window_years < 1:
        parser.error("--window-years must be >= 1")
    if args.page_size < 1 or args.page_size > MAX_PAGE_SIZE:
        parser.error(f"--page-size must be between 1 and {MAX_PAGE_SIZE}")
    return args


def iter_windows(start_year: int, end_year: int, window_years: int) -> Iterable[YearWindow]:
    current = start_year
    while current <= end_year:
        window_end = min(current + window_years - 1, end_year)
        yield YearWindow(current, window_end)
        current = window_end + 1


def build_search_query(category: str, window: YearWindow) -> str:
    return (
        f"cat:{category} AND "
        f"submittedDate:[{window.start_bound} TO {window.end_bound}]"
    )


def normalize_space(value: str | None) -> str:
    if not value:
        return ""
    return WHITESPACE_RE.sub(" ", value).strip()


def normalize_author_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = normalized.lower().replace(".", " ")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return normalize_space(normalized)


def entry_text(element: ET.Element, tag: str) -> str:
    return normalize_space(element.findtext(f"{ATOM}{tag}", default=""))


def extension_text(element: ET.Element, tag: str) -> str:
    return normalize_space(element.findtext(f"{ARXIV}{tag}", default=""))


def parse_entry(
    entry: ET.Element,
    category: str,
    chunk_window: YearWindow,
    primary_only_query: bool,
) -> tuple[dict[str, str | int | bool] | None, list[dict[str, str | int]]]:
    entry_id_url = entry_text(entry, "id")
    paper_id = entry_id_url.rsplit("/", 1)[-1]
    paper_id_base = VERSION_SUFFIX_RE.sub("", paper_id)

    primary_node = entry.find(f"{ARXIV}primary_category")
    primary_category = primary_node.attrib.get("term", "") if primary_node is not None else ""
    if primary_only_query and primary_category != category:
        return None, []

    categories = [
        cat.attrib.get("term", "")
        for cat in entry.findall(f"{ATOM}category")
        if cat.attrib.get("term", "")
    ]
    pdf_url = ""
    for link in entry.findall(f"{ATOM}link"):
        if link.attrib.get("title") == "pdf":
            pdf_url = link.attrib.get("href", "")
            break

    author_rows: list[dict[str, str | int]] = []
    author_names: list[str] = []
    has_any_affiliation = False
    for position, author in enumerate(entry.findall(f"{ATOM}author"), start=1):
        name = normalize_space(author.findtext(f"{ATOM}name", default=""))
        affiliation = normalize_space(author.findtext(f"{ARXIV}affiliation", default=""))
        if affiliation:
            has_any_affiliation = True
        author_names.append(name)
        author_rows.append(
            {
                "paper_id": paper_id,
                "paper_id_base": paper_id_base,
                "chunk_label": chunk_window.label,
                "chunk_start_year": chunk_window.start_year,
                "chunk_end_year": chunk_window.end_year,
                "published_year": entry_text(entry, "published")[:4],
                "author_position": position,
                "author_name": name,
                "author_key": normalize_author_name(name),
                "author_affiliation": affiliation,
            }
        )

    paper_row: dict[str, str | int | bool] = {
        "paper_id": paper_id,
        "paper_id_base": paper_id_base,
        "entry_id_url": entry_id_url,
        "title": entry_text(entry, "title"),
        "summary": entry_text(entry, "summary"),
        "published": entry_text(entry, "published"),
        "updated": entry_text(entry, "updated"),
        "published_year": entry_text(entry, "published")[:4],
        "pdf_url": pdf_url,
        "doi": extension_text(entry, "doi"),
        "journal_ref": extension_text(entry, "journal_ref"),
        "comment": extension_text(entry, "comment"),
        "primary_category": primary_category,
        "all_categories": "|".join(categories),
        "is_primary_stat_mech": primary_category == category,
        "author_count": len(author_names),
        "author_names": "|".join(author_names),
        "has_any_affiliation": has_any_affiliation,
        "chunk_label": chunk_window.label,
        "chunk_start_year": chunk_window.start_year,
        "chunk_end_year": chunk_window.end_year,
    }
    return paper_row, author_rows


def fetch_window_total(client: ArxivClient, category: str, query_window: YearWindow) -> int:
    search_query = build_search_query(category, query_window)
    total, _ = client.fetch(search_query, start=0, max_results=1)
    return total


def harvest_window(
    client: ArxivClient,
    category: str,
    query_window: YearWindow,
    page_size: int,
    primary_only_query: bool,
    *,
    chunk_window: YearWindow | None = None,
) -> tuple[list[dict[str, str | int | bool]], list[dict[str, str | int]], int]:
    chunk_window = chunk_window or query_window
    total = fetch_window_total(client, category, query_window)
    api_calls = 1
    if total > MAX_QUERY_RESULTS:
        if not query_window.can_split:
            raise RuntimeError(
                f"[{chunk_window.label}] query window {query_window.label} returned {total} records and cannot be split further."
            )
        left, right = query_window.split()
        print(
            f"[{chunk_window.label}] query window {query_window.label} returned {total} records; "
            f"splitting retrieval into {left.label} and {right.label}",
            file=sys.stderr,
        )
        left_papers, left_incidence, left_calls = harvest_window(
            client,
            category,
            left,
            page_size,
            primary_only_query,
            chunk_window=chunk_window,
        )
        right_papers, right_incidence, right_calls = harvest_window(
            client,
            category,
            right,
            page_size,
            primary_only_query,
            chunk_window=chunk_window,
        )
        return (
            left_papers + right_papers,
            left_incidence + right_incidence,
            api_calls + left_calls + right_calls,
        )

    if total == 0:
        print(f"[{chunk_window.label}] no records in query window {query_window.label}", file=sys.stderr)
        return [], [], api_calls

    papers: list[dict[str, str | int | bool]] = []
    incidence: list[dict[str, str | int]] = []
    search_query = build_search_query(category, query_window)
    try:
        for start in range(0, total, page_size):
            batch_total, entries = client.fetch(search_query, start=start, max_results=page_size)
            api_calls += 1
            if batch_total != total:
                total = min(total, batch_total)
            for entry in entries:
                paper_row, author_rows = parse_entry(entry, category, chunk_window, primary_only_query)
                if paper_row is None:
                    continue
                papers.append(paper_row)
                incidence.extend(author_rows)
            fetched = min(start + len(entries), total)
            print(
                f"[{chunk_window.label}] query {query_window.label} fetched {fetched}/{total}",
                file=sys.stderr,
            )
            if not entries:
                break
        return papers, incidence, api_calls
    except ArxivFetchError as exc:
        should_split = (
            query_window.can_split
            and (exc.status_code in RETRIABLE_HTTP_STATUS_CODES or exc.status_code is None)
        )
        if not should_split:
            raise
        left, right = query_window.split()
        print(
            f"[{chunk_window.label}] query window {query_window.label} failed at start={exc.start} "
            f"with HTTP {exc.status_code or 'network error'}; retrying as {left.label} and {right.label}",
            file=sys.stderr,
        )
        left_papers, left_incidence, left_calls = harvest_window(
            client,
            category,
            left,
            page_size,
            primary_only_query,
            chunk_window=chunk_window,
        )
        right_papers, right_incidence, right_calls = harvest_window(
            client,
            category,
            right,
            page_size,
            primary_only_query,
            chunk_window=chunk_window,
        )
        return (
            left_papers + right_papers,
            left_incidence + right_incidence,
            api_calls + left_calls + right_calls,
        )


def chunk_paths(chunk_dir: Path, window: YearWindow) -> tuple[Path, Path]:
    return (
        chunk_dir / f"papers_{window.label}.csv",
        chunk_dir / f"paper_author_incidence_{window.label}.csv",
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_existing_chunk(
    chunk_dir: Path,
    window: YearWindow,
) -> tuple[list[dict[str, str]], list[dict[str, str]], int]:
    papers_path, incidence_path = chunk_paths(chunk_dir, window)
    papers = read_csv_rows(papers_path)
    incidence = read_csv_rows(incidence_path)
    return papers, incidence, 0


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    if "replace-with-contact" in args.user_agent:
        print(
            "Warning: replace the default --user-agent with your contact information for polite API usage.",
            file=sys.stderr,
        )

    client = ArxivClient(user_agent=args.user_agent, sleep_seconds=args.sleep_seconds)
    raw_dir = args.output_dir / "raw"
    chunk_dir = raw_dir / "chunks"
    all_papers: list[dict[str, str | int | bool]] = []
    all_incidence: list[dict[str, str | int]] = []
    summaries: list[dict[str, int | str]] = []

    for window in iter_windows(args.start_year, args.end_year, args.window_years):
        papers_path, incidence_path = chunk_paths(chunk_dir, window)
        if args.resume and papers_path.exists() and incidence_path.exists():
            print(f"[{window.label}] reusing existing chunk files", file=sys.stderr)
            papers, incidence, api_calls = load_existing_chunk(chunk_dir, window)
        else:
            papers, incidence, api_calls = harvest_window(
                client=client,
                category=args.category,
                query_window=window,
                page_size=args.page_size,
                primary_only_query=args.primary_only_query,
            )
        papers.sort(key=lambda row: (str(row["published"]), str(row["paper_id"])))
        incidence.sort(
            key=lambda row: (
                str(row["paper_id"]),
                int(row["author_position"]),
            )
        )

        write_csv(papers_path, PAPER_FIELDS, papers)
        write_csv(
            incidence_path,
            INCIDENCE_FIELDS,
            incidence,
        )

        all_papers.extend(papers)
        all_incidence.extend(incidence)
        summaries.append(
            {
                "chunk_label": window.label,
                "chunk_start_year": window.start_year,
                "chunk_end_year": window.end_year,
                "paper_count": len(papers),
                "incidence_count": len(incidence),
                "unique_author_keys": len({row["author_key"] for row in incidence}),
                "api_calls": api_calls,
            }
        )

    all_papers.sort(key=lambda row: (int(row["chunk_start_year"]), str(row["published"]), str(row["paper_id"])))
    all_incidence.sort(
        key=lambda row: (
            int(row["chunk_start_year"]),
            str(row["paper_id"]),
            int(row["author_position"]),
        )
    )
    write_csv(raw_dir / "papers_all.csv", PAPER_FIELDS, all_papers)
    write_csv(raw_dir / "paper_author_incidence_all.csv", INCIDENCE_FIELDS, all_incidence)
    write_csv(
        raw_dir / "chunk_summary.csv",
        [
            "chunk_label",
            "chunk_start_year",
            "chunk_end_year",
            "paper_count",
            "incidence_count",
            "unique_author_keys",
            "api_calls",
        ],
        summaries,
    )

    print(f"Wrote {len(all_papers)} papers and {len(all_incidence)} paper-author rows to {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
