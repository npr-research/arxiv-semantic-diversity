#!/usr/bin/env python3
"""Enrich arXiv papers with OpenAlex institution country codes."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd
from tqdm.auto import tqdm


API_URL = "https://api.openalex.org/works"
SELECT_FIELDS = "id,doi,display_name,publication_year,authorships"
AUTHORSHIP_COLUMNS = [
    "paper_id",
    "paper_id_base",
    "doi",
    "openalex_id",
    "openalex_title",
    "openalex_publication_year",
    "author_position",
    "author_id",
    "author_name",
    "institution_id",
    "institution_name",
    "country_code",
]
COUNTRY_COLUMNS = ["paper_id", "paper_id_base", "doi", "openalex_id", "country_code"]
QUERY_COLUMNS = ["doi", "matched_openalex", "queried_at_unix", "error"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use OpenAlex DOI lookup to attach institutional country codes to arXiv papers."
    )
    parser.add_argument("--papers", type=Path, default=Path("data/embeddings/specter2_papers.csv"))
    parser.add_argument("--raw-papers", type=Path, default=Path("data/raw/papers_all.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument("--api-key", default=os.environ.get("OPENALEX_API_KEY", ""))
    parser.add_argument("--mailto", default=os.environ.get("OPENALEX_MAILTO", ""))
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def normalize_doi(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    doi = str(value).strip()
    doi = doi.removeprefix("https://doi.org/")
    doi = doi.removeprefix("http://doi.org/")
    doi = doi.removeprefix("doi:")
    doi = re.sub(r"\s+", "", doi)
    return doi.strip(" ,.;").lower()


def chunks(values: list[str], size: int) -> list[list[str]]:
    return [values[start : start + size] for start in range(0, len(values), size)]


def openalex_doi_filter(dois: list[str]) -> str:
    encoded_dois = [quote(doi, safe="") for doi in dois]
    return "doi:" + "|".join(encoded_dois)


def fetch_batch(dois: list[str], *, api_key: str, mailto: str, sleep_seconds: float) -> list[dict[str, Any]]:
    params = {
        "per_page": len(dois),
        "select": SELECT_FIELDS,
    }
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto
    url = f"{API_URL}?filter={openalex_doi_filter(dois)}&{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "arxiv-country-enrichment/0.1"})
    try:
        with urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAlex HTTP {exc.code}: {detail[:500]}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"OpenAlex request failed: {exc}") from exc
    finally:
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return payload.get("results", [])


def append_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if columns is not None:
        frame = frame.reindex(columns=columns)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def write_batch_outputs(
    *,
    batch: list[str],
    works: list[dict[str, Any]],
    paper_by_doi: dict[str, dict[str, Any]],
    authorships_path: Path,
    countries_path: Path,
    queried_path: Path,
    error: str = "",
) -> set[str]:
    matched_dois = {normalize_doi(work.get("doi")) for work in works}
    batch_authorship_rows, batch_country_rows = institution_rows(paper_by_doi, works)
    append_csv(authorships_path, batch_authorship_rows, AUTHORSHIP_COLUMNS)
    append_csv(countries_path, batch_country_rows, COUNTRY_COLUMNS)
    append_csv(
        queried_path,
        [
            {
                "doi": doi,
                "matched_openalex": doi in matched_dois,
                "queried_at_unix": time.time(),
                "error": "" if doi in matched_dois else error,
            }
            for doi in batch
        ],
        QUERY_COLUMNS,
    )
    return matched_dois


def institution_rows(paper_by_doi: dict[str, dict[str, Any]], works: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    authorship_rows: list[dict[str, Any]] = []
    country_rows: list[dict[str, Any]] = []

    for work in works:
        doi = normalize_doi(work.get("doi"))
        paper = paper_by_doi.get(doi)
        if paper is None:
            continue

        countries: set[str] = set()
        authorships = work.get("authorships") or []
        for author_position, authorship in enumerate(authorships, start=1):
            author = authorship.get("author") or {}
            institutions = authorship.get("institutions") or []
            if not institutions:
                authorship_rows.append(
                    {
                        "paper_id": paper["paper_id"],
                        "paper_id_base": paper["paper_id_base"],
                        "doi": doi,
                        "openalex_id": work.get("id", ""),
                        "openalex_title": work.get("display_name", ""),
                        "openalex_publication_year": work.get("publication_year", ""),
                        "author_position": author_position,
                        "author_id": author.get("id", ""),
                        "author_name": author.get("display_name", ""),
                        "institution_id": "",
                        "institution_name": "",
                        "country_code": "",
                    }
                )
                continue
            for institution in institutions:
                country_code = str(institution.get("country_code") or "").upper()
                if country_code:
                    countries.add(country_code)
                authorship_rows.append(
                    {
                        "paper_id": paper["paper_id"],
                        "paper_id_base": paper["paper_id_base"],
                        "doi": doi,
                        "openalex_id": work.get("id", ""),
                        "openalex_title": work.get("display_name", ""),
                        "openalex_publication_year": work.get("publication_year", ""),
                        "author_position": author_position,
                        "author_id": author.get("id", ""),
                        "author_name": author.get("display_name", ""),
                        "institution_id": institution.get("id", ""),
                        "institution_name": institution.get("display_name", ""),
                        "country_code": country_code,
                    }
                )

        for country_code in sorted(countries):
            country_rows.append(
                {
                    "paper_id": paper["paper_id"],
                    "paper_id_base": paper["paper_id_base"],
                    "doi": doi,
                    "openalex_id": work.get("id", ""),
                    "country_code": country_code,
                }
            )

    return authorship_rows, country_rows


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.batch_size > 100:
        raise ValueError("--batch-size must be between 1 and 100.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    authorships_path = args.output_dir / "openalex_authorship_institutions.csv"
    countries_path = args.output_dir / "openalex_work_countries.csv"
    queried_path = args.output_dir / "openalex_queried_dois.csv"
    summary_path = args.output_dir / "openalex_country_enrichment_summary.csv"

    papers = pd.read_csv(args.papers, dtype={"paper_id": str, "paper_id_base": str})
    raw = pd.read_csv(
        args.raw_papers,
        dtype={"paper_id": str, "paper_id_base": str},
        usecols=["paper_id", "paper_id_base", "doi", "published_year"],
    ).drop_duplicates("paper_id")
    papers = papers.merge(raw, on=["paper_id", "paper_id_base"], how="left", suffixes=("", "_raw"))
    papers["doi_normalized"] = papers["doi"].map(normalize_doi)
    papers_with_doi = papers.loc[papers["doi_normalized"].ne("")].copy()
    if args.limit is not None:
        papers_with_doi = papers_with_doi.head(args.limit).copy()

    already_seen: set[str] = set()
    if args.resume and queried_path.exists():
        existing_queries = pd.read_csv(queried_path)
        already_seen = set(existing_queries["doi"].dropna().astype(str).map(normalize_doi))
        existing_queries["doi"] = existing_queries["doi"].map(normalize_doi)
        existing_queries = existing_queries.reindex(columns=QUERY_COLUMNS)
        existing_queries.to_csv(queried_path, index=False)

    pending = papers_with_doi.loc[~papers_with_doi["doi_normalized"].isin(already_seen)].copy()
    paper_by_doi = {
        row.doi_normalized: {
            "paper_id": row.paper_id,
            "paper_id_base": row.paper_id_base,
        }
        for row in pending.itertuples(index=False)
    }
    doi_batches = chunks(pending["doi_normalized"].drop_duplicates().tolist(), args.batch_size)

    fetched_dois: set[str] = set()
    for batch in tqdm(doi_batches, desc="OpenAlex DOI batches"):
        try:
            works = fetch_batch(batch, api_key=args.api_key, mailto=args.mailto, sleep_seconds=args.sleep_seconds)
            fetched_dois.update(
                write_batch_outputs(
                    batch=batch,
                    works=works,
                    paper_by_doi=paper_by_doi,
                    authorships_path=authorships_path,
                    countries_path=countries_path,
                    queried_path=queried_path,
                )
            )
            continue
        except RuntimeError as exc:
            if len(batch) == 1:
                write_batch_outputs(
                    batch=batch,
                    works=[],
                    paper_by_doi=paper_by_doi,
                    authorships_path=authorships_path,
                    countries_path=countries_path,
                    queried_path=queried_path,
                    error=str(exc),
                )
                continue

        for doi in batch:
            try:
                works = fetch_batch([doi], api_key=args.api_key, mailto=args.mailto, sleep_seconds=args.sleep_seconds)
                fetched_dois.update(
                    write_batch_outputs(
                        batch=[doi],
                        works=works,
                        paper_by_doi=paper_by_doi,
                        authorships_path=authorships_path,
                        countries_path=countries_path,
                        queried_path=queried_path,
                    )
                )
            except RuntimeError as exc:
                write_batch_outputs(
                    batch=[doi],
                    works=[],
                    paper_by_doi=paper_by_doi,
                    authorships_path=authorships_path,
                    countries_path=countries_path,
                    queried_path=queried_path,
                    error=str(exc),
                )

    if authorships_path.exists():
        authorships = pd.read_csv(authorships_path, dtype={"paper_id": str, "paper_id_base": str})
        authorships = authorships.drop_duplicates()
        authorships.to_csv(authorships_path, index=False)
    else:
        authorships = pd.DataFrame(columns=AUTHORSHIP_COLUMNS)
        authorships.to_csv(authorships_path, index=False)

    if countries_path.exists():
        countries = pd.read_csv(countries_path, dtype={"paper_id": str, "paper_id_base": str})
        countries = countries.drop_duplicates()
        countries.to_csv(countries_path, index=False)
    else:
        countries = pd.DataFrame(columns=COUNTRY_COLUMNS)
        countries.to_csv(countries_path, index=False)

    if queried_path.exists():
        queried = pd.read_csv(queried_path)
        queried["doi"] = queried["doi"].map(normalize_doi)
        queried = queried.drop_duplicates("doi", keep="last")
        queried.to_csv(queried_path, index=False)
    else:
        queried = pd.DataFrame(columns=QUERY_COLUMNS)
        queried.to_csv(queried_path, index=False)

    matched_papers = set(countries["paper_id"].dropna().astype(str))
    summary = pd.DataFrame(
        [
            {
                "embedded_papers": int(len(papers)),
                "embedded_papers_with_doi": int(papers["doi_normalized"].ne("").sum()),
                "queried_dois_this_run": int(len(pending["doi_normalized"].drop_duplicates())),
                "openalex_dois_matched_this_run": int(len(fetched_dois)),
                "queried_dois_total": int(len(queried)),
                "papers_with_openalex_country": int(len(matched_papers)),
                "country_rows": int(len(countries)),
                "authorship_institution_rows": int(len(authorships)),
            }
        ]
    )
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote {authorships_path}")
    print(f"Wrote {countries_path}")
    print(f"Wrote {queried_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
