#!/usr/bin/env python3
"""Encode arXiv paper titles and abstracts with SPECTER2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adapters import AutoAdapterModel
from tqdm.auto import tqdm
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create SPECTER2 embeddings for arXiv paper title/abstract text."
    )
    parser.add_argument("--input", type=Path, default=Path("data/raw/papers_all.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/embeddings"))
    parser.add_argument("--base-model", default="allenai/specter2_base")
    parser.add_argument("--adapter", default="allenai/specter2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--include-non-primary", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    return torch.device(requested)


def boolean_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def load_papers(path: Path, include_non_primary: bool, limit: int | None) -> pd.DataFrame:
    papers = pd.read_csv(path, dtype={"paper_id": str, "paper_id_base": str})
    if not include_non_primary and "is_primary_stat_mech" in papers.columns:
        papers = papers.loc[boolean_series(papers["is_primary_stat_mech"])]
    papers = papers.loc[
        papers["summary"].fillna("").astype(str).str.strip().ne(""),
        [
            "paper_id",
            "paper_id_base",
            "title",
            "summary",
            "published",
            "published_year",
            "primary_category",
            "chunk_label",
        ],
    ].copy()
    papers = papers.sort_values(["published_year", "published", "paper_id"]).reset_index(drop=True)
    if limit is not None:
        papers = papers.head(limit).copy()
    return papers


def make_texts(papers: pd.DataFrame, sep_token: str) -> list[str]:
    titles = papers["title"].fillna("").astype(str).str.strip()
    abstracts = papers["summary"].fillna("").astype(str).str.strip()
    return (titles + sep_token + abstracts).tolist()


def encode(
    texts: list[str],
    *,
    base_model: str,
    adapter: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
    normalize: bool,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoAdapterModel.from_pretrained(base_model)
    adapter_name = model.load_adapter(adapter, source="hf", load_as="specter2")
    model.set_active_adapters(adapter_name)
    if model.active_adapters is None:
        raise RuntimeError(f"Adapter {adapter_name!r} was loaded but not activated.")
    model.to(device)
    model.eval()

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
            batch = texts[start : start + batch_size]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                return_token_type_ids=False,
                max_length=max_length,
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            output = model(**inputs)
            embeddings = output.last_hidden_state[:, 0, :]
            if normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            chunks.append(embeddings.detach().cpu().float().numpy())
    return np.vstack(chunks).astype(np.float32)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    papers = load_papers(args.input, args.include_non_primary, args.limit)
    if papers.empty:
        raise RuntimeError(f"No papers with abstracts found in {args.input}.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    texts = make_texts(papers, tokenizer.sep_token or "[SEP]")
    embeddings = encode(
        texts,
        base_model=args.base_model,
        adapter=args.adapter,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        normalize=not args.no_normalize,
    )

    stem = "specter2"
    embeddings_path = args.output_dir / f"{stem}_embeddings.npy"
    manifest_path = args.output_dir / f"{stem}_papers.csv"
    metadata_path = args.output_dir / f"{stem}_metadata.json"

    np.save(embeddings_path, embeddings)
    papers.to_csv(manifest_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "base_model": args.base_model,
                "adapter": args.adapter,
                "device": str(device),
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "normalized": not args.no_normalize,
                "paper_count": int(len(papers)),
                "embedding_dim": int(embeddings.shape[1]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {embeddings.shape} embeddings to {embeddings_path}")
    print(f"Wrote aligned paper manifest to {manifest_path}")


if __name__ == "__main__":
    main()
