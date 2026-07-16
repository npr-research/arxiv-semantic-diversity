#!/usr/bin/env python3
"""Compute yearly abstract-embedding heterogeneity and cluster labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze yearly heterogeneity in SPECTER2 abstract embeddings."
    )
    parser.add_argument("--embeddings", type=Path, default=Path("data/embeddings/specter2_embeddings.npy"))
    parser.add_argument("--papers", type=Path, default=Path("data/embeddings/specter2_papers.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/specter2_heterogeneity_by_year.csv"))
    parser.add_argument("--cluster-labels", type=Path, default=Path("data/processed/specter2_cluster_labels.csv"))
    parser.add_argument("--k", type=int, default=12, help="Fixed number of clusters per year.")
    parser.add_argument("--min-papers-for-clustering", type=int, default=30)
    parser.add_argument("--pairwise-sample", type=int, default=2000)
    parser.add_argument("--silhouette-sample", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=12345)
    return parser.parse_args()


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def cosine_distance_to_centroid(matrix: np.ndarray) -> np.ndarray:
    centroid = matrix.mean(axis=0, keepdims=True)
    centroid = l2_normalize(centroid)
    return 1.0 - matrix @ centroid.T[:, 0]


def mean_pairwise_cosine_distance(
    matrix: np.ndarray,
    *,
    max_sample: int,
    rng: np.random.Generator,
) -> float:
    if len(matrix) < 2:
        return float("nan")
    if len(matrix) > max_sample:
        indices = rng.choice(len(matrix), size=max_sample, replace=False)
        matrix = matrix[indices]
    similarities = matrix @ matrix.T
    upper = np.triu_indices(len(matrix), k=1)
    return float(np.mean(1.0 - similarities[upper]))


def entropy_from_labels(labels: np.ndarray) -> tuple[float, float, float]:
    _, counts = np.unique(labels, return_counts=True)
    shares = counts / counts.sum()
    entropy = float(-(shares * np.log(shares)).sum())
    effective_clusters = float(np.exp(entropy))
    largest_cluster_share = float(shares.max())
    return entropy, effective_clusters, largest_cluster_share


def cluster_year(
    matrix: np.ndarray,
    *,
    k: int,
    random_state: int,
    silhouette_sample: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    actual_k = min(k, len(matrix))
    kmeans = KMeans(n_clusters=actual_k, random_state=random_state, n_init="auto")
    labels = kmeans.fit_predict(matrix)
    entropy, effective_clusters, largest_cluster_share = entropy_from_labels(labels)

    if actual_k > 1 and len(matrix) > actual_k:
        sample_size = min(silhouette_sample, len(matrix))
        silhouette = float(
            silhouette_score(
                matrix,
                labels,
                metric="cosine",
                sample_size=sample_size,
                random_state=random_state,
            )
        )
    else:
        silhouette = float("nan")

    return labels, {
        "cluster_k": int(actual_k),
        "cluster_entropy": entropy,
        "effective_cluster_count": effective_clusters,
        "largest_cluster_share": largest_cluster_share,
        "kmeans_inertia_per_paper": float(kmeans.inertia_ / len(matrix)),
        "silhouette_cosine": silhouette,
    }


def main() -> None:
    args = parse_args()
    papers = pd.read_csv(args.papers, dtype={"paper_id": str, "paper_id_base": str})
    embeddings = np.load(args.embeddings)
    if len(papers) != len(embeddings):
        raise RuntimeError(
            f"Manifest rows ({len(papers)}) do not match embeddings ({len(embeddings)})."
        )

    embeddings = l2_normalize(embeddings.astype(np.float32))
    papers["published_year"] = papers["published_year"].astype(int)
    rng = np.random.default_rng(args.random_state)
    rows: list[dict[str, float | int]] = []
    label_rows: list[pd.DataFrame] = []

    for year, group in papers.groupby("published_year", sort=True):
        indices = group.index.to_numpy()
        matrix = embeddings[indices]
        centroid_distances = cosine_distance_to_centroid(matrix)
        row: dict[str, float | int] = {
            "published_year": int(year),
            "paper_count": int(len(group)),
            "mean_distance_to_year_centroid": float(np.mean(centroid_distances)),
            "median_distance_to_year_centroid": float(np.median(centroid_distances)),
            "std_distance_to_year_centroid": float(np.std(centroid_distances)),
            "mean_pairwise_cosine_distance": mean_pairwise_cosine_distance(
                matrix,
                max_sample=args.pairwise_sample,
                rng=rng,
            ),
        }

        labels_frame = group[["paper_id", "paper_id_base", "published_year", "title"]].copy()
        if len(group) >= args.min_papers_for_clustering:
            labels, cluster_metrics = cluster_year(
                matrix,
                k=args.k,
                random_state=args.random_state + int(year),
                silhouette_sample=args.silhouette_sample,
            )
            row.update(cluster_metrics)
            labels_frame["cluster_label"] = labels
        else:
            row.update(
                {
                    "cluster_k": 0,
                    "cluster_entropy": float("nan"),
                    "effective_cluster_count": float("nan"),
                    "largest_cluster_share": float("nan"),
                    "kmeans_inertia_per_paper": float("nan"),
                    "silhouette_cosine": float("nan"),
                }
            )
            labels_frame["cluster_label"] = -1

        rows.append(row)
        label_rows.append(labels_frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.cluster_labels.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    pd.concat(label_rows, ignore_index=True).to_csv(args.cluster_labels, index=False)
    print(f"Wrote yearly heterogeneity metrics to {args.output}")
    print(f"Wrote per-paper yearly cluster labels to {args.cluster_labels}")


if __name__ == "__main__":
    main()
