"""Reproduce the cross-relation summary and co-clustering heatmaps.

The figures currently stored in ``calibration/results/cross-relation`` were
generated from ``all_z_scores.json``.  In particular, they were *not* made
from ``all_raw_interped_scores.json`` as an older script entry point suggests.

For every reader-story sample and every pair of dimensions, the analysis:

1. computes the full, uncentred cross-correlation;
2. divides it by the sequence length;
3. keeps the value (including its sign) with the greatest absolute magnitude;
4. builds a reader x story matrix from those values; and
5. applies spectral co-clustering, selecting k by the reader-label silhouette
   score.

Run from any working directory with::

    python calibration/src/analysis_methods/cross_relation_plots.py

The default output directory is ``calibration/results/cross-relation``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

# The script is intended to run on servers as well as desktop machines.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import correlate
from sklearn.cluster import SpectralCoclustering
from sklearn.metrics import calinski_harabasz_score, silhouette_score

CALIBRATION_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = CALIBRATION_ROOT / "data" / "processed_data" / "all_z_scores.json"
DEFAULT_OUTPUT_DIR = CALIBRATION_ROOT / "results" / "cross-relation"

DIMENSIONS = ("emotion", "entropy", "immersion", "insight")
DIMENSION_PAIRS = tuple(itertools.combinations(DIMENSIONS, 2))
PAIR_NAMES = tuple(f"{left}->{right}" for left, right in DIMENSION_PAIRS)
RESULT_COLUMNS = (
    "Story",
    "Reader",
    "Pair",
    "Max_Corr",
    "Best_Lag",
    "Sequence_Length",
)


def load_processed_data(path: Path) -> Mapping[str, Mapping[str, Sequence[float]]]:
    """Load and minimally validate a processed curve JSON file."""

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected a non-empty JSON object in {path}")
    return data


def _entry_ids(entry_id: str) -> tuple[str, str]:
    """Extract ``Story...`` and ``reader...`` from a processed-data key."""

    parts = entry_id.split("_", maxsplit=2)
    if len(parts) < 2:
        raise ValueError(f"Invalid sample key {entry_id!r}; expected Story..._reader..._...")
    return parts[0], parts[1]


def _sample_curves(
    entry_id: str,
    curves: Mapping[str, Sequence[float]],
    min_sequence_length: int,
) -> dict[str, np.ndarray] | None:
    """Convert one sample's curves to validated one-dimensional arrays."""

    arrays: dict[str, np.ndarray] = {}
    for dimension in DIMENSIONS:
        key = f"{dimension}_cur"
        if key not in curves:
            raise KeyError(f"Sample {entry_id!r} has no {key!r} curve")

        values = np.asarray(curves[key], dtype=float)
        if values.ndim != 1:
            raise ValueError(f"Sample {entry_id!r}, {key!r} must be one-dimensional")
        if not np.isfinite(values).all():
            raise ValueError(f"Sample {entry_id!r}, {key!r} contains NaN or infinity")
        arrays[dimension] = values

    lengths = {len(values) for values in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"Sample {entry_id!r} has unequal curve lengths: {sorted(lengths)}")
    if next(iter(lengths)) < min_sequence_length:
        return None
    return arrays


def analyze_story_data(
    data: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    min_sequence_length: int = 10,
    flip_lag_sign: bool = False,
) -> pd.DataFrame:
    """Calculate the peak cross-correlation for all six dimension pairs.

    ``Max_Corr`` deliberately reproduces the historical calculation rather
    than a lag-wise Pearson correlation: ``scipy.signal.correlate(a, b) / N``.
    The peak is selected by absolute magnitude, but its original sign is kept.

    The historical plot labels a positive lag as "A leads B".  With SciPy's
    ``correlate(a, b)`` convention that interpretation requires negating the
    returned lag.  Leave ``flip_lag_sign`` false to reproduce the old figure;
    set it true when the numerical sign must agree with the axis description.
    """

    rows: list[dict[str, Any]] = []
    for entry_id, curve_data in data.items():
        story_id, reader_id = _entry_ids(entry_id)
        curves = _sample_curves(entry_id, curve_data, min_sequence_length)
        if curves is None:
            continue

        for dimension_a, dimension_b in DIMENSION_PAIRS:
            values_a = curves[dimension_a]
            values_b = curves[dimension_b]

            cross_corr = correlate(values_a, values_b, mode="full") / len(values_a)
            peak_index = int(np.argmax(np.abs(cross_corr)))
            # Curves within each sample have equal lengths.  This expression is
            # kept identical to the historical implementation.
            lags = np.arange(-len(values_a) + 1, len(values_a))
            best_lag = int(lags[peak_index])
            if flip_lag_sign:
                best_lag = -best_lag

            rows.append(
                {
                    "Story": story_id,
                    "Reader": reader_id,
                    "Pair": f"{dimension_a}->{dimension_b}",
                    "Max_Corr": float(cross_corr[peak_index]),
                    "Best_Lag": best_lag,
                    "Sequence_Length": len(values_a),
                }
            )

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if results.empty:
        raise ValueError("No samples were long enough to analyse")
    return results


def plot_correlation_summary(
    results: pd.DataFrame,
    output_path: Path,
    *,
    effect_threshold: float = 0.2,
) -> None:
    """Draw the lag histogram/KDE and correlation-strength box plots."""

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    strong_effects = results[results["Max_Corr"].abs() > effect_threshold]
    sns.histplot(
        data=strong_effects,
        x="Best_Lag",
        hue="Pair",
        kde=True,
        element="step",
        ax=axes[0],
    )
    axes[0].set_title("Distribution of Lags (Where Max Correlation Occurs)")
    axes[0].set_xlabel("Lag (Positive: A leads B, Negative: B leads A)")
    axes[0].axvline(0, color="red", linestyle="--")

    # This call mirrors the palette and category ordering in the original PNG.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        sns.boxplot(
            data=results,
            x="Pair",
            y="Max_Corr",
            ax=axes[1],
            palette="Set3",
            order=PAIR_NAMES,
        )
    axes[1].set_title("Correlation Strength across All Reader-Story Pairs")
    axes[1].set_ylim(-1, 1)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    print(
        f"Saved {output_path} "
        f"({len(strong_effects)}/{len(results)} rows above |corr| > "
        f"{effect_threshold:g})"
    )


def _pair_matrix(results: pd.DataFrame, pair_name: str) -> pd.DataFrame:
    """Create the reader x story matrix used by spectral co-clustering."""

    pair_results = results[results["Pair"] == pair_name]
    if pair_results.empty:
        raise ValueError(f"No cross-correlation rows found for pair {pair_name!r}")
    return pair_results.pivot(index="Reader", columns="Story", values="Max_Corr").fillna(0.0)


def find_best_n_clusters(
    matrix: np.ndarray,
    *,
    max_k: int = 8,
    random_state: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Select k using the silhouette score of the reader cluster labels.

    To reproduce the saved CSV, ``max_k`` is an exclusive upper bound.  The
    original run used 8, so candidate values were 2 through 7.
    """

    if matrix.ndim != 2 or min(matrix.shape) < 3:
        raise ValueError(
            "Co-clustering needs a two-dimensional matrix with at least "
            "three readers and three stories"
        )

    upper_bound = min(max_k, min(matrix.shape) - 1)
    candidate_ks = list(range(2, upper_bound))
    if not candidate_ks:
        raise ValueError(f"No valid k candidates for matrix shape {matrix.shape}")

    silhouette_scores: list[float] = []
    calinski_scores: list[float] = []

    for k in candidate_ks:
        try:
            model = SpectralCoclustering(n_clusters=k, random_state=random_state)
            model.fit(matrix)
            silhouette_scores.append(float(silhouette_score(matrix, model.row_labels_)))
            calinski_scores.append(float(calinski_harabasz_score(matrix, model.row_labels_)))
        except ValueError:
            # Preserve the old scoring behaviour for an invalid candidate while
            # allowing the remaining k values to be evaluated.
            silhouette_scores.append(-1.0)
            calinski_scores.append(-1.0)

    if max(silhouette_scores) == -1.0:
        raise ValueError("All candidate co-clustering solutions were invalid")

    silhouette_index = int(np.argmax(silhouette_scores))
    calinski_index = int(np.argmax(calinski_scores))
    best_k = candidate_ks[silhouette_index]

    details = {
        "k_range": candidate_ks,
        "silhouette_scores": silhouette_scores,
        "calinski_scores": calinski_scores,
        "best_k_silhouette": best_k,
        "best_sil_score": silhouette_scores[silhouette_index],
        "best_k_ch": candidate_ks[calinski_index],
        "best_ch_score": calinski_scores[calinski_index],
        "final_k": best_k,
    }
    return best_k, details


def plot_cocluster_heatmap(
    matrix: pd.DataFrame,
    reader_clusters: pd.Series,
    story_clusters: pd.Series,
    pair_name: str,
    output_path: Path,
) -> None:
    """Draw one matrix reordered by its reader and story cluster labels."""

    # Deliberately retain pandas' default sort implementation.  Its within-tie
    # ordering is visible in, and therefore part of, the historical heatmaps.
    sorted_reader_index = reader_clusters.sort_values().index
    sorted_story_index = story_clusters.sort_values().index
    sorted_matrix = matrix.loc[sorted_reader_index, sorted_story_index]
    sorted_reader_clusters = reader_clusters.loc[sorted_reader_index]
    sorted_story_clusters = story_clusters.loc[sorted_story_index]

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        sorted_matrix,
        cmap="RdBu_r",
        center=0,
        cbar_kws={"label": "Max Cross-Correlation"},
        ax=ax,
    )

    story_boundaries = np.where(np.diff(sorted_story_clusters.to_numpy()) != 0)[0] + 1
    for boundary in story_boundaries:
        ax.axvline(x=boundary, color="black", linewidth=2)

    reader_boundaries = np.where(np.diff(sorted_reader_clusters.to_numpy()) != 0)[0] + 1
    for boundary in reader_boundaries:
        ax.axhline(y=boundary, color="black", linewidth=2)

    for cluster_id in sorted_reader_clusters.unique():
        positions = np.flatnonzero(sorted_reader_clusters.to_numpy() == cluster_id)
        if positions.size:
            center_position = int(positions[len(positions) // 2])
            ax.text(
                -1.5,
                center_position,
                f"R{cluster_id}",
                fontsize=10,
                fontweight="bold",
                ha="right",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "lightblue",
                    "alpha": 0.7,
                },
            )

    for cluster_id in sorted_story_clusters.unique():
        positions = np.flatnonzero(sorted_story_clusters.to_numpy() == cluster_id)
        if positions.size:
            center_position = int(positions[len(positions) // 2])
            ax.text(
                center_position,
                -1.5,
                f"S{cluster_id}",
                fontsize=10,
                fontweight="bold",
                ha="center",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "lightcoral",
                    "alpha": 0.7,
                },
            )

    ax.set_title(
        f"Co-clustering Heatmap: {pair_name}\n(R=Reader Cluster, S=Story Cluster)",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Story (Clustered)", fontsize=11)
    ax.set_ylabel("Reader (Clustered)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all_pairs_coclustering(
    results: pd.DataFrame,
    output_dir: Path,
    *,
    max_k: int = 8,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and plot all six dimension-pair co-clustering models."""

    label_rows: list[dict[str, Any]] = []
    evaluation_rows: list[dict[str, Any]] = []

    for pair_name in PAIR_NAMES:
        matrix = _pair_matrix(results, pair_name)
        best_k, scores = find_best_n_clusters(
            matrix.to_numpy(), max_k=max_k, random_state=random_state
        )

        model = SpectralCoclustering(n_clusters=best_k, random_state=random_state)
        model.fit(matrix.to_numpy())
        reader_clusters = pd.Series(model.row_labels_, index=matrix.index, name="Reader_Cluster")
        story_clusters = pd.Series(model.column_labels_, index=matrix.columns, name="Story_Cluster")

        heatmap_path = output_dir / f"cocluster_heatmap_{pair_name}_k{best_k}.png"
        plot_cocluster_heatmap(
            matrix,
            reader_clusters,
            story_clusters,
            pair_name,
            heatmap_path,
        )

        label_rows.extend(
            {
                "Pair": pair_name,
                "Type": "Reader",
                "ID": reader_id,
                "Cluster": int(cluster_id),
                "Best_K": best_k,
            }
            for reader_id, cluster_id in reader_clusters.items()
        )
        label_rows.extend(
            {
                "Pair": pair_name,
                "Type": "Story",
                "ID": story_id,
                "Cluster": int(cluster_id),
                "Best_K": best_k,
            }
            for story_id, cluster_id in story_clusters.items()
        )
        evaluation_rows.append(
            {
                "Pair": pair_name,
                "Best_K": best_k,
                "Silhouette_Score": scores["best_sil_score"],
                "Calinski_Harabasz_Score": scores["best_ch_score"],
                "Best_K_by_Silhouette": scores["best_k_silhouette"],
                "Best_K_by_CH": scores["best_k_ch"],
            }
        )
        print(f"Saved {heatmap_path} (k={best_k}, silhouette={scores['best_sil_score']:.6f})")

    labels = pd.DataFrame(label_rows)
    evaluations = pd.DataFrame(evaluation_rows)
    labels.to_csv(output_dir / "cocluster_labels.csv", index=False)
    evaluations.to_csv(output_dir / "clustering_evaluation_scores.csv", index=False)
    return labels, evaluations


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce the cross-correlation summary and the six spectral co-clustering heatmaps."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Processed curve JSON (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for figures and CSV files (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--effect-threshold",
        type=float,
        default=0.2,
        help="Only values above this absolute threshold enter the lag histogram",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=8,
        help="Exclusive upper bound for candidate cluster counts (default: 8)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for spectral co-clustering (default: 0)",
    )
    parser.add_argument(
        "--flip-lag-sign",
        action="store_true",
        help=(
            "Negate Best_Lag so positive values mathematically mean A leads B. "
            "Omit this flag to reproduce the historical PNG exactly."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_processed_data(input_path)
    results = analyze_story_data(data, flip_lag_sign=args.flip_lag_sign)
    results.to_csv(output_dir / "cross_correlation_results.csv", index=False)

    plot_correlation_summary(
        results,
        output_dir / "correlation Strength_raw.png",
        effect_threshold=args.effect_threshold,
    )
    _, evaluations = run_all_pairs_coclustering(
        results,
        output_dir,
        max_k=args.max_k,
        random_state=args.random_state,
    )

    print("\nClustering summary:")
    print(evaluations.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
