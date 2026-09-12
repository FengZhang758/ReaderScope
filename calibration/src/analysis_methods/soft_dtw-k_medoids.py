import argparse
import json
import os
import time
from typing import Literal

import kmedoids
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from sklearn.metrics import silhouette_score
from tslearn.metrics import soft_dtw


def build_sequence(item, smooth: Literal[None, "savgol", "ma"] = None, **smooth_kwargs):
    seq = np.stack(
        [item["emotion_cur"], item["entropy_cur"], item["immersion_cur"], item["insight_cur"]],
        axis=1,
    )

    if smooth is None:
        return seq
    w = smooth_kwargs.get("w", 3)
    poly = smooth_kwargs.get("poly", 2)

    if smooth == "ma":
        for d in range(seq.shape[1]):
            seq[:, d] = np.convolve(seq[:, d], np.ones(w) / w, mode="same")
    elif smooth == "savgol":
        from scipy.signal import savgol_filter

        T = seq.shape[0]
        win = min(w, T if T % 2 == 1 else T - 1)
        if win >= 3:
            for d in range(seq.shape[1]):
                seq[:, d] = savgol_filter(
                    seq[:, d], window_length=win, polyorder=poly, mode="interp"
                )

    return seq


def compute_distance_matrix(X, WEIGHTS, gamma=0.1):

    t1 = time.time()
    logger.info("Computing Distance matrix D.")
    N = len(X)
    D = np.zeros((N, N))

    logger.info("Precompute autocorrelation terms....")
    self_dists = []
    for i in range(N):
        x_w = X[i] * WEIGHTS
        self_dists.append(soft_dtw(x_w, x_w, gamma=gamma))

    logger.info("Computing distance matrix...")
    for i in range(N):
        for j in range(i + 1, N):
            x_w = X[i] * WEIGHTS
            y_w = X[j] * WEIGHTS
            d_xy = soft_dtw(x_w, y_w, gamma=gamma)

            dist = d_xy - 0.5 * (self_dists[i] + self_dists[j])

            D[i, j] = D[j, i] = max(0, dist)

    np.save(os.path.join(result_dir, f"dtw_weight-gamma{gamma * 100}%.npy"), D)
    t2 = time.time()
    logger.info("Computed distance matrix in {:.4f} seconds", t2 - t1)
    return D


def plot_cluster(labels, medoid_ids, X, cluster_id, dim=0):
    plt.figure(figsize=(8, 4))
    for i, x in enumerate(X):
        if labels[i] == cluster_id:
            plt.plot(x[:, dim], color="gray", alpha=0.3)

    medoid_id = medoid_ids[cluster_id]
    plt.plot(X[medoid_id][:, dim], color="red", linewidth=3, label="Medoid")
    dim_list = ["emotion", "entropy", "immersion", "insight"]
    plt.title(f"Cluster {cluster_id} | Dimension {dim_list[dim]}")
    plt.xlabel("Chapter index")
    plt.ylabel("z-score")
    plt.legend()
    plt.savefig(os.path.join(result_dir, f"bset_cluster{cluster_id}_{dim_list[dim]}_cur.png"))
    plt.close()


def plot_all_clusters_all_dims(data, clusters, medoids, dims, gamma):
    K = len(clusters)
    D = len(dims)

    fig, axes = plt.subplots(D, K, figsize=(3.5 * K, 2.5 * D), sharex=False, sharey=True)

    if D == 1:
        axes = axes[np.newaxis, :]
    if K == 1:
        axes = axes[:, np.newaxis]

    for col, (cid, idxs) in enumerate(sorted(clusters.items())):
        for row, dim in enumerate(dims):
            ax = axes[row, col]

            for i in idxs:
                ax.plot(data[i][dim], color="gray", alpha=0.25, linewidth=1)

            # medoid
            m_idx = medoids[cid]
            ax.plot(data[m_idx][dim], color="red", linewidth=2)

            if row == 0:
                ax.set_title(f"Cluster {cid}", fontsize=11)

            if col == 0:
                ax.set_ylabel(dim.replace("_cur", ""), fontsize=10)

            ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(result_dir, f"best_cluster_all_fig_gamma{gamma * 100}%.png"))


def pam_dtw(
    result_dir,
    WEIGHTS,
    data_type: Literal["z", "raw", "z_interped"],
    gamma: float,
    smooth_type=None,
    **smooth_params,
):
    DATA_PATH = f"data/processed_data/all_{data_type}_scores.json"
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
    keys = list(data.keys())
    X = [build_sequence(data[k], smooth=smooth_type, **smooth_params) for k in keys]
    N = len(X)
    logger.info("Preparing to process {} records.", N)

    np_file_path = os.path.join(result_dir, f"dtw_weight-gamma{gamma * 100}%.npy")
    if os.path.exists(np_file_path):
        D = np.load(np_file_path)
        D_no_diag = D.copy()
        np.fill_diagonal(D_no_diag, np.inf)

        min_val = np.min(D_no_diag)
        max_val = np.max(D)
        mean_val = np.mean(D[np.triu_indices(D.shape[0], k=1)])

        print("Similarity distance matrix min/max analysis:")
        print(f"Min value: {min_val}")
        print(f"Max value: {max_val}")
        print(f"Mean value: {mean_val}")
    else:
        logger.warning(
            "Distance matrix cache does not exist; computing it now: {}",
            np_file_path,
        )
        D = compute_distance_matrix(X, WEIGHTS, gamma)
    logger.info("D data loaded")

    K_range = range(2, 50)
    sil_scores = []

    for k in K_range:
        model = kmedoids.KMedoids(
            n_clusters=k, metric="precomputed", method="fasterpam", init="build", random_state=42
        )

        labels = model.fit_predict(D)
        score = silhouette_score(D, labels, metric="precomputed")
        sil_scores.append(score)
        print(f"K={k}, silhouette={score:.4f}")

    plt.figure(figsize=(6, 4))
    plt.plot(list(K_range), sil_scores, marker="o")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette score")
    plt.title("Silhouette score vs K")
    plt.grid(True)
    plt.savefig(os.path.join(result_dir, f"K-silhouette_gamma{gamma * 100}%.png"))
    plt.close()

    best_K = list(K_range)[np.argmax(sil_scores)]
    print(f"The best value for K: {best_K}")

    best_model = kmedoids.KMedoids(
        n_clusters=best_K, metric="precomputed", method="fasterpam", init="build", random_state=42
    )

    labels = best_model.fit_predict(D)
    medoid_ids = best_model.medoid_indices_
    print("The optimal K value partition:")
    print(f"labels:{labels}")
    print(f"medoid_ids:{medoid_ids}")

    print("\n========== Clusters (Medoids) ==========")
    medoid_data = {}
    for cluster_id, medoid_idx in enumerate(medoid_ids):
        medoid_key = keys[medoid_idx]
        medoid_sequence = X[medoid_idx]
        medoid_data[f"cluster{cluster_id}"] = {
            "medoid_index": int(medoid_idx),
            "medoid_key": medoid_key,
            "medoid_sequence": medoid_sequence.tolist(),
        }
        print(f"\nCluster {cluster_id}:")
        print(f"  Medoid Index: {medoid_idx}")
        print(f"  Medoid Key: {medoid_key}")
        print(f"  Medoid Sequence Shape: {medoid_sequence.shape}")

    with open(
        os.path.join(result_dir, f"best_K_cluster_result_gamma{gamma * 100}%.json"),
        "w",
        encoding="utf-8",
    ) as f:
        cluster_res = {}
        for label_i in range(best_K):
            label_indices = [i for i, label in enumerate(labels) if label == label_i]
            cluster_res[f"cluster{label_i}"] = [
                f"{keys[i].split('_')[0]}_{keys[i].split('_')[1]}" for i in label_indices
            ]
        json.dump(cluster_res, f, indent=4, ensure_ascii=False)

    from collections import defaultdict

    clusters = defaultdict(list)
    for i, lab in enumerate(labels):
        clusters[lab].append(i)

    # 2. medoid_ids → medoids dict
    medoids = {cid: midx for cid, midx in enumerate(medoid_ids)}

    plot_data = []
    for seq in X:
        plot_data.append({"weighted": np.dot(seq, WEIGHTS)})

    dims = ["weighted"]

    plot_all_clusters_all_dims(plot_data, clusters, medoids, dims, gamma)


def get_param():
    parser = argparse.ArgumentParser(
        description="To run the script, you need to select a weight combination (0 1 2 3 4) and a gamma value"
    )
    parser.add_argument(
        "data_type",
        type=str,
        choices=["z", "raw", "z_interped", "raw_interped"],
        help="Type of data to process",
    )
    parser.add_argument(
        "weighted_type_id",
        type=int,
        choices=[0, 1, 2, 3, 4],
        help="Index of the weighted combination",
    )
    parser.add_argument(
        "gamma",
        type=float,
        help="Gamma value used for smoothing (larger values mean smoother; typical values are 1.0, 0.5, 0.1)",
    )
    args = parser.parse_args()
    print("weighted_type_id:", args.weighted_type_id)
    return args


if __name__ == "__main__":
    weights_resDir_dict = {
        0: {"WEIGHTS": [1.0, 1.0, 1.0, 1.0], "result_dir": "weights1111_4dim"},
        1: {"WEIGHTS": [1.0, 0.0, 0.0, 0.0], "result_dir": "weights1000_emotion"},
        2: {"WEIGHTS": [0.0, 1.0, 0.0, 0.0], "result_dir": "weights0100_entropy"},
        3: {"WEIGHTS": [0.0, 0.0, 1.0, 0.0], "result_dir": "weights0010_immersion"},
        4: {"WEIGHTS": [0.0, 0.0, 0.0, 1.0], "result_dir": "weights0001_insight"},
    }

    args = get_param()
    data_type = args.data_type
    cluster_object_id = args.weighted_type_id
    gamma = args.gamma

    dtw_k_medoids_dir = "soft_dtw-k_medoids"
    smooth_type_dir = "savgol_win7_poly3_dtw_res"

    data_type_dir = os.path.join(os.path.join("results", dtw_k_medoids_dir), data_type)
    smooth_type_dir = os.path.join(data_type_dir, smooth_type_dir)
    WEIGHTS = np.array(weights_resDir_dict[cluster_object_id]["WEIGHTS"])
    result_dir = weights_resDir_dict[cluster_object_id]["result_dir"]

    result_dir = os.path.join(smooth_type_dir, result_dir)
    os.makedirs(result_dir, exist_ok=True)

    # pam_dtw(result_dir, WEIGHTS,'interped',gamma = gamma, smooth_type= None)
    pam_dtw(result_dir, WEIGHTS, data_type, gamma=gamma, smooth_type="savgol", w=7, poly=3)
    # python soft_dtw-k_medoids.py z_interped 1 1.0
    # python soft_dtw-k_medoids.py raw 1 1.0
    # python soft_dtw-k_medoids.py raw_interped 1 2.0
