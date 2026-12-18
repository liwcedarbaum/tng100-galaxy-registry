#!/usr/bin/env python3
"""
TNGTrading — Part III Unsupervised Cluster Visualization
Loads the trained ResNet-18 + PCA + GMM model (models/galaxy_cluster_model.joblib)
and generates two diagnostic visuals from your curated galaxy cutouts:
  1. models/cluster_pca_scatter.png — 2D PC1 vs PC2 map of all galaxies & GMM centroids
  2. models/cluster_sample_grid.png — Top-5 highest-confidence galaxy thumbnails per cluster

Usage:
    python src/ml/visualize_clusters.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from train_classifier import CLUSTER_LABELS, CONFIDENCE_THRESHOLD, LAKE_DIR, MODEL_DIR, extract_features_resnet


def main() -> None:
    artifact = joblib.load(MODEL_DIR / "galaxy_cluster_model.joblib")
    scaler, pca, gmm = artifact["scaler"], artifact["pca"], artifact["gmm"]
    k = gmm.n_components

    paths = sorted((LAKE_DIR / "curated").glob("*.png"), key=lambda p: int(p.stem))
    print(f"Projecting {len(paths)} curated galaxies into PCA classification space...")
    X_pca = pca.transform(scaler.transform(extract_features_resnet(paths)))

    probs = gmm.predict_proba(X_pca)
    raw_cl = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    assigned = np.where(confs >= CONFIDENCE_THRESHOLD, raw_cl + 1, 0)

    # 1. PC1 vs PC2 Scatter Plot
    colors = {0: "#94A3B8", 1: "#2563EB", 2: "#16A34A", 3: "#D97706", 4: "#9333EA"}
    fig, ax = plt.subplots(figsize=(10, 7), dpi=180)
    for cid in range(0, k + 1):
        mask = assigned == cid
        if not np.any(mask):
            continue
        name = "Unclassified (<0.70)" if cid == 0 else f"Class {cid}: {CLUSTER_LABELS.get(cid - 1, (f'Cluster {cid}',))[0]}"
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colors.get(cid, "#334155"),
            marker="x" if cid == 0 else "o",
            s=55 if cid == 0 else 42,
            alpha=0.85, edgecolors="none" if cid == 0 else "#FFFFFF", linewidths=0.4,
            label=f"{name} (n={int(mask.sum())})",
        )

    # Plot GMM centroids in PC1-PC2 space
    ax.scatter(
        gmm.means_[:, 0], gmm.means_[:, 1],
        c="#0F172A", marker="*", s=240, edgecolors="#FFFFFF", linewidths=0.9,
        zorder=10, label="GMM Centroids",
    )
    v1, v2 = pca.explained_variance_ratio_[0] * 100, pca.explained_variance_ratio_[1] * 100
    ax.set_xlabel(f"PC1 ({v1:.1f}% variance)", fontsize=10, fontweight="bold")
    ax.set_ylabel(f"PC2 ({v2:.1f}% variance)", fontsize=10, fontweight="bold")
    ax.set_title(f"TNGTrading — Galaxy Classification Space ({artifact['model_version']})", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=8.5, loc="best")
    plt.tight_layout()
    scatter_path = MODEL_DIR / "cluster_pca_scatter.png"
    plt.savefig(scatter_path, dpi=180)
    plt.close(fig)

    # 2. Sample Thumbnail Grid (Top 5 most confident galaxies per cluster)
    n_show = 5
    fig, axes = plt.subplots(k, n_show, figsize=(11, 2.35 * k), dpi=160)
    fig.suptitle("Representative Galaxy Cutouts per Discovered Cluster (Top-5 Confidence)", fontsize=12, fontweight="bold")
    for row in range(k):
        cid = row + 1
        idxs = np.where(assigned == cid)[0]
        top_idxs = idxs[np.argsort(-confs[idxs])[:n_show]]
        cname = CLUSTER_LABELS.get(row, (f"Cluster {cid}",))[0]
        for col in range(n_show):
            ax = axes[row, col] if k > 1 else axes[col]
            ax.axis("off")
            if col < len(top_idxs):
                i = top_idxs[col]
                ax.imshow(Image.open(paths[i]))
                ax.set_title(f"ID {paths[i].stem} ({confs[i]:.2f})", fontsize=8.5)
            if col == 0:
                ax.text(-0.18, 0.5, f"Class {cid}\n{cname}\n(n={len(idxs)})",
                        transform=ax.transAxes, ha="right", va="center", fontsize=9, fontweight="bold")
    plt.tight_layout(rect=[0.12, 0.0, 1.0, 0.95])
    grid_path = MODEL_DIR / "cluster_sample_grid.png"
    plt.savefig(grid_path, dpi=160)
    plt.close(fig)

    print(f"Saved:\n  1. {scatter_path.resolve()}\n  2. {grid_path.resolve()}")


if __name__ == "__main__":
    main()