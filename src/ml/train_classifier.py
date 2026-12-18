#!/usr/bin/env python3
"""
TNGTrading — Part III Unsupervised Galaxy Morphology Classifier
Extracts 512-dim pretrained ResNet-18 visual embeddings from curated 224x224
PNGs, reduces dimensionality with PCA, fits a Gaussian Mixture Model (GMM)
selecting k in {3, 4} via Silhouette Score, uses native GMM posterior
probabilities (`predict_proba`) for the DIKW >= 0.70 confidence gate, and
optionally updates PostgreSQL + ODS materialized views.

Usage:
    python src/ml/train_classifier.py            # train & save model artifact only
    python src/ml/train_classifier.py --write-db # train & update PostgreSQL prices
"""

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

# Configuration
LAKE_DIR = Path("tng100_lake")
MODEL_DIR = Path("models")
CONFIDENCE_THRESHOLD = 0.70  # DIKW gate: predictions below 0.70 stay Unclassified (0)

CLUSTER_LABELS = {
    0: ("Compact Spheroid", "High central light concentration and smooth radial profile."),
    1: ("Structured Disk", "Extended luminous disk with distinct color/structural gradients."),
    2: ("Diffuse / Irregular", "Asymmetric or low-surface-brightness extended morphology."),
    3: ("Luminous Giant Core", "Bright extended bulge with broad outer stellar envelope."),
}


# ----------------------------------------------------------------------------
# 1. Visual Feature Extraction (Pretrained ResNet-18 Embeddings)
# ----------------------------------------------------------------------------
def extract_features_resnet(paths: list[Path]) -> np.ndarray:
    """Extracts 512-dim visual embeddings from curated 224x224 RGB PNGs."""
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    backbone.fc = torch.nn.Identity()
    backbone.eval()

    prep = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        feats = [backbone(prep(Image.open(p).convert("RGB")).unsqueeze(0)).squeeze(0).numpy() for p in paths]
    return np.vstack(feats)


# ----------------------------------------------------------------------------
# 2. Reusable Pricing & Scarcity Helper (also imported by Part IV)
# ----------------------------------------------------------------------------
def compute_scarcity_multiplier(n_avail_total: int, n_avail_class: int) -> float:
    if n_avail_total <= 0:
        return 1.000
    raw = 1.0 + 0.35 * math.log(n_avail_total / (n_avail_class + 5.0))
    return round(max(1.000, min(2.500, raw)), 3)


def recompute_scarcity_and_valuations(cur) -> int:
    """Recomputes available_count, scarcity_multiplier, appends valuations, & refreshes ODS views."""
    cur.execute("SELECT COUNT(*) FROM galaxy WHERE is_sold = FALSE AND class_id <> 0;")
    n_avail_total = int(cur.fetchone()[0])

    cur.execute(
        """
        SELECT gc.class_id, COUNT(g.galaxy_id) FILTER (WHERE g.is_sold = FALSE)
        FROM galaxy_class gc LEFT JOIN galaxy g ON g.class_id = gc.class_id
        GROUP BY gc.class_id;
        """
    )
    multipliers = {}
    for cid, n_avail in cur.fetchall():
        mult = 1.000 if cid == 0 else compute_scarcity_multiplier(n_avail_total, int(n_avail))
        multipliers[cid] = mult
        cur.execute(
            "UPDATE galaxy_class SET available_count = %s, scarcity_multiplier = %s, last_computed = NOW() WHERE class_id = %s;",
            (int(n_avail), mult, cid),
        )

    cur.execute(
        """
        SELECT g.galaxy_id, g.class_id, v.base_price_usd, v.price_usd
        FROM galaxy g JOIN valuation v ON v.galaxy_id = g.galaxy_id AND v.is_current = TRUE
        WHERE g.is_sold = FALSE;
        """
    )
    revalued = 0
    for gid, cid, base_price, old_price in cur.fetchall():
        mult = multipliers.get(cid, 1.000)
        new_price = round(float(base_price) * mult, 2)
        if abs(new_price - float(old_price)) >= 0.01:
            cur.execute("UPDATE valuation SET is_current = FALSE WHERE galaxy_id = %s AND is_current = TRUE;", (gid,))
            cur.execute(
                """
                INSERT INTO valuation (galaxy_id, class_id, base_price_usd, scarcity_multiplier, price_usd, is_current)
                VALUES (%s, %s, %s, %s, %s, TRUE);
                """,
                (gid, cid, base_price, mult, new_price),
            )
            revalued += 1

    for mv in ("mv_available_catalog", "mv_class_inventory_summary"):
        cur.execute("SELECT to_regclass(%s);", (mv,))
        if cur.fetchone()[0]:
            cur.execute(f"REFRESH MATERIALIZED VIEW {mv};")
    return revalued


# ----------------------------------------------------------------------------
# 3. Train, Score & Optionally Sync to PostgreSQL
# ----------------------------------------------------------------------------
def write_predictions_to_db(preds: list[dict], best_k: int, model_version: str) -> None:
    import psycopg2

    dsn = os.getenv("DATABASE_URL", "").strip().replace("postgresql+psycopg2://", "postgresql://", 1)
    if not dsn:
        raise SystemExit("DATABASE_URL not set in .env.")

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        # Step 1: Seed discovered morphology classes (1..best_k)
        for idx in range(best_k):
            cid = idx + 1
            cname, cdesc = CLUSTER_LABELS.get(idx, (f"Cluster {cid}", "Unsupervised visual cluster."))
            cur.execute(
                """
                INSERT INTO galaxy_class (class_id, class_name, description) VALUES (%s, %s, %s)
                ON CONFLICT (class_id) DO UPDATE SET class_name = EXCLUDED.class_name, description = EXCLUDED.description;
                """,
                (cid, cname, cdesc),
            )
        # Step 2: Update galaxy classifications & mark assets CLASSIFIED
        cur.executemany(
            "UPDATE galaxy SET class_id = %s, class_confidence = %s, ml_model_version = %s WHERE galaxy_id = %s;",
            [(p["class_id"], p["confidence"], model_version, p["galaxy_id"]) for p in preds],
        )
        cur.executemany(
            "UPDATE asset SET processing_status = 'CLASSIFIED' WHERE galaxy_id = %s AND processing_status = 'VALIDATED';",
            [(p["galaxy_id"],) for p in preds],
        )
        # Step 3: Recompute scarcity multipliers, append valuations, & refresh views
        revalued = recompute_scarcity_and_valuations(cur)

    print(f"DB Sync Complete: {len(preds)} galaxies updated | {revalued} scarcity valuations appended.")


def train_and_classify(write_db: bool = False) -> None:
    paths = sorted((LAKE_DIR / "curated").glob("*.png"), key=lambda p: int(p.stem))
    if len(paths) < 10:
        raise SystemExit(f"Need at least 10 curated PNGs in {LAKE_DIR / 'curated'}; found {len(paths)}.")

    print(f"Extracting ResNet-18 embeddings for {len(paths)} curated galaxies...")
    X_raw = extract_features_resnet(paths)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=min(8, X_scaled.shape[0] - 1, X_scaled.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # Fit Gaussian Mixture Model for k in {3, 4}, picking highest Silhouette Score
    scores, best_k, best_sil, best_gmm = {}, 3, -1.0, None
    for k in (3, 4):
        gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=42)
        labels = gmm.fit_predict(X_pca)
        sil = float(silhouette_score(X_pca, labels))
        scores[k] = round(sil, 4)
        if sil > best_sil:
            best_k, best_sil, best_gmm = k, sil, gmm

    # Native calibrated posterior probabilities from GMM -> DIKW >= 0.70 gate
    probs = best_gmm.predict_proba(X_pca)
    raw_clusters = probs.argmax(axis=1)
    confidences = probs.max(axis=1)

    model_version = f"resnet18-pca-gmm-k{best_k}-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "pca": pca, "gmm": best_gmm, "model_version": model_version},
        MODEL_DIR / "galaxy_cluster_model.joblib",
    )

    preds = []
    for p, cl, conf in zip(paths, raw_clusters, confidences):
        cid = int(cl) + 1 if float(conf) >= CONFIDENCE_THRESHOLD else 0
        preds.append({"galaxy_id": int(p.stem), "class_id": cid, "confidence": round(float(conf), 4)})

    dist_counts = {cid: sum(1 for r in preds if r["class_id"] == cid) for cid in range(0, best_k + 1)}
    metrics = {
        "model_version": model_version,
        "num_images": len(paths),
        "pca_variance_explained": round(float(pca.explained_variance_ratio_.sum()), 4),
        "silhouette_scores_by_k": scores,
        "selected_k": best_k,
        "best_silhouette": round(best_sil, 4),
        "class_distribution": dist_counts,
    }
    (MODEL_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    classified = len(preds) - dist_counts[0]
    print(f"\nModel: {model_version}")
    print(f"Selected k={best_k} | Silhouette={best_sil:.4f} (scores={scores}) | PCA var={metrics['pca_variance_explained']:.1%}")
    print(f"Classified (>= {CONFIDENCE_THRESHOLD}): {classified} | Unclassified (< {CONFIDENCE_THRESHOLD}): {dist_counts[0]}")
    print(f"Class counts (0=Unclassified, 1..{best_k}=Clusters): {dist_counts}")
    print(f"Saved: {(MODEL_DIR / 'galaxy_cluster_model.joblib').resolve()}")

    if write_db:
        write_predictions_to_db(preds, best_k, model_version)


if __name__ == "__main__":
    load_dotenv()
    train_and_classify(write_db="--write-db" in sys.argv)