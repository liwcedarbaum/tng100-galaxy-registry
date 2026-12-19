#!/usr/bin/env python3
"""
TNGTrading — Part IV Automated Data Lake Watcher & ML Re-Training Pipeline
Detects new or SHA-256-modified galaxy PNG cutouts in tng100_lake/, validates
and resizes them into curated/ (224x224 RGB), syncs metadata into PostgreSQL
`asset` via SQLAlchemy ORM, and seamlessly re-trains the ResNet-18 + PCA + GMM
classifier + scarcity pricing whenever changes are detected.

Usage:
    python src/pipeline/auto_retrain.py            # scan lake & retrain if changed
    python src/pipeline/auto_retrain.py --force    # force full retrain + DB sync
    python src/pipeline/auto_retrain.py --fetch 5  # download 5 new cutouts first
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image
from sqlalchemy import select

# Ensure project root is on sys.path when invoked as a script
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.app.models import Asset, Galaxy, SessionLocal
from src.ml.train_classifier import train_and_classify

LAKE_DIR = ROOT_DIR / "tng100_lake"
VALIDATED_DIR = LAKE_DIR / "validated"
CURATED_DIR = LAKE_DIR / "curated"
MANIFEST_PATH = LAKE_DIR / "manifest.json"

TNG_URL_TEMPLATE = (
    "https://www.tng-project.org/api/TNG100-1/snapshots/99/subhalos/{gid}/vis.png"
    "?partType=stars&partField=stellarComp-jwst_f200w-jwst_f115w-jwst_f070w"
    "&size=7&sizeType=rHalfMassStars&nPixels=512%2C512&rasterPx=512"
    "&rotation=face-on&plotStyle=edged_black"
    "&labelZ=False&labelScale=False&labelSim=False&labelHalo=False&colorbars=False"
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _upsert_manifest(galaxy_id: int, storage_uri: str, source_url: str, digest: str) -> None:
    """Persists manifest.json incrementally after each image so it never goes stale."""
    entries = {}
    if MANIFEST_PATH.exists():
        for item in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")):
            entries[int(item["galaxy_id"])] = item
    entries[galaxy_id] = {
        "galaxy_id": galaxy_id,
        "storage_uri": storage_uri,
        "source_url": source_url,
        "sha256": digest,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps([entries[k] for k in sorted(entries)], indent=2), encoding="utf-8"
    )


def ingest_cutout_bytes(galaxy_id: int, raw_bytes: bytes, source_url: str | None = None) -> dict:
    """Validates a PNG byte payload, writes validated + curated copies, and upserts `asset`."""
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    val_path = VALIDATED_DIR / f"{galaxy_id}.png"
    cur_path = CURATED_DIR / f"{galaxy_id}.png"
    val_path.write_bytes(raw_bytes)

    # Validate image readability & generate 224x224 RGB ML-ready copy
    with Image.open(val_path) as img:
        rgb = img.convert("RGB")
        rgb.resize((224, 224), Image.Resampling.LANCZOS).save(cur_path, format="PNG")

    digest = _sha256_file(val_path)
    uri = str(val_path.resolve())
    url = source_url or TNG_URL_TEMPLATE.format(gid=galaxy_id)
    _upsert_manifest(galaxy_id, uri, url, digest)

    with SessionLocal() as db:
        existing = db.scalar(select(Asset).where(Asset.storage_uri == uri))
        if existing:
            existing.hash = digest
            existing.processing_status = "VALIDATED"
        else:
            db.add(
                Asset(
                    galaxy_id=galaxy_id,
                    storage_uri=uri,
                    source_url=url,
                    hash=digest,
                    file_format="PNG",
                    processing_status="VALIDATED",
                )
            )
        db.commit()

    return {"galaxy_id": galaxy_id, "storage_uri": uri, "sha256": digest}


def fetch_new_cutouts(limit: int = 5) -> list[int]:
    """Downloads up to `limit` unimaged galaxies from the Illustris TNG100-1 API."""
    api_key = os.getenv("TNG_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TNG_API_KEY not set in .env (needed only for --fetch).")

    with SessionLocal() as db:
        imaged_ids = set(db.scalars(select(Asset.galaxy_id)).all())
        candidate_ids = [
            gid for gid in db.scalars(select(Galaxy.galaxy_id).order_by(Galaxy.galaxy_id)).all()
            if gid not in imaged_ids
        ][:limit]

    fetched = []
    for gid in candidate_ids:
        url = TNG_URL_TEMPLATE.format(gid=gid)
        req = Request(url, headers={"api-key": api_key})
        with urlopen(req, timeout=45) as resp:
            payload = resp.read()
        ingest_cutout_bytes(gid, payload, source_url=url)
        fetched.append(gid)
        print(f"Downloaded & validated cutout for galaxy {gid}")
    return fetched


def sync_lake_and_retrain(force: bool = False) -> dict:
    """
    Scans tng100_lake/ for new or hash-changed PNGs, syncs `asset` via ORM,
    and runs train_and_classify(write_db=True) when changes exist or force=True.
    """
    VALIDATED_DIR.mkdir(parents=True, exist_ok=True)
    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    # Collect disk PNGs (prefer validated/, fall back to curated/)
    files_by_id: dict[int, Path] = {}
    for zone_dir in (CURATED_DIR, VALIDATED_DIR):
        for p in zone_dir.glob("*.png"):
            if p.stem.isdigit():
                files_by_id[int(p.stem)] = p

    new_or_changed = 0
    with SessionLocal() as db:
        valid_gids = set(db.scalars(select(Galaxy.galaxy_id)).all())
        existing_by_uri = {a.storage_uri: a for a in db.scalars(select(Asset)).all()}

        for gid, path in sorted(files_by_id.items()):
            if gid not in valid_gids:
                continue

            # Ensure 224x224 curated copy exists for ML training
            cur_path = CURATED_DIR / f"{gid}.png"
            if not cur_path.exists():
                with Image.open(path) as img:
                    img.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS).save(cur_path, format="PNG")

            uri = str(path.resolve())
            digest = _sha256_file(path)
            existing = existing_by_uri.get(uri)

            if existing is None:
                db.add(
                    Asset(
                        galaxy_id=gid,
                        storage_uri=uri,
                        source_url=TNG_URL_TEMPLATE.format(gid=gid),
                        hash=digest,
                        file_format="PNG",
                        processing_status="VALIDATED",
                    )
                )
                new_or_changed += 1
            elif existing.hash != digest or existing.processing_status in ("PENDING", "VALIDATED"):
                existing.hash = digest
                existing.processing_status = "VALIDATED"
                new_or_changed += 1

        db.commit()

    retrained = False
    if new_or_changed > 0 or force:
        train_and_classify(write_db=True)
        retrained = True

    return {
        "scanned_files": len(files_by_id),
        "new_or_changed": new_or_changed,
        "retrained": retrained,
    }


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    if "--fetch" in sys.argv:
        idx = sys.argv.index("--fetch")
        n = int(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else 5
        fetch_new_cutouts(limit=n)

    summary = sync_lake_and_retrain(force=force_flag)
    print(f"Pipeline summary: {summary}")