#!/usr/bin/env python3
"""Downloads, validates (SHA-256), and resizes TNG100-1 galaxy PNGs from manifest.json."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import requests
from dotenv import load_dotenv
from PIL import Image


def download_images(lake_dir: Path, limit: int = 25) -> None:
    api_key = os.getenv("TNG_API_KEY", "").strip()
    if not api_key or api_key == "your_tng_api_key_here":
        raise SystemExit("Set TNG_API_KEY in .env or your shell before running.")

    manifest_file = lake_dir / "manifest.json"
    if not manifest_file.exists():
        raise SystemExit(f"Manifest not found at {manifest_file}. Run setup_lake.py first.")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    pending = [item for item in manifest if item["status"] == "PENDING"][:limit]

    for idx, item in enumerate(pending, start=1):
        gid = item["galaxy_id"]
        raw_file = lake_dir / "raw" / f"{gid}.png"
        val_file = lake_dir / "validated" / f"{gid}.png"
        cur_file = lake_dir / "curated" / f"{gid}.png"

        try:
            resp = requests.get(item["source_url"], headers={"api-key": api_key}, timeout=30)
            resp.raise_for_status()
            raw_file.write_bytes(resp.content)

            with Image.open(raw_file) as img:
                img.verify()
            shutil.copy2(raw_file, val_file)
            with Image.open(val_file) as img:
                img.convert("RGB").resize((224, 224)).save(cur_file)

            item["sha256"] = hashlib.sha256(val_file.read_bytes()).hexdigest()
            item["status"] = "VALIDATED"
            print(f"[{idx}/{len(pending)}] Validated galaxy {gid}")
        except Exception as err:
            item["status"] = "FAILED"
            print(f"[{idx}/{len(pending)}] Failed galaxy {gid}: {err}")

    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated {manifest_file.resolve()}")


if __name__ == "__main__":
    load_dotenv()
    p = argparse.ArgumentParser(description="Download pending TNG100-1 galaxy cutouts.")
    p.add_argument("--lake-dir", type=Path, default=Path("./tng100_lake"))
    p.add_argument("--limit", type=int, default=25, help="Number of pending galaxies to fetch")
    args = p.parse_args()
    download_images(args.lake_dir, args.limit)
