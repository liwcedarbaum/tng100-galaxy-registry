#!/usr/bin/env python3
"""Creates the Medallion data lake folders (raw, validated, curated) and manifest.json."""

import argparse
import json
from pathlib import Path

import pandas as pd

TNG_URL = (
    "https://www.tng-project.org/api/TNG100-1/snapshots/99/subhalos/{gid}/vis.png"
    "?partType=stars&partField=stellarComp-jwst_f200w-jwst_f115w-jwst_f070w"
    "&size=7&sizeType=rHalfMassStars&nPixels=512%2C512&rasterPx=512"
    "&rotation=face-on&plotStyle=edged_black"
    "&labelZ=False&labelScale=False&labelSim=False&labelHalo=False&colorbars=False"
)


def setup_lake(csv_path: Path, lake_dir: Path) -> None:
    for zone in ("raw", "validated", "curated"):
        (lake_dir / zone).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    manifest = [
        {
            "galaxy_id": int(gid),
            "source_url": TNG_URL.format(gid=int(gid)),
            "status": "PENDING",
            "sha256": None,
        }
        for gid in df["galaxy_id"]
    ]

    manifest_file = lake_dir / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Data lake initialized at {lake_dir.resolve()} ({len(manifest)} galaxies indexed)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Initialize data lake directories and manifest.json.")
    p.add_argument("--csv", type=Path, default=Path("data/tng100_galaxies.csv"))
    p.add_argument("--lake-dir", type=Path, default=Path("./tng100_lake"))
    args = p.parse_args()
    setup_lake(args.csv, args.lake_dir)