#!/usr/bin/env python3
"""
TNGTrading — Part III Catalog & Asset Loader
Loads the 1,000 galaxies from data/tng100_galaxies.csv, seeds initial base
valuations, and registers VALIDATED cutouts from tng100_lake/manifest.json.

Usage:
    python src/db/load_catalog.py
"""

import csv
import json
import math
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

CSV_PATH = Path("data/tng100_galaxies.csv")
LAKE_DIR = Path("tng100_lake")


def compute_base_price(mass: float, radius_kpc: float, metallicity: float, ssfr: float) -> float:
    """Deterministic BasePrice ($50–$500) before class scarcity multiplier."""
    s_mass = max(0.0, min(1.0, (math.log10(mass) - 9.0) / 2.75))
    s_ssfr = math.log1p(ssfr / 1e-10) / math.log1p(10.0)
    s_size = min(radius_kpc / 15.0, 1.0)
    s_metal = min(metallicity / 0.04, 1.0)
    return round(50.0 + 450.0 * (0.45 * s_mass + 0.25 * s_ssfr + 0.15 * s_size + 0.15 * s_metal), 2)


def get_dsn() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise SystemExit("DATABASE_URL not set in .env or environment.")
    return url.replace("postgresql+psycopg2://", "postgresql://", 1)


def load_data() -> None:
    # 1. Read trimmed 5-column CSV into batch tuples
    galaxy_rows, val_rows = [], []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gid = int(r["galaxy_id"])
            mass, met = float(r["stellar_mass_msun"]), float(r["gas_metallicity"])
            rad, ssfr = float(r["half_mass_radius_kpc"]), float(r["ssfr_per_yr"])
            price = compute_base_price(mass, rad, met, ssfr)
            galaxy_rows.append((gid, mass, met, rad, ssfr))
            val_rows.append((gid, price, price, gid))

    # 2. Read VALIDATED image cutouts from Data Lake manifest
    asset_rows = []
    manifest_file = LAKE_DIR / "manifest.json"
    if manifest_file.exists():
        for item in json.loads(manifest_file.read_text(encoding="utf-8")):
            if item.get("status") == "VALIDATED" and item.get("sha256"):
                gid = int(item["galaxy_id"])
                uri = str((LAKE_DIR / "validated" / f"{gid}.png").resolve())
                asset_rows.append((gid, uri, item["source_url"], item["sha256"]))

    # 3. Batch upsert into PostgreSQL & refresh ODS views
    with psycopg2.connect(get_dsn()) as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO galaxy (galaxy_id, class_id, stellar_mass_msun, gas_metallicity, half_mass_radius_kpc, ssfr_per_yr)
            VALUES (%s, 0, %s, %s, %s, %s)
            ON CONFLICT (galaxy_id) DO NOTHING;
            """,
            galaxy_rows,
        )
        cur.executemany(
            """
            INSERT INTO valuation (galaxy_id, class_id, base_price_usd, scarcity_multiplier, price_usd, is_current)
            SELECT %s, 0, %s, 1.000, %s, TRUE
            WHERE NOT EXISTS (SELECT 1 FROM valuation WHERE galaxy_id = %s AND is_current = TRUE);
            """,
            val_rows,
        )
        cur.execute(
            """
            UPDATE galaxy_class
            SET available_count = (SELECT COUNT(*) FROM galaxy WHERE class_id = 0 AND is_sold = FALSE),
                last_computed = NOW()
            WHERE class_id = 0;
            """
        )
        cur.executemany(
            """
            INSERT INTO asset (galaxy_id, storage_uri, source_url, hash, file_format, processing_status)
            VALUES (%s, %s, %s, %s, 'PNG', 'VALIDATED')
            ON CONFLICT (storage_uri) DO UPDATE
            SET hash = EXCLUDED.hash, processing_status = EXCLUDED.processing_status;
            """,
            asset_rows,
        )
        for mv in ("mv_available_catalog", "mv_class_inventory_summary"):
            cur.execute("SELECT to_regclass(%s);", (mv,))
            if cur.fetchone()[0]:
                cur.execute(f"REFRESH MATERIALIZED VIEW {mv};")

    print(f"Loaded {len(galaxy_rows)} galaxies and {len(asset_rows)} validated assets into PostgreSQL.")


if __name__ == "__main__":
    load_dotenv()
    load_data()