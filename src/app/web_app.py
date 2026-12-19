#!/usr/bin/env python3
"""
TNGTrading — Part IV End-to-End Flask + SQLAlchemy ORM Web Application
Provides:
  1. Storefront Catalog (reads from ODS mv_available_catalog with filters & live prices)
  2. Atomic Deed Checkout (SQLAlchemy transaction + SELECT FOR UPDATE single-ownership lock
     + live scarcity re-pricing & materialized view refresh)
  3. Order Receipts & Append-Only Valuation History (eager-loaded with joinedload to avoid N+1)
  4. Data Lake & ML Pipeline Console (upload new PNG cutout or trigger incremental re-training)

Usage:
    python src/app/web_app.py
    Open http://127.0.0.1:5000
"""

import json
import secrets
import sys
from decimal import Decimal
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, send_file, url_for
from sqlalchemy import select, text
from sqlalchemy.orm import joinedload

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.app.models import (
    Customer,
    CustomerOrder,
    Galaxy,
    GalaxyClass,
    OrderItem,
    SessionLocal,
    Valuation,
)
from src.ml.train_classifier import recompute_scarcity_and_valuations
from src.pipeline.auto_retrain import CURATED_DIR, VALIDATED_DIR, ingest_cutout_bytes, sync_lake_and_retrain

app = Flask(__name__, template_folder="templates")
app.secret_key = "tngtrading-local-dev-key"

METRICS_PATH = ROOT_DIR / "models" / "training_metrics.json"


def _load_metrics() -> dict:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


@app.route("/cutout/<int:galaxy_id>.png")
def serve_cutout(galaxy_id: int):
    """Serves the galaxy PNG directly from the local Data Lake."""
    for folder in (VALIDATED_DIR, CURATED_DIR):
        p = folder / f"{galaxy_id}.png"
        if p.exists():
            return send_file(p, mimetype="image/png")
    return ("", 404)


@app.route("/")
def index():
    tab = request.args.get("tab", "catalog")
    class_filter = request.args.get("class_id", "")
    imaged_only = request.args.get("imaged") == "1"
    sort_by = request.args.get("sort", "price_desc")
    search_gid = request.args.get("gid", "").strip()
    history_gid = request.args.get("history_gid", "").strip()

    sort_sql = {
        "price_desc": "price_usd DESC",
        "price_asc": "price_usd ASC",
        "mass_desc": "stellar_mass_msun DESC",
        "gid_asc": "galaxy_id ASC",
    }.get(sort_by, "price_usd DESC")

    with SessionLocal() as db:
        # 1. ODS Summary from materialized view (1 fast query)
        class_summary = db.execute(
            text("SELECT * FROM mv_class_inventory_summary ORDER BY class_id;")
        ).mappings().all()

        # 2. Storefront catalog from mv_available_catalog
        clauses = ["1=1"]
        params = {}
        if class_filter.isdigit():
            clauses.append("class_id = :cid")
            params["cid"] = int(class_filter)
        if imaged_only:
            clauses.append("preview_image_uri IS NOT NULL")
        if search_gid.isdigit():
                clauses.append("CAST(galaxy_id AS TEXT) LIKE :gid_prefix")
                params["gid_prefix"] = f"{search_gid}%"

        catalog_sql = f"""
            SELECT galaxy_id, class_id, class_name, stellar_mass_msun,
                   gas_metallicity, half_mass_radius_kpc, ssfr_per_yr,
                   class_confidence, base_price_usd, scarcity_multiplier,
                   price_usd, preview_image_uri
            FROM mv_available_catalog
            WHERE {' AND '.join(clauses)}
            ORDER BY {sort_sql}
            LIMIT 48;
        """
        catalog = db.execute(text(catalog_sql), params).mappings().all()

        # 3. Orders (ORM eager loading with joinedload prevents N+1 queries)
        orders = db.scalars(
            select(CustomerOrder)
            .options(
                joinedload(CustomerOrder.customer),
                joinedload(CustomerOrder.items).joinedload(OrderItem.galaxy).joinedload(Galaxy.galaxy_class),
            )
            .order_by(CustomerOrder.ordered_at.desc())
            .limit(25)
        ).unique().all()

        # 4. Optional Valuation History lookup for a specific galaxy
        history_rows = []
        if history_gid.isdigit():
            history_rows = db.scalars(
                select(Valuation)
                .options(joinedload(Valuation.galaxy_class))
                .where(Valuation.galaxy_id == int(history_gid))
                .order_by(Valuation.calculated_at.desc())
            ).all()

        # 5. Unimaged galaxies dropdown sample for the Upload Cutout demo form
        unimaged_sample = db.execute(
            text(
                """
                SELECT galaxy_id FROM mv_available_catalog
                WHERE preview_image_uri IS NULL
                ORDER BY galaxy_id ASC LIMIT 25;
                """
            )
        ).scalars().all()

    return render_template(
        "index.html",
        tab=tab,
        class_summary=class_summary,
        catalog=catalog,
        orders=orders,
        history_gid=history_gid,
        history_rows=history_rows,
        unimaged_sample=unimaged_sample,
        metrics=_load_metrics(),
        filters={
            "class_id": class_filter,
            "imaged": imaged_only,
            "sort": sort_by,
            "gid": search_gid,
        },
    )


@app.route("/purchase", methods=["POST"])
def purchase():
    """Atomic checkout with row-level lock (SELECT FOR UPDATE) + live scarcity re-pricing."""
    gid = int(request.form["galaxy_id"])
    full_name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip().lower()

    if not full_name or not email:
        flash("Please provide both your name and email address.", "error")
        return redirect(url_for("index", tab="catalog"))

    with SessionLocal() as db:
        try:
            # Lock the galaxy row so two buyers can never purchase the same galaxy
            galaxy = db.scalar(
                select(Galaxy).where(Galaxy.galaxy_id == gid).with_for_update()
            )
            if galaxy is None or galaxy.is_sold:
                flash(f"Galaxy #{gid} is no longer available.", "error")
                return redirect(url_for("index", tab="catalog"))

            current_val = db.scalar(
                select(Valuation).where(Valuation.galaxy_id == gid, Valuation.is_current.is_(True))
            )
            if current_val is None:
                flash(f"No active valuation found for Galaxy #{gid}.", "error")
                return redirect(url_for("index", tab="catalog"))

            customer = db.scalar(select(Customer).where(Customer.email == email))
            if customer is None:
                customer = Customer(full_name=full_name, email=email)
                db.add(customer)
                db.flush()

            price = Decimal(current_val.price_usd)
            order = CustomerOrder(customer_id=customer.customer_id, total_amount=price)
            db.add(order)
            db.flush()

            cert_code = f"TNG-99-{gid}-{secrets.token_hex(4).upper()}"
            db.add(
                OrderItem(
                    order_id=order.order_id,
                    galaxy_id=gid,
                    certification_code=cert_code,
                    price_usd=price,
                )
            )
            galaxy.is_sold = True
            db.flush()

            # Recompute class scarcity multipliers, append re-valuations & refresh ODS views
            raw_conn = db.connection().connection
            with raw_conn.cursor() as cur:
                revalued = recompute_scarcity_and_valuations(cur)

            db.commit()
            flash(
                f"Purchased Galaxy #{gid} for ${price:.2f}! Deed {cert_code} issued; "
                f"{revalued} remaining galaxies dynamically re-priced.",
                "success",
            )
        except Exception as exc:
            db.rollback()
            flash(f"Checkout failed: {exc}", "error")

    return redirect(url_for("index", tab="orders"))


@app.route("/pipeline/retrain", methods=["POST"])
def trigger_retrain():
    """Runs the automated Data Lake watcher + ML re-training pipeline."""
    force = request.form.get("force") == "1"
    try:
        result = sync_lake_and_retrain(force=force)
        if result["retrained"]:
            flash(
                f"Pipeline complete: scanned {result['scanned_files']} PNGs "
                f"({result['new_or_changed']} new/changed), re-trained GMM & refreshed PostgreSQL.",
                "success",
            )
        else:
            flash(
                f"Scanned {result['scanned_files']} PNGs — no new or modified files detected. "
                "Check 'Force re-train' to re-fit anyway.",
                "info",
            )
    except Exception as exc:
        flash(f"Pipeline error: {exc}", "error")
    return redirect(url_for("index", tab="pipeline"))


@app.route("/pipeline/upload", methods=["POST"])
def upload_cutout():
    """Uploads a new galaxy PNG into the Data Lake, registers it via ORM, and re-trains."""
    gid_raw = request.form.get("galaxy_id", "").strip()
    file_obj = request.files.get("image_file")
    if not gid_raw.isdigit() or not file_obj or not file_obj.filename:
        flash("Select a valid Galaxy ID and PNG file to upload.", "error")
        return redirect(url_for("index", tab="pipeline"))

    try:
        gid = int(gid_raw)
        ingest_cutout_bytes(gid, file_obj.read(), source_url=f"local-upload://{file_obj.filename}")
        sync_lake_and_retrain(force=True)
        flash(
            f"Ingested cutout for Galaxy #{gid}, updated ASSET hash, re-trained GMM, and refreshed prices.",
            "success",
        )
    except Exception as exc:
        flash(f"Upload failed: {exc}", "error")
    return redirect(url_for("index", tab="pipeline"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)