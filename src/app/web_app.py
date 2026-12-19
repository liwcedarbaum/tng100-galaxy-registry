#!/usr/bin/env python3
"""
TNGTrading — Part IV End-to-End Flask + SQLAlchemy ORM Storefront
Customer-facing web application cleanly separated from backend ML pipelines:
  1. Storefront Catalog (reads from ODS mv_available_catalog with filters,
     prefix ID search, live scarcity prices, and Data Lake cutout images)
  2. Atomic Deed Checkout (SQLAlchemy transaction + SELECT FOR UPDATE row lock
     + live scarcity re-pricing & materialized view refresh)
  3. Orders & Price History (eager-loaded with joinedload to eliminate N+1 queries)

Usage:
    python src/app/web_app.py
    Open http://127.0.0.1:5000
"""

import math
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
    OrderItem,
    SessionLocal,
    Valuation,
)

app = Flask(__name__, template_folder="templates")
app.secret_key = "tngtrading-local-dev-key"

VALIDATED_DIR = ROOT_DIR / "tng100_lake" / "validated"
CURATED_DIR = ROOT_DIR / "tng100_lake" / "curated"


def recompute_scarcity_and_valuations(cur) -> int:
    """Recomputes class scarcity multipliers, appends new valuations, and refreshes ODS views."""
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
        if cid == 0 or n_avail_total <= 0:
            mult = 1.000
        else:
            raw = 1.0 + 0.35 * math.log(n_avail_total / (int(n_avail) + 5.0))
            mult = round(max(1.000, min(2.500, raw)), 3)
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
    if tab not in ("catalog", "orders"):
        tab = "catalog"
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

    return render_template(
        "index.html",
        tab=tab,
        class_summary=class_summary,
        catalog=catalog,
        orders=orders,
        history_gid=history_gid,
        history_rows=history_rows,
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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)