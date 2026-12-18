-- ============================================================================
-- TNGTrading — Part III Physical Optimizations (PostgreSQL 19)
-- Run AFTER sql/01_logical_schema.sql
-- ============================================================================

BEGIN;

-- 1. INDEXES (each tied to a specific storefront, ML, or order access pattern)

-- Why: Storefront browsing filters unsold galaxies by class and stellar mass.
CREATE INDEX IF NOT EXISTS idx_galaxy_available_class_mass
    ON galaxy (class_id, stellar_mass_msun DESC)
    WHERE is_sold = FALSE;

-- Why: DIKW governance audits find low-confidence (< 0.70) or stale-model rows.
CREATE INDEX IF NOT EXISTS idx_galaxy_ml_version_conf
    ON galaxy (ml_model_version, class_confidence);

-- Why: Newest-first valuation history per galaxy; also serves as CLUSTER key.
CREATE INDEX IF NOT EXISTS idx_valuation_galaxy_calc_desc
    ON valuation (galaxy_id, calculated_at DESC);

-- Why: Index-Only Scan for active list prices without reading heap pages.
CREATE INDEX IF NOT EXISTS idx_valuation_current_covering
    ON valuation (galaxy_id)
    INCLUDE (class_id, base_price_usd, scarcity_multiplier, price_usd)
    WHERE is_current = TRUE;

-- Why: ML pipeline & Part IV watcher poll PENDING / VALIDATED image assets.
CREATE INDEX IF NOT EXISTS idx_asset_status_galaxy
    ON asset (processing_status, galaxy_id);

-- Why: Customer order history (newest first) & receipt line-item joins.
CREATE INDEX IF NOT EXISTS idx_customer_order_cust_date
    ON customer_order (customer_id, ordered_at DESC);

CREATE INDEX IF NOT EXISTS idx_order_item_order_id
    ON order_item (order_id);

-- 2. SELECTIVE MATERIALIZATION (ODS / Storefront Read Views)

-- Why: Pre-joins unsold galaxies, class, active price, and latest image URI.
CREATE MATERIALIZED VIEW IF NOT EXISTS mv_available_catalog AS
SELECT
    g.galaxy_id, g.class_id, gc.class_name,
    g.stellar_mass_msun, g.gas_metallicity, g.half_mass_radius_kpc, g.ssfr_per_yr,
    g.class_confidence, v.base_price_usd, v.scarcity_multiplier, v.price_usd,
    a.storage_uri AS preview_image_uri
FROM galaxy g
JOIN galaxy_class gc ON gc.class_id = g.class_id
JOIN valuation v     ON v.galaxy_id = g.galaxy_id AND v.is_current = TRUE
LEFT JOIN LATERAL (
    SELECT storage_uri FROM asset
    WHERE asset.galaxy_id = g.galaxy_id
      AND processing_status IN ('VALIDATED', 'CLASSIFIED')
    ORDER BY ingested_at DESC LIMIT 1
) a ON TRUE
WHERE g.is_sold = FALSE;

CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_available_catalog_galaxy_id
    ON mv_available_catalog (galaxy_id); -- Enables REFRESH CONCURRENTLY

CREATE INDEX IF NOT EXISTS idx_mv_available_catalog_price
    ON mv_available_catalog (class_id, price_usd);

-- Why: Pre-aggregates per-class inventory counts & average prices for ODS reporting.
CREATE MATERIALIZED VIEW IF NOT EXISTS mv_class_inventory_summary AS
SELECT
    gc.class_id, gc.class_name,
    COUNT(g.galaxy_id)                                  AS total_galaxies,
    COUNT(g.galaxy_id) FILTER (WHERE g.is_sold = FALSE) AS available_galaxies,
    COUNT(g.galaxy_id) FILTER (WHERE g.is_sold = TRUE)  AS sold_galaxies,
    gc.scarcity_multiplier,
    ROUND(AVG(v.price_usd), 2)                          AS avg_current_price_usd
FROM galaxy_class gc
LEFT JOIN galaxy g    ON g.class_id = gc.class_id
LEFT JOIN valuation v ON v.galaxy_id = g.galaxy_id AND v.is_current = TRUE
GROUP BY gc.class_id, gc.class_name, gc.scarcity_multiplier;

CREATE UNIQUE INDEX IF NOT EXISTS uq_mv_class_inventory_summary_class_id
    ON mv_class_inventory_summary (class_id); -- Enables REFRESH CONCURRENTLY

COMMIT;

-- 3. PHYSICAL CLUSTERING & PLANNER STATISTICS (run outside transaction)
CLUSTER valuation USING idx_valuation_galaxy_calc_desc;
ANALYZE;