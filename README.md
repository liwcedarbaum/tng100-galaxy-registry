# TNGTrading — TNG100-1 Galaxy Registry

NYU Courant `CSCI-GA.2433-001` (Database Systems) 4-part end-to-end project by **Louis Cedarbaum (`lc6425`)**.

TNGTrading is a hybrid structured + unstructured database application selling single-ownership digital deeds to simulated galaxies from **Illustris TNG100-1 Snapshot 99**, combining **PostgreSQL 19**, a local **Data Lake** (parity with Azure ADLS Gen2), an unsupervised **ResNet-18 + PCA + Gaussian Mixture Model (GMM)** classifier, and a **Flask + SQLAlchemy 2.0 ORM** storefront.

## Repository Structure

```text
tng100-galaxy-registry/
├── data/
│   └── tng100_galaxies.csv             # 1,000 TNG100-1 Snapshot 99 galaxies (5 active physical columns)
├── sql/
│   ├── 01_logical_schema.sql           # Part II: 7-table normalized schema, constraints & partial unique index
│   └── 02_physical_optimizations.sql   # Part III: Partial/covering/composite B-tree indexes, ODS views & CLUSTER
├── src/
│   ├── db/
│   │   └── load_catalog.py             # Loads CSV catalog, computes BasePrice, hashes & registers Data Lake PNGs
│   ├── ml/
│   │   ├── train_classifier.py         # ResNet-18 -> 8D PCA -> GMM (k in {3,4}), Hungarian alignment & promotion gate
│   │   └── visualize_clusters.py       # Generates PCA scatter plot and cluster exemplar grid
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── auto_retrain.py             # Part IV: SHA-256 Data Lake watcher, API --fetch N & seamless ML re-training
│   └── app/
│       ├── __init__.py
│       ├── models.py                   # Part IV: SQLAlchemy 2.0 ORM models & connection pool
│       ├── web_app.py                  # Part IV: Customer Flask storefront (decoupled from PyTorch)
│       └── templates/
│           └── index.html              # Storefront Catalog & Orders/Valuation History UI
├── models/
│   ├── galaxy_cluster_model.joblib     # Serialized StandardScaler + PCA + aligned GMM artifact
│   └── training_metrics.json           # Silhouette scores, PCA explained variance & class counts
└── README.md
```

*(Note: Local `tng100_lake/` image cutouts and `.env` credentials are excluded via `.gitignore`.)*

## Tech Stack
- **Database:** PostgreSQL 19 (`tng100_registry`, parity with Azure Database for PostgreSQL Flexible Server)
- **ORM & Web App:** Flask + SQLAlchemy 2.0 (`psycopg2`, `pool_pre_ping=True`, `joinedload`, `SELECT ... FOR UPDATE`)
- **ML & Image Pipeline:** PyTorch / TorchVision (pretrained ResNet-18), scikit-learn (PCA + diagonal GMM), SciPy (`linear_sum_assignment` Hungarian alignment), Pillow

## Quickstart

```bash
# 1. Initialize schema & physical optimizations in PostgreSQL 19
psql -U postgres -d tng100_registry -f sql/01_logical_schema.sql
psql -U postgres -d tng100_registry -f sql/02_physical_optimizations.sql

# 2. Load catalog & initial valuations
python src/db/load_catalog.py

# 3. Train/align GMM classifier & sync scarcity prices
python src/ml/train_classifier.py --write-db

# 4. Run automated Data Lake watcher / fetch new cutouts & re-train
python src/pipeline/auto_retrain.py --fetch 5

# 5. Launch customer storefront (http://127.0.0.1:5000)
python src/app/web_app.py
```
