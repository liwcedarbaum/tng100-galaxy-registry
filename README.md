# TNG100-1 Galaxy Registry — Database Systems Project (NYU CSCI-GA.2433)

Code, data, and PostgreSQL schema for a digital marketplace selling exclusive ownership deeds to 1,000 galaxies from Snapshot 99 of the **Illustris TNG100-1** simulation.

## Repository Structure

```text
tng100-galaxy-registry/
├── data/
│   └── tng100_galaxies.csv               # 1,000 TNG100-1 Snapshot 99 galaxies
├── sql/
│   └── 01_logical_schema.sql             # Part II PostgreSQL 16 logical schema DDL
├── src/
│   ├── datalake/setup_lake.py            # Initializes raw/validated/curated folders & manifest.json
│   ├── datalake/download_images.py       # Downloads, SHA-256 validates, & resizes TNG100 PNGs
│   ├── db/                               # Part III/IV physical SQL & SQLAlchemy ORM models
│   ├── ml/                               # Part III/IV image classifier & re-training pipeline
│   └── app/                              # Part IV workflow-based application
├── .env.example                          # Template for PostgreSQL & TNG API credentials
├── .gitignore
└── requirements.txt
```

## Quick Start

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your PostgreSQL DATABASE_URL and Illustris TNG_API_KEY
   ```
3. **Initialize the PostgreSQL logical schema:**
   ```bash
   psql "$DATABASE_URL" -f sql/01_logical_schema.sql
   ```
4. **Initialize the data lake and download sample galaxy cutouts:**
   ```bash
   python3 src/datalake/setup_lake.py --csv data/tng100_galaxies.csv
   python3 src/datalake/download_images.py --limit 25
   ```
