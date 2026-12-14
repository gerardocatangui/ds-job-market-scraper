# Data Science, BI, Strategy & Innovation Job Market Scraper & Analyzer

End-to-end pipeline to scrape job descriptions across **JobStreet (SEEK)**, **Indeed**, **LinkedIn**, **Kalibrr**, **Foundit PH**, **Glassdoor**, **Google Jobs**, and **Bossjob**, persist deduplicated records in SQLite, and analyze technical skill demand, **common workstreams by seniority**, **role categories**, and **regions** (Philippines, APAC, Global / Remote).

## Project Files

- **`DS_Job_Market_Scraper_and_Analyzer.ipynb`** — Google Colab notebook that mounts Google Drive, runs scrapes, generates reports, and plots the **Workstream × Seniority** heatmap and **Top 15 Skills** chart.
- **`ds_job_scraper.py`** — Multi-board CLI scraper (`python-jobspy` + custom Kalibrr, Foundit PH, and Bossjob scrapers) with SQLite deduplication (`data/ds_jobs.db`), `role_category` & `region` tagging, and timestamped CSV exports (`data/snapshots/`).
- **`ds_trend_analyzer.py`** — Analyzer that isolates the "Responsibilities / What You'll Do" section of each JD, builds the **Workstream × Seniority** matrix, ranks skills, summarizes salaries/work setups/regions/role categories, and exports an optional JSONL batch for LLM theme clustering.

## Role Categories Covered

- **Data Science & ML**: Data Scientist, Senior Data Scientist, Machine Learning Engineer
- **AI & GenAI**: AI Engineer, GenAI / LLM Engineer
- **Data Engineering & MLOps**: MLOps Engineer, Data Engineer
- **Business Intelligence & Analytics**: Business Intelligence Analyst/Developer, Data Analyst, Analytics Engineer
- **Data Strategy & Governance**: Data Governance, Data Strategy, Head of Data
- **Innovation & Transformation**: Innovation Manager, Digital Transformation, AI Transformation

## Quick Start (Google Colab)

1. Open **`DS_Job_Market_Scraper_and_Analyzer.ipynb`** in Google Colab.
2. Run **Section 1** to mount Google Drive and point to `MyDrive/Tech & Projects/DS Job Market Scraper`.
3. Run **Section 2–5** to install dependencies, scrape fresh postings, generate the Markdown & CSV reports in `reports/`, and save visualizations.

## Quick Start (Local Python 3.10+)

```sh
pip install -U git+https://github.com/speedyapply/JobSpy.git pandas requests beautifulsoup4 matplotlib seaborn
python ds_job_scraper.py --location "Philippines" --region-scope ph_apac_global --results 40 --hours-old 168
python ds_trend_analyzer.py --db data/ds_jobs.db --days 30 --export-llm-batch
```

### Filter Analysis by Role Category or Region

```sh
python ds_trend_analyzer.py --db data/ds_jobs.db --role-category "Business Intelligence & Analytics" --region "Philippines"
```
