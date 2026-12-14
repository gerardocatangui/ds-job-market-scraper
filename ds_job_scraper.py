#!/usr/bin/env python3
"""
Data Science Job Description Scraper & Historical Backfill CLI
==============================================================
1. Live Scraping: Collects full job descriptions across JobStreet (via SEEK),
   Indeed, and LinkedIn using `python-jobspy`.
2. Historical Backfill (2021–2025): Imports Kaggle / Hugging Face / archived
   CSV or JSONL job datasets in memory-safe chunks, auto-maps column names,
   filters to Data Science / ML / AI roles, resolves `year` (including Unix
   ms/s timestamps) and standardized `industry`, and merges them into the same
   SQLite database (`data/ds_jobs.db`).

Installation (Python 3.10+):
    pip install -U python-jobspy pandas

    # For latest SEEK/JobStreet support:
    pip install -U git+https://github.com/speedyapply/JobSpy.git

Example usage:
    # Live scrape (2026–present):
    python ds_job_scraper.py --location "Philippines" --results 40 --hours-old 168

    # Backfill historical CSVs (2021–2025) into the same SQLite DB:
    python ds_job_scraper.py --backfill-csv data/historical/linkedin_2023.csv data/historical/hf_2021.csv --min-year 2021 --export-combined
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import inspect
import json
import logging
import random
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from jobspy import scrape_jobs
except ImportError:
    scrape_jobs = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ds_job_scraper")

import html as html_lib
import requests
from bs4 import BeautifulSoup

SITE_ALIASES = {
    "jobstreet": "seek",
    "seek": "seek",
    "indeed": "indeed",
    "linkedin": "linkedin",
    "glassdoor": "glassdoor",
    "google": "google",
    "kalibrr": "kalibrr",
    "foundit": "foundit",
    "bossjob": "bossjob",
}

CUSTOM_SITES = {"kalibrr", "foundit", "bossjob"}

# Philippines, APAC, and Global/Remote location matchers
PH_LOCATION_RE = re.compile(
    r"\b(philippines|phl|metro\s+manila|ncr|manila|makati|taguig|bgc|bonifacio\s+global\s+city|pasig|ortigas|quezon\s+city|mandaluyong|pasay|alabang|muntinlupa|paranaque|parañaque|las\s+piñas|las\s+pinas|marikina|san\s+juan|caloocan|cebu|davao|iloilo|clark|angeles|pampanga|laguna|santa\s+rosa|cavite|bulacan|cagayan\s+de\s+oro|bacolod|baguio|naga|batangas|rizal|calabarzon|luzon|visayas|mindanao)\b|(?:,\s*ph\b)",
    re.IGNORECASE,
)

APAC_LOCATION_RE = re.compile(
    r"\b(apac|asia[- ]pacific|southeast\s+asia|sea|singapore|sg|malaysia|kuala\s+lumpur|indonesia|jakarta|vietnam|ho\s+chi\s+minh|hanoi|thailand|bangkok|india|bengaluru|bangalore|mumbai|hyderabad|delhi|japan|tokyo|south\s+korea|seoul|taiwan|taipei|hong\s+kong|australia|sydney|melbourne|new\s+zealand|auckland)\b",
    re.IGNORECASE,
)

GLOBAL_REMOTE_RE = re.compile(
    r"\b(global|worldwide|anywhere|remote|work\s+from\s+anywhere|wfa|distributed|international|united\s+states|usa|u\.s\.|uk|united\s+kingdom|london|europe|emea|americas|canada|germany)\b",
    re.IGNORECASE,
)


def is_philippines_location(location: str | None, site: str | None = None) -> bool:
    """Return True if the job location is in the Philippines."""
    if location is not None and not pd.isna(location) and str(location).strip():
        return bool(PH_LOCATION_RE.search(str(location)))
    # Local PH boards default to PH when location is blank
    return str(site or "").strip().lower() in {"jobstreet", "kalibrr", "foundit", "bossjob"}


def classify_region(location: str | None, site: str | None = None, is_remote: object = None) -> str:
    """Classify posting region into Philippines, APAC, Global / Remote, or Other."""
    loc_str = str(location).strip() if location is not None and not pd.isna(location) else ""
    if loc_str and PH_LOCATION_RE.search(loc_str):
        return "Philippines"
    if not loc_str and str(site or "").strip().lower() in {"jobstreet", "kalibrr", "foundit", "bossjob"}:
        return "Philippines"
    if loc_str and APAC_LOCATION_RE.search(loc_str):
        return "APAC"
    if (loc_str and GLOBAL_REMOTE_RE.search(loc_str)) or is_remote in (1, True, "1", "True", "true"):
        return "Global / Remote"
    return "Other"


DEFAULT_QUERIES = [
    # Core Data Science, ML & AI
    "Data Scientist",
    "Senior Data Scientist",
    "Machine Learning Engineer",
    "AI Engineer",
    "MLOps Engineer",
    # Business Intelligence & Analytics
    "Business Intelligence Analyst",
    "Business Intelligence Developer",
    "Data Analyst",
    "Analytics Engineer",
    # Data Strategy & Governance
    "Data Governance",
    "Data Strategy",
    "Head of Data",
    # Innovation & Transformation
    "Innovation Manager",
    "Digital Transformation",
    "AI Transformation",
]

# Default title filter when backfilling broad multi-occupation historical archives
DS_TITLE_FILTER_RE = re.compile(
    r"\b(data\s+scien\w*|machine\s+learning|ml\s+engineer|ai\s+engineer|applied\s+scien\w*|research\s+scien\w*|deep\s+learning|nlp\s+engineer|computer\s+vision|generative\s+ai|llm\s+engineer|mlops|analytics\s+scien\w*|quantitative\s+researcher|decision\s+scien\w*|business\s+intelligence|bi\s+(?:analyst|developer|engineer)|data\s+analyst|analytics\s+engineer|data\s+governance|data\s+strategy|head\s+of\s+data|chief\s+data|digital\s+transformation|ai\s+transformation|innovation)\b",
    re.IGNORECASE,
)

ROLE_CATEGORY_RULES: list[tuple[str, str]] = [
    (
        "Innovation & Transformation",
        r"\b(innovation|transformation|change\s+management|digital\s+strategy|future\s+of\s+work|ventures?)\b",
    ),
    (
        "Data Strategy & Governance",
        r"\b(data\s+governance|data\s+strategy|data\s+steward|data\s+privacy|data\s+management|head\s+of\s+data|chief\s+data|cdo\b|data\s+policy|metadata)\b",
    ),
    (
        "Business Intelligence & Analytics",
        r"\b(business\s+intelligence|\bbi\b|power\s+bi|tableau|looker|data\s+analyst|analytics\s+engineer|reporting\s+analyst|insights\s+analyst|product\s+analyst|marketing\s+analyst)\b",
    ),
    (
        "AI & GenAI",
        r"\b(ai\s+engineer|generative\s+ai|gen\s?ai|llm|large\s+language\s+model|agentic|nlp|computer\s+vision|deep\s+learning|artificial\s+intelligence)\b",
    ),
    (
        "Data Engineering & MLOps",
        r"\b(mlops|ml\s+ops|data\s+engineer|etl|elt|platform\s+engineer|ai\s+infrastructure)\b",
    ),
    (
        "Data Science & ML",
        r"\b(data\s+scien\w*|machine\s+learning|\bml\b|applied\s+scien\w*|research\s+scien\w*|decision\s+scien\w*|quantitative|predictive)\b",
    ),
]


def classify_role_category(
    title: str | None = None,
    search_query: str | None = None,
    description: str | None = None,
) -> str:
    """Classify a posting into a high-level role category."""
    primary = " ".join(
        str(x).strip() for x in (title, search_query) if x and not pd.isna(x)
    ).lower()
    for label, pattern in ROLE_CATEGORY_RULES:
        if re.search(pattern, primary):
            return label

    desc = str(description or "").lower()
    if desc:
        for label, pattern in ROLE_CATEGORY_RULES:
            if re.search(pattern, desc):
                return label

    return "Other Data & Tech"

# Column aliases for auto-mapping Kaggle / Hugging Face historical job datasets
COLUMN_ALIASES: dict[str, list[str]] = {
    "title": ["title", "job_title", "position", "role", "job_name", "name"],
    "description": ["description", "job_description", "job_summary", "full_description", "long_description", "text", "summary"],
    "company": ["company", "company_name", "employer", "advertiser", "organization"],
    "location": ["location", "job_location", "city", "country", "search_country"],
    "site": ["site", "source", "board", "platform"],
    "date_posted": ["date_posted", "posted_date", "listed_time", "original_listed_time", "created_at", "published_at", "date", "first_seen", "posted_at"],
    "year": ["year", "posting_year"],
    "company_industry": ["company_industry", "industry", "sector", "category", "industries"],
    "job_url": ["job_url", "job_link", "url", "job_posting_url", "link"],
    "is_remote": ["is_remote", "remote_allowed", "remote", "work_type"],
    "job_type": ["job_type", "formatted_work_type", "employment_type"],
    "min_amount": ["min_amount", "min_salary", "salary_min"],
    "max_amount": ["max_amount", "max_salary", "salary_max"],
    "currency": ["currency", "salary_currency"],
    "interval": ["interval", "pay_period", "salary_period"],
}

INDUSTRY_RULES: list[tuple[str, str]] = [
    (
        "Banking, Finance & FinTech",
        r"\b(bank|banking|fintech|financial\s+services|insurance|insurtech|lending|microfinance|payments?|credit\s+scoring|wealth\s+management|capital\s+markets|asset\s+management|investment\s+bank|gcash|maya|bdo|bpi|metrobank|unionbank|rcbc|security\s+bank)\b",
    ),
    (
        "BPO, Consulting & Shared Services",
        r"\b(bpo|business\s+process\s+outsourcing|outsourcing|shared\s+services|consulting|consultancy|advisory|professional\s+services|accenture|deloitte|pwc|kpmg|ey\b|ernst\s*&\s*young|mckinsey|bcg|bain|cognizant|infosys|tcs|wipro|capgemini|genpact)\b",
    ),
    (
        "E-Commerce & Retail",
        r"\b(e-?commerce|retail|fmcg|consumer\s+goods|merchandising|marketplace|supermarket|shopping|shopee|lazada|zalora|sm\s+retail|robinsons|unilever|procter\s*&\s*gamble|nestle)\b",
    ),
    (
        "Telecom & Media",
        r"\b(telecom|telecommunications|telco|broadband|wireless|broadcasting|media|entertainment|gaming|streaming|globe\s+telecom|pldt|smart\s+communications|converge)\b",
    ),
    (
        "Energy, Utilities & Manufacturing",
        r"\b(energy|renewable|solar|wind\s+power|power\s+generation|utilities|oil\s*&\s*gas|mining|manufacturing|semiconductor|industrial|automotive|electronics|acen|meralco|aboitiz\s+power|petron|shell)\b",
    ),
    (
        "Healthcare & Pharma",
        r"\b(healthcare|health\s+tech|healthtech|hospital|pharma|pharmaceutical|biotech|clinical|medical|life\s+sciences|diagnostics|telemedicine)\b",
    ),
    (
        "Logistics, Supply Chain & Mobility",
        r"\b(logistics|supply\s+chain|freight|shipping|courier|delivery|warehousing|fleet|mobility|ride-?hailing|transportation|aviation|airline|grab|lalamove|dhl|fedex|maersk)\b",
    ),
    (
        "Real Estate, Hospitality & Travel",
        r"\b(real\s+estate|property|proptech|construction|hospitality|hotel|resort|tourism|travel|ayala\s+land|sm\s+prime|megaworld)\b",
    ),
    (
        "Government, Education & Non-Profit",
        r"\b(government|public\s+sector|university|higher\s+education|edtech|academic|non-?profit|ngo|foundation)\b",
    ),
    (
        "Tech, SaaS & AI",
        r"\b(saas|software|cloud\s+computing|information\s+technology|it\s+services|cybersecurity|internet|tech\s+startup|ai\s+solutions|artificial\s+intelligence|data\s+analytics\s+firm|platform\s+engineering)\b",
    ),
]

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_hash TEXT PRIMARY KEY,
    year INTEGER NOT NULL,
    industry TEXT NOT NULL,
    role_category TEXT NOT NULL DEFAULT 'Data Science & ML',
    region TEXT NOT NULL DEFAULT 'Philippines',
    company_industry_raw TEXT,
    site TEXT NOT NULL,
    search_query TEXT,
    title TEXT,
    company TEXT,
    location TEXT,
    is_remote INTEGER,
    job_type TEXT,
    date_posted TEXT,
    interval TEXT,
    min_amount REAL,
    max_amount REAL,
    currency TEXT,
    job_url TEXT,
    description TEXT,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_year ON jobs(year);
CREATE INDEX IF NOT EXISTS idx_jobs_industry ON jobs(industry);
CREATE INDEX IF NOT EXISTS idx_jobs_site ON jobs(site);
CREATE INDEX IF NOT EXISTS idx_jobs_first_seen ON jobs(first_seen_at);
CREATE INDEX IF NOT EXISTS idx_jobs_date_posted ON jobs(date_posted);
"""


def extract_year(date_val, fallback_year: int) -> int:
    """Resolve a 4-digit year from ISO dates, strings, or Unix s/ms timestamps."""
    if date_val is None or (isinstance(date_val, float) and pd.isna(date_val)):
        return int(fallback_year)
    if pd.isna(date_val):
        return int(fallback_year)

    # Handle numeric Unix timestamps (e.g., Kaggle LinkedIn `listed_time` in ms)
    try:
        num = float(str(date_val).strip())
        if 1990 <= num <= 2100:
            return int(num)
        if num > 1e11:  # milliseconds
            return datetime.fromtimestamp(num / 1000.0, tz=timezone.utc).year
        if num > 1e8:  # seconds
            return datetime.fromtimestamp(num, tz=timezone.utc).year
    except (ValueError, TypeError, OverflowError, OSError):
        pass

    text = str(date_val).strip()
    match = re.search(r"\b(20\d{2})\b", text)
    if match:
        return int(match.group(1))
    return int(fallback_year)


def normalize_date_str(date_val) -> str | None:
    """Convert Unix ms/s timestamps or raw strings into YYYY-MM-DD when possible."""
    if date_val is None or (isinstance(date_val, float) and pd.isna(date_val)):
        return None
    if pd.isna(date_val):
        return None
    try:
        num = float(str(date_val).strip())
        if num > 1e11:
            return datetime.fromtimestamp(num / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
        if num > 1e8:
            return datetime.fromtimestamp(num, tz=timezone.utc).strftime("%Y-%m-%d")
    except (ValueError, TypeError, OverflowError, OSError):
        pass
    return str(date_val).strip() or None


def classify_industry(
    raw_industry: str | None = None,
    company: str | None = None,
    title: str | None = None,
    description: str | None = None,
) -> str:
    primary_blob = " ".join(
        str(x).strip() for x in (raw_industry, company) if x and not pd.isna(x)
    ).lower()
    if primary_blob:
        for label, pattern in INDUSTRY_RULES:
            if re.search(pattern, primary_blob):
                return label

    secondary_blob = " ".join(
        str(x).strip() for x in (title, description) if x and not pd.isna(x)
    ).lower()
    if secondary_blob:
        for label, pattern in INDUSTRY_RULES:
            if re.search(pattern, secondary_blob):
                return label

    if raw_industry and not pd.isna(raw_industry) and str(raw_industry).strip():
        return str(raw_industry).strip()

    return "Other / Unspecified"


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(DB_SCHEMA)

    cols = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    if "year" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN year INTEGER")
        cur_year = datetime.now(timezone.utc).year
        rows = conn.execute("SELECT job_hash, date_posted, first_seen_at FROM jobs").fetchall()
        for job_hash, date_posted, first_seen_at in rows:
            yr = extract_year(date_posted, extract_year(first_seen_at, cur_year))
            conn.execute("UPDATE jobs SET year = ? WHERE job_hash = ?", (yr, job_hash))
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_year ON jobs(year)")

    if "company_industry_raw" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN company_industry_raw TEXT")

    if "industry" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN industry TEXT")
        rows = conn.execute("SELECT job_hash, company, title, description FROM jobs").fetchall()
        for job_hash, company, title, description in rows:
            ind = classify_industry(None, company, title, description)
            conn.execute("UPDATE jobs SET industry = ? WHERE job_hash = ?", (ind, job_hash))
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_industry ON jobs(industry)")

    if "role_category" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN role_category TEXT")
        rows = conn.execute("SELECT job_hash, title, search_query, description FROM jobs").fetchall()
        for job_hash, title, sq, description in rows:
            rc = classify_role_category(title, sq, description)
            conn.execute("UPDATE jobs SET role_category = ? WHERE job_hash = ?", (rc, job_hash))
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_role_category ON jobs(role_category)")

    if "region" not in cols:
        conn.execute("ALTER TABLE jobs ADD COLUMN region TEXT")
        rows = conn.execute("SELECT job_hash, location, site, is_remote FROM jobs").fetchall()
        for job_hash, loc, site, is_remote in rows:
            reg = classify_region(loc, site, is_remote)
            conn.execute("UPDATE jobs SET region = ? WHERE job_hash = ?", (reg, job_hash))
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_region ON jobs(region)")

    conn.commit()
    return conn


def compute_job_hash(row: dict, year: int) -> str:
    url = str(row.get("job_url") or "").strip().lower()
    title = str(row.get("title") or "").strip().lower()
    company = str(row.get("company") or "").strip().lower()
    location = str(row.get("location") or "").strip().lower()

    if title and company:
        key = f"{year}|{title}|{company}|{location}"
    else:
        key = f"{year}|{url or f'{title}|{location}'}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _clean_value(val):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if pd.isna(val):
        return None
    return val


def upsert_jobs(
    conn: sqlite3.Connection,
    df: pd.DataFrame,
    search_query: str,
    year_override: int | None = None,
) -> tuple[int, int]:
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat(timespec="seconds")
    default_year = year_override if year_override is not None else now_utc.year
    inserted = 0
    updated = 0

    sql_insert = """
    INSERT INTO jobs (
        job_hash, year, industry, role_category, region, company_industry_raw, site, search_query,
        title, company, location, is_remote, job_type, date_posted, interval,
        min_amount, max_amount, currency, job_url, description,
        first_seen_at, last_seen_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(job_hash) DO UPDATE SET
        last_seen_at = excluded.last_seen_at,
        year = COALESCE(excluded.year, jobs.year),
        industry = CASE
            WHEN jobs.industry IS NULL OR jobs.industry = 'Other / Unspecified'
            THEN excluded.industry
            ELSE jobs.industry
        END,
        role_category = COALESCE(NULLIF(excluded.role_category, ''), jobs.role_category),
        region = COALESCE(NULLIF(excluded.region, ''), jobs.region),
        company_industry_raw = COALESCE(NULLIF(excluded.company_industry_raw, ''), jobs.company_industry_raw),
        description = COALESCE(NULLIF(excluded.description, ''), jobs.description),
        min_amount = COALESCE(excluded.min_amount, jobs.min_amount),
        max_amount = COALESCE(excluded.max_amount, jobs.max_amount),
        currency = COALESCE(excluded.currency, jobs.currency)
    """

    cur = conn.cursor()
    for record in df.to_dict(orient="records"):
        date_posted = normalize_date_str(record.get("date_posted"))

        if year_override is not None:
            year = int(year_override)
        elif _clean_value(record.get("year")) is not None:
            year = extract_year(record.get("year"), default_year)
        else:
            year = extract_year(date_posted, default_year)

        raw_ind = _clean_value(record.get("company_industry"))
        title = _clean_value(record.get("title"))
        company = _clean_value(record.get("company"))
        description = _clean_value(record.get("description"))
        location = _clean_value(record.get("location"))
        site_val = str(_clean_value(record.get("site")) or "historical").lower()
        industry = _clean_value(record.get("industry")) or classify_industry(
            raw_ind, company, title, description
        )
        role_category = _clean_value(record.get("role_category")) or classify_role_category(
            title, search_query, description
        )

        job_hash = compute_job_hash(record, year=year)
        exists = cur.execute(
            "SELECT 1 FROM jobs WHERE job_hash = ?", (job_hash,)
        ).fetchone()

        raw_remote = _clean_value(record.get("is_remote"))
        if isinstance(raw_remote, str):
            is_remote = 1 if raw_remote.strip().lower() in {"1", "true", "yes", "remote"} else 0
        elif raw_remote is not None:
            is_remote = int(bool(raw_remote))
        else:
            is_remote = None

        region = _clean_value(record.get("region")) or classify_region(
            location, site_val, is_remote
        )

        min_amt = _clean_value(record.get("min_amount"))
        max_amt = _clean_value(record.get("max_amount"))
        try:
            min_f = float(min_amt) if min_amt is not None else None
        except (ValueError, TypeError):
            min_f = None
        try:
            max_f = float(max_amt) if max_amt is not None else None
        except (ValueError, TypeError):
            max_f = None

        cur.execute(
            sql_insert,
            (
                job_hash,
                year,
                industry,
                role_category,
                region,
                str(raw_ind) if raw_ind is not None else None,
                site_val,
                search_query,
                title,
                company,
                location,
                is_remote,
                _clean_value(record.get("job_type")),
                date_posted,
                _clean_value(record.get("interval")),
                min_f,
                max_f,
                _clean_value(record.get("currency")),
                _clean_value(record.get("job_url")),
                description,
                now_iso,
                now_iso,
            ),
        )
        if exists:
            updated += 1
        else:
            inserted += 1

    conn.commit()
    return inserted, updated


def _normalize_historical_chunk(
    chunk: pd.DataFrame,
    default_source: str,
    fallback_year: int,
    min_year: int,
    filter_ds_only: bool,
    ph_only: bool = True,
) -> pd.DataFrame:
    """Map heterogeneous Kaggle/HuggingFace columns into the canonical scraper schema."""
    lower_map = {c.lower().strip(): c for c in chunk.columns}
    mapped = pd.DataFrame(index=chunk.index)

    for canonical, aliases in COLUMN_ALIASES.items():
        found = next((lower_map[a] for a in aliases if a in lower_map), None)
        if found is not None:
            mapped[canonical] = chunk[found]

    if "title" not in mapped.columns:
        return pd.DataFrame()

    if filter_ds_only:
        mask = mapped["title"].fillna("").astype(str).apply(lambda t: bool(DS_TITLE_FILTER_RE.search(t)))
        mapped = mapped[mask].copy()
        if mapped.empty:
            return mapped

    if "site" not in mapped.columns:
        mapped["site"] = default_source
    else:
        mapped["site"] = mapped["site"].fillna(default_source).astype(str).str.lower()

    if "year" in mapped.columns:
        mapped["year"] = mapped["year"].apply(lambda y: extract_year(y, fallback_year))
    elif "date_posted" in mapped.columns:
        mapped["year"] = mapped["date_posted"].apply(lambda d: extract_year(d, fallback_year))
    else:
        mapped["year"] = fallback_year

    mapped = mapped[mapped["year"] >= int(min_year)].copy()
    if mapped.empty:
        return mapped

    if ph_only:
        loc_series = mapped["location"] if "location" in mapped.columns else pd.Series([None] * len(mapped), index=mapped.index)
        site_series = mapped["site"] if "site" in mapped.columns else pd.Series([default_source] * len(mapped), index=mapped.index)
        ph_mask = [is_philippines_location(loc, st) for loc, st in zip(loc_series, site_series)]
        mapped = mapped[ph_mask].copy()
        if mapped.empty:
            return mapped

    if "date_posted" in mapped.columns:
        mapped["date_posted"] = mapped["date_posted"].apply(normalize_date_str)

    mapped["industry"] = mapped.apply(
        lambda r: classify_industry(
            r.get("company_industry"),
            r.get("company"),
            r.get("title"),
            r.get("description"),
        ),
        axis=1,
    )
    return mapped


def backfill_historical_files(
    files: Iterable[Path],
    db_path: Path,
    default_source: str = "historical_archive",
    year_override: int | None = None,
    min_year: int = 2021,
    filter_ds_only: bool = True,
    ph_only: bool = True,
    chunksize: int = 5000,
) -> tuple[int, int]:
    """Ingest one or more historical CSV or JSONL files (2021–2025) into SQLite."""
    conn = init_db(db_path)
    total_ins = 0
    total_upd = 0
    fallback_year = year_override if year_override is not None else datetime.now(timezone.utc).year

    for file_path in files:
        file_path = Path(file_path)
        if not file_path.exists():
            logger.error("Backfill file not found: %s", file_path)
            continue

        suffix = file_path.suffix.lower()
        logger.info("Backfilling %s (min_year=%d, ds_only=%s)...", file_path.name, min_year, filter_ds_only)

        if suffix in {".jsonl", ".ndjson"}:
            reader = pd.read_json(file_path, lines=True, chunksize=chunksize)
        elif suffix == ".csv":
            reader = pd.read_csv(file_path, chunksize=chunksize, low_memory=False)
        else:
            logger.warning("Skipping unsupported backfill format '%s' (%s).", suffix, file_path.name)
            continue

        file_ins = 0
        file_upd = 0
        for chunk in reader:
            norm = _normalize_historical_chunk(
                chunk,
                default_source=default_source,
                fallback_year=fallback_year,
                min_year=min_year,
                filter_ds_only=filter_ds_only,
                ph_only=ph_only,
            )
            if norm.empty:
                continue
            ins, upd = upsert_jobs(
                conn,
                norm,
                search_query=f"backfill:{file_path.name}",
                year_override=year_override,
            )
            file_ins += ins
            file_upd += upd

        total_ins += file_ins
        total_upd += file_upd
        logger.info("Finished %s: %d new, %d updated.", file_path.name, file_ins, file_upd)

    conn.close()
    logger.info("Backfill complete: %d new, %d updated in %s", total_ins, total_upd, db_path)
    return total_ins, total_upd


def export_combined_csv(db_path: Path, export_dir: Path, min_year: int | None = None) -> Path:
    """Export the full deduplicated SQLite database to a single CSV and offline JS bundle for the dashboard."""
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM jobs"
    params: tuple = ()
    if min_year is not None:
        query += " WHERE year >= ?"
        params = (int(min_year),)
    query += " ORDER BY year DESC, date_posted DESC"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    export_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")
    out_csv = export_dir / f"ds_jobs_combined_{stamp}.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    logger.info("Exported %d combined rows to %s", len(df), out_csv)

    js_cols = [
        ("year", "year"),
        ("date_posted", "date_posted"),
        ("industry", "industry"),
        ("company_industry_raw", "company_industry"),
        ("site", "site"),
        ("role_category", "role_category"),
        ("region", "region"),
        ("title", "title"),
        ("company", "company"),
        ("location", "location"),
        ("is_remote", "is_remote"),
        ("min_amount", "min_amount"),
        ("max_amount", "max_amount"),
        ("currency", "currency"),
        ("interval", "interval"),
        ("description", "description"),
    ]
    records: list[dict[str, object]] = []
    for row in df.to_dict(orient="records"):
        rec: dict[str, object] = {}
        for src_col, dst_col in js_cols:
            val = row.get(src_col)
            if val is None or pd.isna(val):
                rec[dst_col] = None
            elif src_col in {"year", "is_remote"}:
                rec[dst_col] = int(val)
            elif src_col in {"min_amount", "max_amount"}:
                rec[dst_col] = float(val)
            else:
                rec[dst_col] = str(val)
        records.append(rec)

    def _safe_js_json(obj: object) -> str:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    out_js = export_dir / "ds_jobs_combined_latest.js"
    meta = {"filename": out_csv.name, "count": len(df)}
    js_payload = (
        f"window.DS_JOBS_PRELOADED={_safe_js_json(records)};\n"
        f"window.DS_JOBS_PRELOADED_META={_safe_js_json(meta)};\n"
    )
    out_js.write_text(js_payload, encoding="utf-8")
    logger.info("Exported offline JS bundle (%d rows) to %s", len(df), out_js)

    dashboard_path = Path(__file__).resolve().parent / "ds_job_market_dashboard.html"
    if dashboard_path.exists():
        dash_html = dashboard_path.read_text(encoding="utf-8")
        embed_pattern = re.compile(
            r'<script\s+id="embeddedJobsGz"\s+type="text/plain"\s+data-filename="[^"]*">[^<]*</script>'
        )
        if embed_pattern.search(dash_html):
            raw_json_bytes = json.dumps(
                records, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            gz_b64 = base64.b64encode(gzip.compress(raw_json_bytes, compresslevel=9)).decode("ascii")
            replacement = (
                f'<script id="embeddedJobsGz" type="text/plain" data-filename="{out_csv.name}">'
                f"{gz_b64}</script>"
            )
            dash_html = embed_pattern.sub(lambda _: replacement, dash_html, count=1)
            dashboard_path.write_text(dash_html, encoding="utf-8")
            logger.info(
                "Embedded gzipped snapshot (%d rows, %.1f KB) into %s",
                len(df),
                len(gz_b64) / 1024,
                dashboard_path.name,
            )
    return out_csv


def _html_to_text(raw: str | None) -> str:
    if not raw:
        return ""
    text = html_lib.unescape(str(raw))
    if "<" in text and ">" in text:
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text("\n", strip=True)
    return text.strip()


_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}


def scrape_kalibrr(
    query: str,
    location: str = "Philippines",
    results_wanted: int = 40,
    hours_old: int = 168,
) -> pd.DataFrame:
    """Scrape Kalibrr's public job board JSON API."""
    rows: list[dict] = []
    offset = 0
    limit = min(50, max(10, results_wanted))
    cutoff = datetime.now(timezone.utc) - pd.Timedelta(hours=hours_old) if hours_old else None

    while len(rows) < results_wanted:
        params = {
            "text": query,
            "limit": limit,
            "offset": offset,
        }
        resp = requests.get(
            "https://www.kalibrr.com/api/job_board/search",
            params=params,
            headers={**_HTTP_HEADERS, "Accept": "application/json"},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        jobs = payload.get("jobs") or []
        if not jobs:
            break

        for job in jobs:
            date_raw = job.get("activation_date") or job.get("created_at")
            if cutoff and date_raw:
                dt = pd.to_datetime(date_raw, errors="coerce", utc=True)
                if pd.notna(dt) and dt < cutoff:
                    continue

            gloc = job.get("google_location") or {}
            addr = gloc.get("address_components") or {}
            loc_parts = [
                addr.get("city"),
                addr.get("region"),
                addr.get("country"),
            ]
            loc_str = ", ".join(str(p).strip() for p in loc_parts if p and str(p).strip())

            comp_info = job.get("company_info") or {}
            comp_slug = comp_info.get("code") or (job.get("company") or {}).get("code") or "company"
            job_id = job.get("id")
            slug = job.get("slug") or "job"
            job_url = f"https://www.kalibrr.com/c/{comp_slug}/jobs/{job_id}/{slug}" if job_id else None

            desc_parts = [_html_to_text(job.get("description")), _html_to_text(job.get("qualifications"))]
            description = "\n\n".join(p for p in desc_parts if p)

            is_wfh = bool(job.get("is_work_from_home"))
            is_hybrid = bool(job.get("is_hybrid"))
            if is_hybrid and "hybrid" not in description.lower():
                description = f"Work arrangement: Hybrid.\n\n{description}".strip()

            rows.append(
                {
                    "site": "kalibrr",
                    "title": job.get("name"),
                    "company": job.get("company_name"),
                    "company_industry": comp_info.get("industry"),
                    "location": loc_str or location,
                    "is_remote": is_wfh,
                    "job_type": job.get("tenure"),
                    "date_posted": date_raw,
                    "interval": job.get("salary_interval"),
                    "min_amount": job.get("base_salary"),
                    "max_amount": job.get("maximum_salary"),
                    "currency": job.get("salary_currency"),
                    "job_url": job_url,
                    "description": description,
                }
            )
            if len(rows) >= results_wanted:
                break

        offset += len(jobs)
        if len(jobs) < limit:
            break

    return pd.DataFrame(rows)


def scrape_foundit(
    query: str,
    location: str = "Philippines",
    results_wanted: int = 40,
    hours_old: int = 168,
) -> pd.DataFrame:
    """Scrape Foundit PH (foundit.com.ph) middleware JSON search API."""
    rows: list[dict] = []
    limit = min(50, max(10, results_wanted))
    start = 0
    cutoff = datetime.now(timezone.utc) - pd.Timedelta(hours=hours_old) if hours_old else None
    headers = {
        **_HTTP_HEADERS,
        "Accept": "application/json, text/plain, */*",
        "Content-Type": "application/json",
        "Origin": "https://www.foundit.com.ph",
        "Referer": "https://www.foundit.com.ph/",
    }

    while len(rows) < results_wanted:
        params = {
            "query": query,
            "limit": limit,
            "start": start,
        }
        if location and location.lower() not in {"global", "remote", "apac"}:
            params["locations"] = location

        resp = requests.get(
            "https://www.foundit.com.ph/middleware/jobsearch",
            params=params,
            headers=headers,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        data = (payload.get("jobSearchResponse") or {}).get("data") or []
        if not data:
            break

        for job in data:
            created_ms = job.get("createdAt") or job.get("updatedAt")
            if cutoff and created_ms:
                try:
                    dt = datetime.fromtimestamp(float(created_ms) / 1000.0, tz=timezone.utc)
                    if dt < cutoff:
                        continue
                except (ValueError, TypeError, OSError):
                    pass

            min_sal = (job.get("minimumSalary") or {}).get("absoluteMonthlyValue") or (job.get("minimumSalary") or {}).get("absoluteValue")
            max_sal = (job.get("maximumSalary") or {}).get("absoluteMonthlyValue") or (job.get("maximumSalary") or {}).get("absoluteValue")
            currency = (job.get("minimumSalary") or {}).get("currency") or job.get("currencyCode")
            if min_sal == 0:
                min_sal = None
            if max_sal == 0:
                max_sal = None

            industries = job.get("industries") or []
            raw_ind = ", ".join(str(i) for i in industries if i and str(i).lower() != "other") or None

            skills = job.get("skills") or []
            funcs = job.get("functions") or []
            desc_chunks = []
            if skills:
                desc_chunks.append("Skills: " + ", ".join(str(s) for s in skills))
            if funcs:
                desc_chunks.append("Functions: " + ", ".join(str(f) for f in funcs))
            if raw_ind:
                desc_chunks.append("Industry: " + raw_ind)

            jd_path = job.get("jdUrl")
            job_url = f"https://www.foundit.com.ph{jd_path}" if jd_path and str(jd_path).startswith("/") else (job.get("redirectUrl") or jd_path)

            job_types = job.get("jobTypes") or job.get("employmentTypes") or []
            rows.append(
                {
                    "site": "foundit",
                    "title": job.get("title"),
                    "company": job.get("companyName"),
                    "company_industry": raw_ind,
                    "location": job.get("locations") or location,
                    "is_remote": bool(job.get("workFromHome")),
                    "job_type": ", ".join(str(t) for t in job_types) if job_types else None,
                    "date_posted": created_ms,
                    "interval": "monthly" if (min_sal or max_sal) else None,
                    "min_amount": min_sal,
                    "max_amount": max_sal,
                    "currency": currency,
                    "job_url": job_url,
                    "description": "\n".join(desc_chunks),
                }
            )
            if len(rows) >= results_wanted:
                break

        start += len(data)
        if len(data) < limit:
            break

    return pd.DataFrame(rows)


def scrape_bossjob(
    query: str,
    location: str = "Philippines",
    results_wanted: int = 40,
    hours_old: int = 168,
) -> pd.DataFrame:
    """Scrape Bossjob PH public job listings when accessible without anti-bot challenge."""
    url = "https://bossjob.ph/en-us/jobs-hiring"
    resp = requests.get(
        url,
        params={"query": query, "location": location},
        headers=_HTTP_HEADERS,
        timeout=20,
    )
    if resp.status_code in {403, 429, 503}:
        logger.warning(
            "Bossjob returned HTTP %d (anti-bot/rate-limit gate); skipping Bossjob for '%s'.",
            resp.status_code,
            query,
        )
        return pd.DataFrame()
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    rows: list[dict] = []
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            import json as _json
            data = _json.loads(script.text)
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict) or item.get("@type") != "JobPosting":
                continue
            org = item.get("hiringOrganization") or {}
            loc_obj = (item.get("jobLocation") or {}).get("address") or {}
            loc_str = ", ".join(
                str(x) for x in (loc_obj.get("addressLocality"), loc_obj.get("addressRegion"), loc_obj.get("addressCountry")) if x
            )
            rows.append(
                {
                    "site": "bossjob",
                    "title": item.get("title"),
                    "company": org.get("name") if isinstance(org, dict) else None,
                    "location": loc_str or location,
                    "is_remote": item.get("jobLocationType") == "TELECOMMUTE",
                    "job_type": item.get("employmentType"),
                    "date_posted": item.get("datePosted"),
                    "job_url": item.get("url"),
                    "description": _html_to_text(item.get("description")),
                }
            )
            if len(rows) >= results_wanted:
                break
    return pd.DataFrame(rows)


def build_scrape_kwargs(
    site: str,
    query: str,
    location: str,
    country: str,
    results_wanted: int,
    hours_old: int,
    proxies: list[str] | None,
) -> dict:
    sig_params = set(inspect.signature(scrape_jobs).parameters.keys())
    kwargs = {
        "site_name": [site],
        "search_term": query,
        "location": location,
        "results_wanted": results_wanted,
        "hours_old": hours_old,
        "country_indeed": country,
    }
    if site == "google" and "google_search_term" in sig_params:
        kwargs["google_search_term"] = f"{query} jobs in {location}"
    if "fetch_description" in sig_params:
        kwargs["fetch_description"] = True
    elif "linkedin_fetch_description" in sig_params and site == "linkedin":
        kwargs["linkedin_fetch_description"] = True
    if proxies:
        kwargs["proxies"] = proxies
    return kwargs


def run_scrape(
    sites: Iterable[str],
    queries: Iterable[str],
    location: str = "Philippines",
    country: str = "Philippines",
    results_wanted: int = 40,
    hours_old: int = 168,
    db_path: Path = Path("data/ds_jobs.db"),
    export_dir: Path = Path("data/snapshots"),
    year: int | None = None,
    ph_only: bool = False,
    region_scope: str = "ph_apac_global",
    proxies: list[str] | None = None,
    min_delay: float = 2.0,
    max_delay: float = 5.0,
) -> pd.DataFrame:
    if ph_only:
        region_scope = "ph_only"

    conn = init_db(db_path)
    all_frames: list[pd.DataFrame] = []
    total_inserted = 0
    total_updated = 0
    default_year = year if year is not None else datetime.now(timezone.utc).year

    normalized_sites = []
    for s in sites:
        mapped = SITE_ALIASES.get(s.lower().strip())
        if not mapped:
            logger.warning("Skipping unsupported site '%s'. Supported: %s", s, list(SITE_ALIASES))
            continue
        if mapped not in normalized_sites:
            normalized_sites.append(mapped)

    if any(s not in CUSTOM_SITES for s in normalized_sites) and scrape_jobs is None:
        raise SystemExit(
            "Missing dependency 'python-jobspy'. Install it with:\n"
            "  pip install -U git+https://github.com/speedyapply/JobSpy.git pandas"
        )

    queries_list = list(queries)
    for q_idx, query in enumerate(queries_list):
        for s_idx, site in enumerate(normalized_sites):
            label = "jobstreet (seek)" if site == "seek" else site
            logger.info("Scraping %-17s | query='%s' | location='%s'", label, query, location)

            try:
                if site == "kalibrr":
                    df = scrape_kalibrr(query=query, location=location, results_wanted=results_wanted, hours_old=hours_old)
                elif site == "foundit":
                    df = scrape_foundit(query=query, location=location, results_wanted=results_wanted, hours_old=hours_old)
                elif site == "bossjob":
                    df = scrape_bossjob(query=query, location=location, results_wanted=results_wanted, hours_old=hours_old)
                else:
                    kwargs = build_scrape_kwargs(
                        site=site,
                        query=query,
                        location=location,
                        country=country,
                        results_wanted=results_wanted,
                        hours_old=hours_old,
                        proxies=proxies,
                    )
                    df = scrape_jobs(**kwargs)
            except Exception as exc:
                logger.error("Failed scraping %s for '%s': %s", label, query, exc)
                continue

            if df is None or df.empty:
                logger.info("No results returned from %s for '%s'.", label, query)
            else:
                if site == "seek" and country.lower() in {"philippines", "singapore", "malaysia", "indonesia"}:
                    df["site"] = "jobstreet"

                df["region"] = df.apply(
                    lambda r: classify_region(r.get("location"), r.get("site"), r.get("is_remote")),
                    axis=1,
                )

                if region_scope == "ph_only":
                    before_n = len(df)
                    df = df[df["region"] == "Philippines"].copy()
                    dropped = before_n - len(df)
                    if dropped:
                        logger.info("Filtered out %d non-Philippines rows from %s.", dropped, label)
                    if df.empty:
                        continue
                elif region_scope == "ph_apac_global":
                    before_n = len(df)
                    df = df[df["region"].isin({"Philippines", "APAC", "Global / Remote"})].copy()
                    dropped = before_n - len(df)
                    if dropped:
                        logger.info("Filtered out %d out-of-scope ('Other') rows from %s.", dropped, label)
                    if df.empty:
                        continue

                df["search_query"] = query

                if year is not None:
                    df["year"] = int(year)
                elif "date_posted" in df.columns:
                    df["year"] = df["date_posted"].apply(lambda d: extract_year(d, default_year))
                else:
                    df["year"] = default_year

                df["industry"] = df.apply(
                    lambda r: classify_industry(
                        r.get("company_industry"),
                        r.get("company"),
                        r.get("title"),
                        r.get("description"),
                    ),
                    axis=1,
                )
                df["role_category"] = df.apply(
                    lambda r: classify_role_category(
                        r.get("title"),
                        query,
                        r.get("description"),
                    ),
                    axis=1,
                )

                ins, upd = upsert_jobs(conn, df, search_query=query, year_override=year)
                total_inserted += ins
                total_updated += upd
                all_frames.append(df)
                logger.info(
                    "Stored %d rows from %s (%d new, %d updated).",
                    len(df),
                    label,
                    ins,
                    upd,
                )

            is_last = (q_idx == len(queries_list) - 1) and (s_idx == len(normalized_sites) - 1)
            if not is_last:
                sleep_s = random.uniform(min_delay, max_delay)
                logger.debug("Sleeping %.1fs before next request...", sleep_s)
                time.sleep(sleep_s)

    conn.close()

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = export_dir / f"ds_jobs_{stamp}.csv"
        combined.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(
            "Run complete: %d new, %d updated in %s | CSV snapshot: %s",
            total_inserted,
            total_updated,
            db_path,
            csv_path,
        )
        return combined

    logger.warning("Run complete with 0 jobs collected.")
    return pd.DataFrame()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape DS/BI/Strategy/Innovation job descriptions or backfill historical archives (2021–present)."
    )
    parser.add_argument(
        "--backfill-csv",
        nargs="+",
        type=Path,
        default=None,
        help="One or more historical CSV/JSONL files (Kaggle/Hugging Face) to normalize and merge into SQLite.",
    )
    parser.add_argument(
        "--backfill-source",
        default="historical_archive",
        help="Default source label for backfilled rows lacking a `site` column (e.g., 'linkedin', 'kaggle').",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=2021,
        help="Minimum posting year to keep when backfilling or exporting combined CSV (default: 2021).",
    )
    parser.add_argument(
        "--no-ds-filter",
        action="store_true",
        help="Disable automatic Data Science/ML/AI/BI/Strategy title filtering during historical backfill.",
    )
    parser.add_argument(
        "--allow-non-ph",
        action="store_true",
        help="Disable the Philippines-only filter (equivalent to --region-scope all).",
    )
    parser.add_argument(
        "--region-scope",
        choices=["ph_apac_global", "ph_only", "all"],
        default="ph_apac_global",
        help="Geographic filter scope (default: ph_apac_global).",
    )
    parser.add_argument(
        "--export-combined",
        action="store_true",
        help="Export the full combined SQLite DB (2021–present) to a single CSV for the dashboard.",
    )
    parser.add_argument(
        "--sites",
        nargs="+",
        default=["jobstreet", "indeed", "linkedin", "kalibrr", "foundit", "glassdoor", "google", "bossjob"],
        help="Job boards to scrape (default: jobstreet indeed linkedin kalibrr foundit glassdoor google bossjob).",
    )
    parser.add_argument(
        "--queries",
        nargs="+",
        default=DEFAULT_QUERIES,
        help="Search queries to run.",
    )
    parser.add_argument(
        "--location",
        default="Philippines",
        help="City, region, or country filter (default: 'Philippines').",
    )
    parser.add_argument(
        "--country",
        default="Philippines",
        help="Country code/name for Indeed and SEEK/JobStreet (default: 'Philippines').",
    )
    parser.add_argument(
        "--results",
        type=int,
        default=40,
        help="Target results per site per query (default: 40; keep modest for LinkedIn).",
    )
    parser.add_argument(
        "--hours-old",
        type=int,
        default=168,
        help="Maximum posting age in hours (default: 168 = 7 days).",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional explicit 4-digit year tag override.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/ds_jobs.db"),
        help="Path to SQLite database (default: data/ds_jobs.db).",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory for timestamped CSV exports (default: data/snapshots).",
    )
    parser.add_argument(
        "--proxies",
        nargs="+",
        default=None,
        help="Optional proxy list, e.g. 'user:pass@host:port'.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    scope = "all" if args.allow_non_ph else args.region_scope
    if args.backfill_csv:
        backfill_historical_files(
            files=args.backfill_csv,
            db_path=args.db,
            default_source=args.backfill_source,
            year_override=args.year,
            min_year=args.min_year,
            filter_ds_only=not args.no_ds_filter,
            ph_only=(scope == "ph_only"),
        )
    else:
        run_scrape(
            sites=args.sites,
            queries=args.queries,
            location=args.location,
            country=args.country,
            results_wanted=args.results,
            hours_old=args.hours_old,
            db_path=args.db,
            export_dir=args.export_dir,
            year=args.year,
            ph_only=(scope == "ph_only"),
            region_scope=scope,
            proxies=args.proxies,
        )

    if args.export_combined:
        export_combined_csv(db_path=args.db, export_dir=args.export_dir, min_year=args.min_year)
