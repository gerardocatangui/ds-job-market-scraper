#!/usr/bin/env python3
"""
Data Science Job Market Trend & Workstream-by-Seniority Analyzer
================================================================
Reads scraped job postings from SQLite (created by `ds_job_scraper.py`) or a CSV
export, extracts:
  1. Technical skills & tool demand (overall and year-over-year)
  2. Common Data Science workstreams required by seniority tier
     (isolating the "Responsibilities / What You'll Do" section when present)
  3. Year-over-Year (YoY) shifts in workstreams and skills using the `year` tag
  4. Industry breakdown & top workstreams by industry using the `industry` tag
  5. Seniority & work-arrangement (Remote / Hybrid / On-site) distributions
  6. Top hiring companies & disclosed salary ranges
  7. Optional JSONL export of responsibility sections for LLM-based discovery

Example usage:
    python ds_trend_analyzer.py
    python ds_trend_analyzer.py --db data/ds_jobs.db --days 30
    python ds_trend_analyzer.py --csv data/snapshots/ds_jobs_20261212.csv --export-llm-batch
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


SKILL_TAXONOMY: dict[str, list[tuple[str, str]]] = {
    "Languages": [
        ("Python", r"\bpython\b"),
        ("SQL", r"\bsql\b|\bpostgresql\b|\bmysql\b|\bt-sql\b|\bpl/sql\b"),
        ("R", r"(?<![a-zA-Z0-9_])r(?:\s+programming|\s+studio|\b)(?=\s*[,/;)\.]|\s+(?:and|or|programming|language|shiny|tidyverse))"),
        ("Scala", r"\bscala\b"),
        ("Java", r"\bjava\b"),
        ("C++", r"(?<![a-zA-Z0-9_])c\+\+(?![a-zA-Z0-9_])"),
        ("Bash / Shell", r"\bbash\b|\bshell\s+script"),
    ],
    "ML & Statistical Modeling": [
        ("Scikit-learn", r"\bscikit-?learn\b|\bsklearn\b"),
        ("PyTorch", r"\bpytorch\b"),
        ("TensorFlow / Keras", r"\btensorflow\b|\bkeras\b"),
        ("XGBoost / LightGBM", r"\bxgboost\b|\blightgbm\b|\bcatboost\b"),
        ("NLP", r"\bnlp\b|\bnatural\s+language\s+processing\b"),
        ("Computer Vision", r"\bcomputer\s+vision\b|\bopencv\b|\byolo\b"),
        ("Time Series / Forecasting", r"\btime\s+series\b|\bforecasting\b|\barima\b|\bprophet\b"),
        ("A/B Testing / Experimentation", r"\ba/b\s+test|\bexperimentation\b|\bcausal\s+inference\b"),
    ],
    "GenAI & LLMs": [
        ("LLMs / Generative AI", r"\bllms?\b|\blarge\s+language\s+models?\b|\bgen\s?ai\b|\bgenerative\s+ai\b"),
        ("RAG", r"\brag\b|\bretrieval[- ]augmented\b"),
        ("LangChain / LlamaIndex", r"\blangchain\b|\blanggraph\b|\bllamaindex\b"),
        ("Hugging Face", r"\bhugging\s?face\b|\btransformers\b"),
        ("AI Agents", r"\bai\s+agents?\b|\bagentic\b|\bmulti[- ]agent\b"),
        ("Vector Databases", r"\bvector\s+db\b|\bvector\s+database|\bpinecone\b|\bweaviate\b|\bchroma\b|\bpgvector\b|\bqdrant\b|\bfais+s\b"),
        ("Fine-Tuning / Prompt Eng.", r"\bfine[- ]tuning\b|\blora\b|\bprompt\s+engineering\b"),
    ],
    "Data Engineering & Warehouses": [
        ("Spark / PySpark", r"\bspark\b|\bpyspark\b"),
        ("Databricks", r"\bdatabricks\b"),
        ("Snowflake", r"\bsnowflake\b"),
        ("BigQuery", r"\bbigquery\b"),
        ("dbt", r"\bdbt\b"),
        ("Airflow", r"\bairflow\b"),
        ("Kafka", r"\bkafka\b"),
        ("ETL / Data Pipelines", r"\betl\b|\belt\b|\bdata\s+pipeline"),
    ],
    "Cloud & MLOps": [
        ("AWS", r"\baws\b|\bamazon\s+web\s+services\b|\bsagemaker\b"),
        ("Azure", r"\bazure\b|\bazure\s+ml\b|\bazure\s+ai\b"),
        ("GCP", r"\bgcp\b|\bgoogle\s+cloud\b|\bvertex\s+ai\b"),
        ("Docker", r"\bdocker\b"),
        ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
        ("MLOps / MLflow", r"\bmlops\b|\bmlflow\b|\bkubeflow\b|\bweights\s*&\s*biases\b"),
        ("Git / CI-CD", r"\bgit\b|\bgithub\b|\bgitlab\b|\bci/cd\b"),
        ("FastAPI / APIs", r"\bfastapi\b|\bflask\b|\brest\s+api"),
    ],
    "BI & Visualization": [
        ("Power BI", r"\bpower\s?bi\b"),
        ("Tableau", r"\btableau\b"),
        ("Looker", r"\blooker\b"),
        ("Excel", r"\bexcel\b"),
    ],
}

WORKSTREAM_TAXONOMY: list[tuple[str, str]] = [
    (
        "EDA, Reporting & BI",
        r"\b(?:exploratory\s+data\s+analysis|eda\b|dashboards?|kpis?|ad[- ]?hoc\s+analys\w*|data\s+visuali[sz]ation|reporting|business\s+intelligence|data\s+cleaning|data\s+wrangling|data\s+preprocessing)",
    ),
    (
        "Data Pipelines & Engineering",
        r"\b(?:data\s+pipelines?|etl\b|elt\b|data\s+ingestion|feature\s+stores?|data\s+warehous\w*|data\s+lakes?|data\s+quality|data\s+modeling|orchestrat\w*|batch\s+processing|streaming\s+data)",
    ),
    (
        "Experimentation & Causal Analysis",
        r"\b(?:a/b\s+test\w*|ab\s+test\w*|experimentation|hypothesis\s+test\w*|causal\s+inference|statistical\s+analys\w*|uplift\s+model\w*|experimental\s+design|quasi[- ]experiment\w*|power\s+analysis)",
    ),
    (
        "Predictive Modeling & Classical ML",
        r"\b(?:predictive\s+model\w*|machine\s+learning\s+model\w*|feature\s+engineering|classification|regression|clustering|segmentation|forecasting|time\s+series|churn|credit\s+scoring|fraud\s+detection|recommendation\s+systems?|recommenders?|hyperparameter|model\s+training|model\s+validation)",
    ),
    (
        "Deep Learning, NLP & Vision",
        r"\b(?:deep\s+learning|neural\s+networks?|nlp\b|natural\s+language\s+processing|computer\s+vision|image\s+recognition|object\s+detection|text\s+mining|sentiment\s+analysis|speech\s+recognition)",
    ),
    (
        "GenAI, LLMs & Agentic AI",
        r"\b(?:generative\s+ai|gen\s?ai\b|llms?\b|large\s+language\s+models?|rag\b|retrieval[- ]augmented|prompt\s+engineering|fine[- ]tuning|agentic|ai\s+agents?|llm\s+eval\w*|guardrails?|embeddings?)",
    ),
    (
        "MLOps & Production Deployment",
        r"\b(?:mlops\b|productioni[sz]\w*|deploy\w*\s+(?:predictive\s+|ml\s+|machine\s+learning\s+)?models?|model\s+deployment|model\s+serving|model\s+monitoring|data\s+drift|model\s+drift|ci/cd|scalable\s+ml|inference\s+pipelines?|real[- ]time\s+scoring|containeri[sz]\w*|api\s+integration)",
    ),
    (
        "Business Strategy & Stakeholder Partnering",
        r"\b(?:stakeholders?|business\s+problems?|business\s+impact|business\s+cases?|roi\b|product\s+roadmaps?|ml\s+roadmaps?|ai\s+strategy|cross[- ]functional|executive\s+presentations?|storytelling|translate\s+business|decision[- ]making)",
    ),
    (
        "Leadership, Mentorship & Governance",
        r"\b(?:mentor\w*|coaching|code\s+reviews?|design\s+reviews?|technical\s+leadership|lead\s+a\s+team|manage\s+a\s+team|people\s+management|hiring|best\s+practices|ai\s+governance|model\s+risk|responsible\s+ai|ethical\s+ai|architecture\s+standards)",
    ),
    (
        "Data Strategy, Governance & Transformation",
        r"\b(?:data\s+governance|data\s+strategy|data\s+quality|data\s+stewardship|metadata|data\s+catalog|digital\s+transformation|ai\s+transformation|innovation|change\s+management|operating\s+model|enterprise\s+data|data\s+literacy)",
    ),
]

INDUSTRY_RULES: list[tuple[str, str]] = [
    ("Banking, Finance & FinTech", r"\b(bank|banking|fintech|financial\s+services|insurance|insurtech|lending|payments?|credit\s+scoring|wealth\s+management|capital\s+markets|gcash|maya|bdo|bpi|metrobank)\b"),
    ("BPO, Consulting & Shared Services", r"\b(bpo|outsourcing|shared\s+services|consulting|advisory|accenture|deloitte|pwc|kpmg|ey\b|mckinsey|bcg|bain)\b"),
    ("E-Commerce & Retail", r"\b(e-?commerce|retail|fmcg|consumer\s+goods|marketplace|shopee|lazada|sm\s+retail|robinsons)\b"),
    ("Telecom & Media", r"\b(telecom|telecommunications|telco|broadband|media|entertainment|gaming|globe\s+telecom|pldt|smart\s+communications)\b"),
    ("Energy, Utilities & Manufacturing", r"\b(energy|renewable|solar|wind\s+power|utilities|oil\s*&\s*gas|manufacturing|semiconductor|industrial|acen|meralco)\b"),
    ("Healthcare & Pharma", r"\b(healthcare|healthtech|hospital|pharma|biotech|clinical|medical|life\s+sciences)\b"),
    ("Logistics, Supply Chain & Mobility", r"\b(logistics|supply\s+chain|freight|shipping|delivery|mobility|ride-?hailing|aviation|grab)\b"),
    ("Real Estate, Hospitality & Travel", r"\b(real\s+estate|property|proptech|hospitality|hotel|tourism|travel|ayala\s+land)\b"),
    ("Government, Education & Non-Profit", r"\b(government|public\s+sector|university|edtech|non-?profit|ngo)\b"),
    ("Tech, SaaS & AI", r"\b(saas|software|cloud\s+computing|information\s+technology|cybersecurity|ai\s+solutions|artificial\s+intelligence)\b"),
]

ROLE_CATEGORY_RULES: list[tuple[str, str]] = [
    ("Innovation & Transformation", r"\b(innovation|transformation|change\s+management|digital\s+strategy|future\s+of\s+work|ventures?)\b"),
    ("Data Strategy & Governance", r"\b(data\s+governance|data\s+strategy|data\s+steward|data\s+privacy|data\s+management|head\s+of\s+data|chief\s+data|cdo\b|data\s+policy|metadata)\b"),
    ("Business Intelligence & Analytics", r"\b(business\s+intelligence|\bbi\b|power\s+bi|tableau|looker|data\s+analyst|analytics\s+engineer|reporting\s+analyst|insights\s+analyst|product\s+analyst|marketing\s+analyst)\b"),
    ("AI & GenAI", r"\b(ai\s+engineer|generative\s+ai|gen\s?ai|llm|large\s+language\s+model|agentic|nlp|computer\s+vision|deep\s+learning|artificial\s+intelligence)\b"),
    ("Data Engineering & MLOps", r"\b(mlops|ml\s+ops|data\s+engineer|etl|elt|platform\s+engineer|ai\s+infrastructure)\b"),
    ("Data Science & ML", r"\b(data\s+scien\w*|machine\s+learning|\bml\b|applied\s+scien\w*|research\s+scien\w*|decision\s+scien\w*|quantitative|predictive)\b"),
]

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

SENIORITY_ORDER = [
    "Junior / Entry / Intern",
    "Mid-Level / Unspecified",
    "Senior",
    "Lead / Staff / Principal",
    "Manager / Head / Director",
]

SENIORITY_RULES: list[tuple[str, str]] = [
    ("Manager / Head / Director", r"\b(manager|head\s+of|director|vp|vice\s+president|chief)\b"),
    ("Lead / Staff / Principal", r"\b(lead|staff|principal|architect)\b"),
    ("Senior", r"\b(senior|sr\.?)\b"),
    ("Junior / Entry / Intern", r"\b(junior|jr\.?|entry[- ]level|intern|internship|associate|fresh\s+grad)\b"),
]

RESP_START_RE = re.compile(
    r"(?im)^\s*(?:#+\s*)?(?:key\s+|core\s+|primary\s+|job\s+|role\s+)?(?:responsibilities|duties|what\s+you(?:'ll|\s+will)\s+do|in\s+this\s+role|the\s+role|your\s+impact)\s*:?\s*$"
)
RESP_STOP_RE = re.compile(
    r"(?im)^\s*(?:#+\s*)?(?:qualifications|requirements|what\s+you(?:'ll|\s+will)\s+bring|about\s+you|who\s+you\s+are|skills\s+and\s+experience|benefits|perks|about\s+us|our\s+company|equal\s+opportunity)\s*:?\s*$"
)


def resolve_year_series(df: pd.DataFrame) -> pd.Series:
    fallback = datetime.now(timezone.utc).year

    def _pick(row) -> int:
        for col in ("year", "date_posted", "first_seen_at"):
            val = row.get(col)
            if val is not None and not pd.isna(val):
                m = re.search(r"\b(20\d{2})\b", str(val))
                if m:
                    return int(m.group(1))
        return fallback

    return df.apply(_pick, axis=1).astype(int)


def resolve_industry_series(df: pd.DataFrame) -> pd.Series:
    def _pick(row) -> str:
        existing = row.get("industry")
        if existing is not None and not pd.isna(existing) and str(existing).strip():
            return str(existing).strip()
        primary = " ".join(
            str(row.get(c) or "") for c in ("company_industry", "company_industry_raw", "company")
        ).lower()
        for label, pat in INDUSTRY_RULES:
            if re.search(pat, primary):
                return label
        secondary = " ".join(str(row.get(c) or "") for c in ("title", "description")).lower()
        for label, pat in INDUSTRY_RULES:
            if re.search(pat, secondary):
                return label
        return "Other / Unspecified"

    return df.apply(_pick, axis=1)


def resolve_role_category_series(df: pd.DataFrame) -> pd.Series:
    def _pick(row) -> str:
        existing = row.get("role_category")
        if existing is not None and not pd.isna(existing) and str(existing).strip():
            return str(existing).strip()
        primary = " ".join(str(row.get(c) or "") for c in ("title", "search_query")).lower()
        for label, pat in ROLE_CATEGORY_RULES:
            if re.search(pat, primary):
                return label
        desc = str(row.get("description") or "").lower()
        for label, pat in ROLE_CATEGORY_RULES:
            if re.search(pat, desc):
                return label
        return "Other Data & Tech"

    return df.apply(_pick, axis=1)


def resolve_region_series(df: pd.DataFrame) -> pd.Series:
    def _pick(row) -> str:
        existing = row.get("region")
        if existing is not None and not pd.isna(existing) and str(existing).strip():
            return str(existing).strip()
        loc = str(row.get("location") or "").strip()
        site = str(row.get("site") or "").strip().lower()
        if loc and PH_LOCATION_RE.search(loc):
            return "Philippines"
        if not loc and site in {"jobstreet", "kalibrr", "foundit", "bossjob"}:
            return "Philippines"
        if loc and APAC_LOCATION_RE.search(loc):
            return "APAC"
        if (loc and GLOBAL_REMOTE_RE.search(loc)) or row.get("is_remote") in (1, True, "1", "True", "true"):
            return "Global / Remote"
        return "Other"

    return df.apply(_pick, axis=1)


def load_jobs(
    db_path: Path | None,
    csv_path: Path | None,
    days: int | None,
    role_category: str | None = None,
    region: str | None = None,
) -> pd.DataFrame:
    if csv_path is not None:
        df = pd.read_csv(csv_path)
    elif db_path is not None and db_path.exists():
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query("SELECT * FROM jobs", conn)
        conn.close()
    else:
        raise SystemExit(
            f"No input found. Run ds_job_scraper.py first or pass --csv <path>. "
            f"(Checked DB: {db_path})"
        )

    if df.empty:
        raise SystemExit("Dataset is empty — nothing to analyze.")

    if days is not None and "first_seen_at" in df.columns:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        parsed = pd.to_datetime(df["first_seen_at"], errors="coerce", utc=True)
        df = df[parsed >= cutoff].copy()

    df["year"] = resolve_year_series(df)
    df["industry"] = resolve_industry_series(df)
    df["role_category"] = resolve_role_category_series(df)
    df["region"] = resolve_region_series(df)

    if role_category:
        df = df[df["role_category"].str.lower() == role_category.strip().lower()].copy()
    if region:
        df = df[df["region"].str.lower() == region.strip().lower()].copy()

    if df.empty:
        raise SystemExit("Dataset is empty after applying filters.")

    return df


def classify_seniority(title: str) -> str:
    text = str(title or "").lower()
    for label, pattern in SENIORITY_RULES:
        if re.search(pattern, text):
            return label
    return "Mid-Level / Unspecified"


def classify_work_setup(row: pd.Series) -> str:
    is_remote = row.get("is_remote")
    if is_remote in (1, True, "1", "True", "true"):
        return "Remote"

    blob = " ".join(
        str(row.get(col) or "") for col in ("title", "location", "description")
    ).lower()

    if re.search(r"\bhybrid\b", blob):
        return "Hybrid"
    if re.search(r"\b(remote|work\s+from\s+home|wfh)\b", blob):
        return "Remote"
    if re.search(r"\b(on[- ]?site|onsite|in[- ]office)\b", blob):
        return "On-site"
    return "Unspecified"


def extract_responsibilities_text(description: str) -> str:
    text = str(description or "").strip()
    if not text:
        return ""

    start_match = RESP_START_RE.search(text)
    if not start_match:
        return text

    after_start = text[start_match.end():]
    stop_match = RESP_STOP_RE.search(after_start)
    section = after_start[: stop_match.start()].strip() if stop_match else after_start.strip()
    return section if len(section) >= 80 else text


def extract_skill_counts(df: pd.DataFrame) -> pd.DataFrame:
    descriptions = df["description"].fillna("").astype(str).tolist()
    titles = df["title"].fillna("").astype(str).tolist()
    corpus = [f"{t}\n{d}" for t, d in zip(titles, descriptions)]
    total_with_desc = sum(1 for d in descriptions if d.strip()) or len(corpus)

    rows = []
    for category, skills in SKILL_TAXONOMY.items():
        for skill_name, pattern in skills:
            compiled = re.compile(pattern, re.IGNORECASE)
            count = sum(1 for text in corpus if compiled.search(text))
            pct = (count / total_with_desc) * 100 if total_with_desc else 0.0
            rows.append(
                {
                    "category": category,
                    "skill": skill_name,
                    "mentions": count,
                    "share_pct": round(pct, 1),
                }
            )

    return pd.DataFrame(rows).sort_values(
        by=["mentions", "skill"], ascending=[False, True]
    ).reset_index(drop=True)


def analyze_workstreams_by_seniority(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = df[df["description"].fillna("").str.strip().ne("")].copy()
    if valid.empty:
        valid = df.copy()

    valid["resp_text"] = valid["description"].apply(extract_responsibilities_text)
    valid["analysis_text"] = (
        valid["title"].fillna("").astype(str) + "\n" + valid["resp_text"].fillna("")
    )

    compiled_ws = [
        (name, re.compile(pattern, re.IGNORECASE))
        for name, pattern in WORKSTREAM_TAXONOMY
    ]

    present_tiers = [t for t in SENIORITY_ORDER if t in set(valid["seniority"])]
    long_rows = []

    for tier in present_tiers:
        tier_texts = valid.loc[valid["seniority"] == tier, "analysis_text"].tolist()
        tier_n = len(tier_texts)
        for ws_name, regex in compiled_ws:
            mentions = sum(1 for txt in tier_texts if regex.search(txt))
            share = (mentions / tier_n) * 100 if tier_n else 0.0
            long_rows.append(
                {
                    "seniority": tier,
                    "workstream": ws_name,
                    "mentions": mentions,
                    "tier_total": tier_n,
                    "share_pct": round(share, 1),
                }
            )

    all_texts = valid["analysis_text"].tolist()
    total_n = len(all_texts)
    overall_map = {}
    for ws_name, regex in compiled_ws:
        mentions = sum(1 for txt in all_texts if regex.search(txt))
        overall_map[ws_name] = round((mentions / total_n) * 100, 1) if total_n else 0.0

    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        return long_df, pd.DataFrame()

    pivot_pct = (
        long_df.pivot(index="workstream", columns="seniority", values="share_pct")
        .reindex(columns=present_tiers)
        .fillna(0.0)
    )
    pivot_pct.insert(0, "Overall", [overall_map[ws] for ws in pivot_pct.index])
    pivot_pct = pivot_pct.sort_values("Overall", ascending=False)
    return long_df, pivot_pct


def analyze_workstreams_by_year(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = df[df["description"].fillna("").str.strip().ne("")].copy()
    if valid.empty:
        valid = df.copy()

    valid["year"] = resolve_year_series(valid)
    valid["resp_text"] = valid["description"].apply(extract_responsibilities_text)
    valid["analysis_text"] = (
        valid["title"].fillna("").astype(str) + "\n" + valid["resp_text"].fillna("")
    )

    compiled_ws = [
        (name, re.compile(pattern, re.IGNORECASE))
        for name, pattern in WORKSTREAM_TAXONOMY
    ]
    years = sorted(valid["year"].unique().tolist())
    long_rows = []

    for yr in years:
        yr_texts = valid.loc[valid["year"] == yr, "analysis_text"].tolist()
        yr_n = len(yr_texts)
        for ws_name, regex in compiled_ws:
            mentions = sum(1 for txt in yr_texts if regex.search(txt))
            share = (mentions / yr_n) * 100 if yr_n else 0.0
            long_rows.append(
                {
                    "year": int(yr),
                    "workstream": ws_name,
                    "mentions": mentions,
                    "year_total": yr_n,
                    "share_pct": round(share, 1),
                }
            )

    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        return long_df, pd.DataFrame()

    pivot_yr = (
        long_df.pivot(index="workstream", columns="year", values="share_pct")
        .reindex(columns=years)
        .fillna(0.0)
    )
    if len(years) >= 2:
        pivot_yr["YoY_Delta_pp"] = (pivot_yr[years[-1]] - pivot_yr[years[-2]]).round(1)
        pivot_yr = pivot_yr.sort_values(by=["YoY_Delta_pp", years[-1]], ascending=[False, False])
    else:
        pivot_yr = pivot_yr.sort_values(by=years[-1], ascending=False)

    return long_df, pivot_yr


def analyze_workstreams_by_industry(df: pd.DataFrame) -> pd.DataFrame:
    """Compute workstream prevalence (%) per industry."""
    valid = df[df["description"].fillna("").str.strip().ne("")].copy()
    if valid.empty:
        valid = df.copy()

    valid["industry"] = resolve_industry_series(valid)
    valid["resp_text"] = valid["description"].apply(extract_responsibilities_text)
    valid["analysis_text"] = (
        valid["title"].fillna("").astype(str) + "\n" + valid["resp_text"].fillna("")
    )

    compiled_ws = [
        (name, re.compile(pattern, re.IGNORECASE))
        for name, pattern in WORKSTREAM_TAXONOMY
    ]
    rows = []
    for ind, grp in valid.groupby("industry"):
        texts = grp["analysis_text"].tolist()
        n = len(texts)
        for ws_name, regex in compiled_ws:
            mentions = sum(1 for txt in texts if regex.search(txt))
            rows.append(
                {
                    "industry": ind,
                    "workstream": ws_name,
                    "mentions": mentions,
                    "industry_total": n,
                    "share_pct": round((mentions / n) * 100, 1) if n else 0.0,
                }
            )
    return pd.DataFrame(rows)


def analyze_skills_by_year(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.copy()
    valid["year"] = resolve_year_series(valid)
    years = sorted(valid["year"].unique().tolist())
    rows = []
    for yr in years:
        sub = valid[valid["year"] == yr]
        sk = extract_skill_counts(sub)
        sk.insert(0, "year", int(yr))
        sk["year_total"] = len(sub)
        rows.append(sk)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_salaries(df: pd.DataFrame) -> pd.DataFrame:
    if not {"min_amount", "max_amount"}.issubset(df.columns):
        return pd.DataFrame()

    sal = df.copy()
    sal["min_amount"] = pd.to_numeric(sal["min_amount"], errors="coerce")
    sal["max_amount"] = pd.to_numeric(sal["max_amount"], errors="coerce")
    sal = sal.dropna(subset=["min_amount", "max_amount"], how="all")
    if sal.empty:
        return pd.DataFrame()

    sal["midpoint"] = sal[["min_amount", "max_amount"]].mean(axis=1)
    sal["currency"] = sal.get("currency", pd.Series("UNKNOWN", index=sal.index)).fillna("UNKNOWN")
    sal["interval"] = sal.get("interval", pd.Series("unspecified", index=sal.index)).fillna("unspecified")

    return (
        sal.groupby(["currency", "interval"], as_index=False)
        .agg(
            postings=("midpoint", "count"),
            p25=("midpoint", lambda s: s.quantile(0.25)),
            median=("midpoint", "median"),
            p75=("midpoint", lambda s: s.quantile(0.75)),
        )
        .sort_values("postings", ascending=False)
    )


def export_llm_batch(df: pd.DataFrame, out_dir: Path, stamp: str) -> Path:
    jsonl_path = out_dir / f"responsibilities_for_llm_{stamp}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for _, row in df.iterrows():
            desc = str(row.get("description") or "").strip()
            if not desc:
                continue
            record = {
                "year": int(row.get("year")),
                "industry": row.get("industry"),
                "role_category": row.get("role_category"),
                "region": row.get("region"),
                "site": row.get("site"),
                "title": row.get("title"),
                "seniority": row.get("seniority"),
                "company": row.get("company"),
                "responsibilities_text": extract_responsibilities_text(desc),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return jsonl_path


def generate_report(
    df: pd.DataFrame, out_dir: Path, write_llm_batch: bool = False
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d")

    df = df.copy()
    df["year"] = resolve_year_series(df)
    df["industry"] = resolve_industry_series(df)
    df["role_category"] = resolve_role_category_series(df)
    df["region"] = resolve_region_series(df)
    df["seniority"] = df["title"].apply(classify_seniority)
    df["work_setup"] = df.apply(classify_work_setup, axis=1)

    skills_df = extract_skill_counts(df)
    ws_long_df, ws_pivot_df = analyze_workstreams_by_seniority(df)
    ws_yr_long_df, ws_yr_pivot_df = analyze_workstreams_by_year(df)
    ws_ind_df = analyze_workstreams_by_industry(df)
    skills_yr_df = analyze_skills_by_year(df)
    salary_df = summarize_salaries(df)

    skills_csv = out_dir / f"skill_frequencies_{stamp}.csv"
    skills_df.to_csv(skills_csv, index=False)

    ws_csv = out_dir / f"workstreams_by_seniority_{stamp}.csv"
    ws_long_df.to_csv(ws_csv, index=False)

    ws_yr_csv = out_dir / f"workstreams_by_year_{stamp}.csv"
    ws_yr_long_df.to_csv(ws_yr_csv, index=False)

    ws_ind_csv = out_dir / f"workstreams_by_industry_{stamp}.csv"
    ws_ind_df.to_csv(ws_ind_csv, index=False)

    skills_yr_csv = out_dir / f"skills_by_year_{stamp}.csv"
    skills_yr_df.to_csv(skills_yr_csv, index=False)

    outputs = {
        "skills_csv": skills_csv,
        "workstreams_csv": ws_csv,
        "workstreams_by_year_csv": ws_yr_csv,
        "workstreams_by_industry_csv": ws_ind_csv,
        "skills_by_year_csv": skills_yr_csv,
    }
    if write_llm_batch:
        outputs["llm_jsonl"] = export_llm_batch(df, out_dir, stamp)

    total_jobs = len(df)
    with_desc = int(df["description"].fillna("").str.strip().ne("").sum())
    site_counts = df["site"].fillna("unknown").value_counts()
    year_counts = df["year"].value_counts().sort_index()
    role_cat_counts = df["role_category"].value_counts()
    region_counts = df["region"].value_counts()
    industry_counts = df["industry"].value_counts()
    seniority_counts = df["seniority"].value_counts()
    setup_counts = df["work_setup"].value_counts()
    top_companies = df["company"].dropna().value_counts().head(10)

    lines = [
        f"# Data Science, BI, Strategy & Innovation Job Market Report ({stamp})",
        "",
        f"- **Total unique postings analyzed:** {total_jobs}",
        f"- **Postings with full descriptions:** {with_desc} ({(with_desc / total_jobs) * 100:.1f}%)",
        "- **Years covered:** " + ", ".join(f"{yr}: {cnt}" for yr, cnt in year_counts.items()),
        "- **Sources:** " + ", ".join(f"{k}: {v}" for k, v in site_counts.items()),
        "",
        "## Role Category Breakdown",
        "",
        "| Role Category | Postings | Share |",
        "|---|---:|---:|",
    ]
    for rc, cnt in role_cat_counts.items():
        lines.append(f"| {rc} | {cnt} | {(cnt / total_jobs) * 100:.1f}% |")

    lines.extend([
        "",
        "## Region Breakdown",
        "",
        "| Region | Postings | Share |",
        "|---|---:|---:|",
    ])
    for reg, cnt in region_counts.items():
        lines.append(f"| {reg} | {cnt} | {(cnt / total_jobs) * 100:.1f}% |")
    lines.append("")

    if not ws_yr_pivot_df.empty:
        lines.extend(["## Workstream Trends by Year (% of JDs)", ""])
        yr_cols = list(ws_yr_pivot_df.columns)
        yr_headers = [
            "YoY Δ (pp)" if c == "YoY_Delta_pp" else f"{c} (n={int((df['year'] == c).sum())})"
            for c in yr_cols
        ]
        lines.append("| Workstream | " + " | ".join(yr_headers) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(yr_headers)) + "|")
        for ws_name, row in ws_yr_pivot_df.iterrows():
            vals = [f"{row[c]:+.1f} pp" if c == "YoY_Delta_pp" else f"{row[c]:.1f}%" for c in yr_cols]
            lines.append(f"| {ws_name} | " + " | ".join(vals) + " |")
        lines.append("")

    if not ws_pivot_df.empty:
        lines.extend(["## Common Data Science Workstreams by Seniority (% of JDs)", ""])
        tier_headers = [
            f"{col} (n={int((df['seniority'] == col).sum())})" if col != "Overall" else f"Overall (n={total_jobs})"
            for col in ws_pivot_df.columns
        ]
        lines.append("| Workstream | " + " | ".join(tier_headers) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(tier_headers)) + "|")
        for ws_name, row in ws_pivot_df.iterrows():
            vals = [f"{row[col]:.1f}%" for col in ws_pivot_df.columns]
            lines.append(f"| {ws_name} | " + " | ".join(vals) + " |")

        lines.extend(["", "### Top 3 Workstreams per Seniority Tier", ""])
        for tier in [c for c in ws_pivot_df.columns if c != "Overall"]:
            top3 = ws_pivot_df[tier].sort_values(ascending=False).head(3)
            summary_str = ", ".join(f"{name} ({pct:.0f}%)" for name, pct in top3.items() if pct > 0)
            lines.append(f"- **{tier}:** {summary_str or 'No matches'}")
        lines.append("")

    lines.extend([
        "## Industry Breakdown",
        "",
        "| Industry | Postings | Share |",
        "|---|---:|---:|",
    ])
    for ind, cnt in industry_counts.items():
        lines.append(f"| {ind} | {cnt} | {(cnt / total_jobs) * 100:.1f}% |")
    lines.append("")

    lines.extend([
        "## Top 15 In-Demand Skills",
        "",
        "| Rank | Skill | Category | Mentions | Share of JDs |",
        "|---:|---|---|---:|---:|",
    ])
    for idx, row in skills_df.head(15).iterrows():
        lines.append(
            f"| {idx + 1} | {row['skill']} | {row['category']} | {row['mentions']} | {row['share_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## Seniority Breakdown",
        "",
        "| Seniority Tier | Postings | Share |",
        "|---|---:|---:|",
    ])
    for tier, cnt in seniority_counts.items():
        lines.append(f"| {tier} | {cnt} | {(cnt / total_jobs) * 100:.1f}% |")

    lines.extend([
        "",
        "## Work Arrangement",
        "",
        "| Setup | Postings | Share |",
        "|---|---:|---:|",
    ])
    for setup, cnt in setup_counts.items():
        lines.append(f"| {setup} | {cnt} | {(cnt / total_jobs) * 100:.1f}% |")

    if not top_companies.empty:
        lines.extend([
            "",
            "## Top Hiring Companies",
            "",
            "| Company | Open Roles |",
            "|---|---:|",
        ])
        for comp, cnt in top_companies.items():
            lines.append(f"| {comp} | {cnt} |")

    if not salary_df.empty:
        lines.extend([
            "",
            "## Disclosed Salary Ranges (Midpoint)",
            "",
            "| Currency | Interval | Postings | P25 | Median | P75 |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for _, row in salary_df.iterrows():
            lines.append(
                f"| {row['currency']} | {row['interval']} | {int(row['postings'])} | "
                f"{row['p25']:,.0f} | {row['median']:,.0f} | {row['p75']:,.0f} |"
            )

    report_path = out_dir / f"ds_market_trends_{stamp}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs["report_md"] = report_path
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze Data Science, BI, Strategy & Innovation job market trends."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/ds_jobs.db"),
        help="Path to SQLite database created by ds_job_scraper.py.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional CSV file to analyze instead of the SQLite database.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Only include postings first seen within the last N days.",
    )
    parser.add_argument(
        "--role-category",
        default=None,
        help="Optional role_category filter (e.g., 'Data Science & ML', 'Business Intelligence & Analytics').",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="Optional region filter (e.g., 'Philippines', 'APAC', 'Global / Remote').",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports"),
        help="Directory for generated Markdown report and CSV outputs (default: reports).",
    )
    parser.add_argument(
        "--export-llm-batch",
        action="store_true",
        help="Also export extracted responsibility sections to JSONL for LLM theme clustering.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    jobs_df = load_jobs(
        db_path=args.db,
        csv_path=args.csv,
        days=args.days,
        role_category=args.role_category,
        region=args.region,
    )
    result_paths = generate_report(
        jobs_df, out_dir=args.out_dir, write_llm_batch=args.export_llm_batch
    )
    for label, path in result_paths.items():
        print(f"{label}: {path}")
