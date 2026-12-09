# Technical architecture

## Overview

```
 ┌──────────────── INGESTION ────────────────┐   ┌──────────── PROCESSING (PySpark) ────────────┐   ┌──── SERVING ────┐
 │ ingest_dou.py                              │   │ pipeline_spark.py                            │   │                 │
 │  jobs.dou.ua list + xhr "load more"        │   │  bronze ──► silver ──► gold                  │   │ analysis.py     │
 │  60 categories × 4 experience buckets      │──►│  raw/      clean/      gold/                 │──►│  figures, stats │
 │  optional: vacancy pages (full text)       │   │  • typing, dates, salary → USD               │   │ ml.py           │
 │  1 req/s, honest User-Agent, robots.txt    │   │  • dedup (id / text hash)                    │   │  3 models       │
 │                                            │   │  • skill extraction (93 regex, native Spark) │   │ streamlit_app   │
 │ ingest_djinni.py                           │   │  • entry-level flag, outlier removal         │   │  Junior Compass │
 │  HF parquet export (lang-uk, 169k rows)    │   │  • aggregates: skills, salaries, trends      │   │                 │
 └────────────────────────────────────────────┘   └──────────────────────────────────────────────┘   └─────────────────┘
                         orchestrated by run_all.py (schedulable daily; one partition per ingest date)
```

## Storage: a three-layer data lake in Parquet

| Layer | Path | Content | Format |
|---|---|---|---|
| Bronze | `data/raw/dou/ingest_date=YYYY-MM-DD/vacancies.jsonl` | DOU postings exactly as scraped | JSON Lines, partitioned by date |
| Bronze | `data/raw/djinni/{djinni_en,djinni_uk}/part-*.parquet` | Hugging Face export, untouched | Parquet |
| Silver | `data/clean/djinni.parquet`, `data/clean/dou.parquet` | typed, deduplicated, enriched (skills, flags, USD salary) | Parquet |
| Gold | `data/gold/*.parquet` | skill shares by field, co-occurrence pairs, monthly trends, salary by city / field × experience, ML outputs | Parquet |

**Why Parquet + a file-based lake?** The data is a few hundred MB: columnar Parquet gives fast analytical
reads, keeps the schema and works the same on a laptop, on Databricks or in S3. A database server would add
running costs without any benefit at this size. Raw data is kept unchanged, so every later layer can be
rebuilt from it. The **date partition** on DOU means repeated runs build a history over time without
overwriting.

**Why Spark?** Skill extraction is about 93 regexes × 173k long texts (~16M regex evaluations). In Spark it is
a single native `array(when(rlike…))` expression with no Python UDF, so it runs in parallel on all cores
and would scale unchanged to a cluster. Window functions handle deduplication.

## Cleaning rules

| Issue | Rule |
|---|---|
| The same Djinni vacancy may be re-posted (77 copies found in 169k) | SHA-256 of (title, company, first 500 chars) → keep earliest |
| DOU posting appears in several experience buckets | dedupe by vacancy id, keep the lowest bucket |
| Salaries as ranges / "до $X" / "від $X" / UAH | min/max parsed, midpoint used; UAH → USD at 41.5; values outside $150-$20k → null (hourly rates, typos) |
| Missing salary (82% of DOU) | kept as null; salary analysis/model only on postings with a salary; reported as a limitation |
| Dates like "27 листопада" without a year | month map + year from the ingest-date partition (previous year if the month is later than the ingest month) |
| Cities field mixes cities, "віддалено", "за кордоном" | split into `cities[]`, `remote`, `abroad` flags |
| Missing category / English level | "Other" / "unknown" |
| Too short descriptions (<100 chars, Djinni) | dropped |

Every run writes `reports/data_quality.json` with the row counts at each step (raw → filtered →
deduplicated), nulls per field, and how many salaries were parsed and how many were removed as
outliers. The analysis report quotes these numbers.

## Entry-level flags (same definition for both sources)

| Flag | Rule |
|---|---|
| `student_friendly` | text matches `ENTRY_PATTERN` (students, interns, trainees, "no experience", студент, стажування, без досвіду, з нуля…) |
| `entry_level` | experience ≤ 1 year (Djinni `exp_years ≤ 1`; DOU "0-1" filter bucket) **or** `student_friendly` |

An earlier version compared Djinni "0 years" with the DOU "0-1 years" bucket, which made the two
sources look different for a definitional reason; both now use the same rule.

## Ingestion details

- `ingest_dou.py` crawls the list pages first and saves a checkpoint (`vacancies_list.jsonl`).
- `--details` (or `--details-only YYYY-MM-DD` for an existing partition) then fetches every vacancy
  page at 1 request/s. Each description is appended to `details.jsonl` as soon as it arrives, so an
  interrupted run resumes where it stopped instead of starting over.
- All pages fetched are allowed by `jobs.dou.ua/robots.txt`; the User-Agent names the project.

## Gold tables

| Table | Grain | Used by |
|---|---|---|
| `skill_by_category` | source × field × skill | analysis fig. 1-2, app Market tab |
| `skill_overall` | source × skill | analysis fig. 1 |
| `skill_pairs` | skill × skill (Djinni, n ≥ 200) | co-occurrence lift |
| `djinni_monthly` | month × field | trend fig. 3, app |
| `entry_by_category` | source × field | fig. 4, app Entry tab |
| `postings_by_city` | DOU city (incl. "remote", "abroad") | app map |
| `salary_by_city`, `salary_by_cat_exp` | city; field × experience | fig. 5, app Salaries tab |
| `salary_cv_predictions`, `job_profiles.json` | written by `ml.py` | model evaluation, app |

## Testing

`tests/test_skills.py` checks the skill dictionary and the entry-level pattern on hand-written
cases (Java vs JavaScript, C vs C#/C++, "go" in normal English, Ukrainian wording, students and
trainees). Run with `python -m pytest tests`.

## Windows note

Native Spark Parquet writes need Hadoop `winutils.exe` on Windows. When `HADOOP_HOME` is not set,
`write()` falls back to Arrow (`toPandas().to_parquet`). On Linux / Databricks the native writer is used.
The transforms themselves always run in Spark.

## Models (see `src/ml.py`)

| Model | Data | Method | Output used in the app |
|---|---|---|---|
| Salary range | DOU postings with a salary | LightGBM on log(salary); quantile models at 10/50/90%, widened by conformal calibration (CQR) so the 80% range really covers 80% out of fold | expected salary + 80% range; "what is a skill worth" |
| Beginner-friendly | 169k Djinni postings | TF-IDF 1-2-grams (200k features) + logistic regression | probability that a pasted vacancy accepts ≤1 year of experience |
| Job profiles | 169k Djinni skill vectors | IDF-weighted multi-hot → K-Means, k picked by silhouette | closest profile + "next skills to learn" |
