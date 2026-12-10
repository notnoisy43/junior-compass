# Mapping the Ukrainian Job Market: Junior Compass

*Big Data final project, Track 1 (Data Engineering, Analytics & ML).
Authors: Dmytro Hrebenyuk, Matvii Shumylovych.*

We collect Ukrainian job postings, process them with a PySpark data lake and use them to answer three questions:

1. Which skills do employers ask for, and how does that differ between fields?
2. How do salaries change with city, experience and remote work?
3. How many openings are there for students and people without experience?

The results feed **Junior Compass**, a Streamlit app for students built around three ML models:
a salary-range predictor, a "beginner-friendly vacancy" classifier and job-profile clustering with skill recommendations.

| | |
|---|---|
| Data | 169k Djinni postings (2020-2023) + 4.3k live DOU postings (scraped Nov 2026) |
| Pipeline | Python scrapers → bronze/silver/gold Parquet lake → PySpark cleaning + skill extraction |
| Analysis | EDA, Kruskal-Wallis / Mann-Whitney / Spearman tests, OLS skill premium |
| ML | LightGBM quantile salary model, TF-IDF + logistic regression, K-Means job profiles |
| Product | Streamlit app (`app/streamlit_app.py`) |

## Repository layout

```
src/
  config.py           paths, rate limit, user agent
  ingest_dou.py       DOU scraper (list + load-more endpoint, optional full descriptions)
  ingest_djinni.py    downloads the lang-uk Djinni dataset (Hugging Face parquet)
  skills.py           skills dictionary (regex) + entry-level pattern
  pipeline_spark.py   PySpark: raw -> clean -> gold
  analysis.py         figures + statistical tests -> reports/
  cv_match.py         CV (PDF) -> top-10 live DOU vacancies (skill idf-cosine + TF-IDF text similarity)
  ml.py               trains the 3 models -> models/, reports/ml_metrics.json
  run_all.py          end-to-end orchestration
app/streamlit_app.py  the data product
tests/                unit tests for the skill dictionary and entry-level pattern
docs/                 executive summary, architecture, analysis report, product guide, references, scope & point split
reports/              figures/*.png, analysis_stats.json, ml_metrics.json, data_quality.json
```

## How to run

```bash
pip install -r requirements.txt          # Python 3.11+, Java 17+ for Spark
python src/run_all.py                    # ingest + pipeline + analysis + ML (~15 min)
python src/run_all.py --details          # also scrape full DOU descriptions (~1.5 h, better skills/salary model)
python src/run_all.py --skip-ingest      # rebuild everything from existing raw data
python src/ingest_dou.py --details-only 2026-11-29   # resume fetching descriptions for a saved list
python src/cv_match.py my_cv.pdf         # CLI: top 10 vacancies for a CV (also a tab in the app)
python -m pytest tests                   # unit tests
streamlit run app/streamlit_app.py
```

The repository ships a ready-to-use snapshot (`data/clean/dou.parquet`, `data/clean/djinni_app.parquet`, `data/gold/`,
`models/`, about 30 MB), so the app and the CV matcher work right after `git clone`. The raw data and the full 200 MB
Djinni table are not stored; `run_all.py` rebuilds everything and refreshes the snapshot.

To build a history over time, schedule `run_all.py` daily (cron / Task Scheduler). Each run writes a new
`ingest_date=` partition.

On Windows, Spark's native Parquet writer needs `winutils.exe` (`HADOOP_HOME`). Without it the pipeline
falls back to writing through Arrow automatically.

## Try it with your own CV

You need Python 3.11+ and a CV as a PDF with selectable text (not a scan). No Java, Spark or scraping is needed.

```bash
git clone <this repo> && cd <repo folder>
python -m venv .venv
.venv\Scripts\activate            # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

1. The app opens at http://localhost:8501. Go to the **CV → Top 10 jobs** tab and upload your PDF.
2. Check the detected skills and experience level, and fix them if needed. Optionally filter by remote or city.
3. You get the **top 10 live DOU vacancies** with a match score, the skills you already have and the ones you lack.
4. **Skills to improve**: download one file per vacancy, or one file for all ten, with every missing skill
   (most requested first) and free courses, a YouTube search and a Google search for each.
5. The other tabs (market, salaries, entry-level jobs, vacancy checker, skill planner, models) work on the same snapshot.

Terminal only, no browser:

```bash
python src/cv_match.py path/to/my_cv.pdf        # prints the top 10; add 0|2|4|6 to set experience years
```

Your CV is read in memory and is never uploaded anywhere. The vacancies are a snapshot from the date in
`data/clean/` (Nov 2026). For today's vacancies run `python src/ingest_dou.py --details` and
`python src/pipeline_spark.py` (needs Java 17+).

## Documentation

- [Scope & point split](docs/scope.md): our answer to the proposal feedback
- [Executive summary](docs/executive_summary.md)
- [Technical architecture](docs/architecture.md)
- [Analysis report](docs/analysis_report.md)
- [Data product guide](docs/product_guide.md)
- [References and data sources](docs/references.md)
- Presentation: [slides](https://claude.ai/artifact/8mGnvvUnx5TxBKqNwTKntD)

## Data sources and ethics

| Source | Use | Notes |
|---|---|---|
| [DOU Jobs](https://jobs.dou.ua/vacancies/) | live postings, salaries, cities, experience | public pages only, robots.txt respected, 1 request/s, identifying User-Agent |
| [lang-uk/recruitment-dataset-job-descriptions-english](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english) and [-ukrainian](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-ukrainian) | 169k Djinni postings 2020-2023 | Drushchak et al., lang-uk project |
| Work.ua, Robota.ua | planned in the proposal, **not used** | both return HTTP 403 / a Cloudflare challenge to automated clients; we did not try to get around this |

We store no personal data. Postings contain only company names and job descriptions.

## Use of AI assistants

We used Claude (Anthropic) as a coding assistant to:

- scaffold the scrapers, the Spark pipeline, the ML scripts and the Streamlit app;
- review the methodology (it found that an early "skills growing in 2026" result compared full Djinni
  texts with short DOU snippets, and that the two sources used different entry-level definitions; both are fixed);
- add the data-quality report, the model checks (cross-validated interval coverage, classifier ablation)
  and the unit tests;
- write first drafts of the documentation and the slides.

We checked every number in the reports against the generated `reports/*.json`, and reviewed and adjusted
the code ourselves.
