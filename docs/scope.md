# Scope and point split

Response to the proposal feedback: *"Make the ML part mandatory, preferably the main part, and fix the
point split between pipeline, analysis and product."*

## What changed after the proposal

| Proposal | Now |
|---|---|
| ML was optional (salary model *or* clustering) | ML is the **core of the data product**: three models (salary range, beginner-friendly classifier, job profiles) power the app |
| Work.ua + Robota.ua + DOU | **DOU** (live scrape) + **Djinni dataset** (169k postings, 2020-2023, lang-uk on Hugging Face). Work.ua and Robota.ua block automated clients (HTTP 403 / Cloudflare challenge), and we chose not to get around that. See "Limitations". |
| Power BI / Tableau dashboard | **Streamlit app "Junior Compass"**: dashboard + ML tools in one place, reading straight from the pipeline's gold layer and models |

## Point split (deliverables 1-3 = 18 points)

| Deliverable | Default | **Proposed** | Why |
|---|---|---|---|
| 1. Data processing pipeline | 6 | **5** | Real scraper + PySpark bronze/silver/gold lake, but only two sources and one of them is a ready-made dataset |
| 2. Data analysis | 6 | **5** | EDA + statistical tests (Kruskal-Wallis, Mann-Whitney, Spearman, OLS skill premium) |
| 3. Data product (ML + app) | 6 | **8** | Three trained and evaluated models with baselines, wired into an interactive app for students |
| 0. Proposal & pitch | 2 | 2 (fixed) | |
| 4. Presentation | 5 | 5 (fixed) | |

## What goes beyond the course

- A custom scraper for a live job site, with a rate limit and robots.txt compliance
- Text classification (TF-IDF + logistic regression) on 169k postings in two languages
- Quantile gradient boosting for salary *ranges*, calibrated with conformalized quantile regression (58% → 80% coverage)
- An ablation test showing the beginner classifier does not just read "junior" or "3+ years" (AUC 0.92 → 0.87 with those cues masked)
- Explicit check of confounding (remote premium vs experience) and of field-mix effects in skill trends
- Unsupervised job profiles, used to recommend skills
