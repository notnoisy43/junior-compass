# Executive summary: Junior Compass

**Problem.** Students and career changers in Ukraine see thousands of job postings, but it is hard
to tell which ones they can apply for without experience, what they would earn, and which skills to
learn next. Job sites list postings; they do not answer these questions.

**What we built.** We built an end-to-end big-data pipeline and an ML-driven app.

- **Data.** 173k job postings from two sources:
  - our own scraper of **DOU Jobs** (4,336 live postings with full text, Nov 2026, 1 request/s,
    robots.txt respected);
  - the **Djinni recruitment dataset** (169k postings, 2020-2023, English and Ukrainian).
- **Pipeline.** PySpark builds a bronze → silver → gold Parquet lake. It cleans and deduplicates
  the data, converts salaries to USD, runs 93 skill patterns and flags entry-level postings, and
  logs data quality at every step. One command (`run_all.py`) rebuilds everything, and a daily
  run adds a new DOU partition.
- **Models** (the main part of the product):

| Model | What it does | Quality (held out) |
|---|---|---|
| Salary range (LightGBM + conformal quantiles) | expected salary and an 80% range for a posting | MAE $770 vs $926 baseline (−17%); range covers 80.1% |
| Beginner classifier (TF-IDF + logistic regression) | probability that a vacancy accepts ≤ 1 year of experience | ROC AUC 0.92 (0.87 with every "junior/years" cue removed) |
| Job profiles (K-Means, 20 profiles) | closest profile and the next skills to learn | silhouette 0.16; readable profiles |

- **Product: Junior Compass** (Streamlit). It has six tabs:
  - market skills;
  - salaries with a city map;
  - a live list and map of beginner postings;
  - a vacancy checker (paste a posting and get the beginner probability, salary range, skills and
    profile);
  - a skill planner;
  - an honest model-quality page.

**Key findings.**

1. **One posting in four (Djinni 2020-23) and one in seven (DOU 2026)** accepts ≤ 1 year of
   experience. Only **3.7%** (one in 27) explicitly invite students, the same in both sources.
2. Beginner-friendly fields are **support, sales, recruiting and lead generation** (50-77% of
   postings), not development. On DOU, the largest "entry" group is military recruitment, which we
   report separately.
3. **English (61-68% of postings) and communication** are asked for more than any technology.
   Technical skills come in stable bundles (Hadoop + Spark lift 38, Swift + iOS lift 14).
4. The typical beginner salary is **$1,150/month** (95% CI $1,025-1,348). The overall remote
   premium ($2,000 vs $1,500) is an **experience effect**: at entry level, remote jobs pay *less*.
5. After February 2022, the experience asked for rose slightly (2.48 → 2.70 years). The bigger
   change was a drop in the total number of postings from the January 2022 peak.
6. From 2020-21 to 2023, sales and marketing skills (CRM, SEO, Figma) grew and the web stack
   (JavaScript, Java, React) declined. Much of this is because non-technical fields grew from 28% to
   46% of postings.

**Limitations.** Two sources from different years (Work.ua and Robota.ua block scrapers). Salaries
come only from the 18% of DOU postings that publish one. The skill dictionary is fixed. All results
are associations, not causes.

**Next steps.** Schedule the daily DOU scrape to build a 2026+ time series, add more sources through
official APIs or partnerships, and use the beginner classifier to feed the student part-time jobs
platform from our original proposal.

*Point split (agreed scope): pipeline 5, analysis 5, data product / ML 8. See `docs/scope.md`.*
