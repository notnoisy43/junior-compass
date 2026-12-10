# Data product guide: Junior Compass

## Who it is for

Junior Compass is for **students and people looking for their first job in Ukrainian IT and
related fields** (QA, design, marketing, HR, sales, support). It answers four questions they
actually ask:

1. Which openings can I apply for right now, without experience?
2. What does a beginner earn, and where?
3. Is this particular vacancy realistic for me?
4. I know X, Y and Z. What should I learn next?

It is also the first building block of the student part-time jobs platform from our proposal: the
"Entry-level jobs" tab is the list such a platform would show, and the models score new postings
automatically.

## How to run it

```bash
pip install -r requirements.txt
python src/run_all.py --skip-ingest      # only if data/ and models/ are empty (fresh clone)
streamlit run app/streamlit_app.py       # opens http://localhost:8501
```

The app reads only the pipeline's outputs: `data/clean/*.parquet`, `data/gold/*.parquet`,
`models/*.joblib` and `reports/*.json`. It never scrapes. When `run_all.py` runs again (for example
daily from Task Scheduler / cron), restarting the app shows the new data.

## The seven tabs

| Tab | What you see | Where it comes from |
|---|---|---|
| 📊 **Market** | Headline numbers; top-20 skills for any field, from either source; Djinni postings per month 2020-2023 | `gold/skill_by_category`, `gold/djinni_monthly` |
| 💰 **Salaries** | Map of median salary by city; salary by experience; median salary by field × experience (groups with n ≥ 5) | `clean/dou`, `gold/salary_by_city`, `gold/salary_by_cat_exp` |
| 🎓 **Entry-level jobs** | Map of all live DOU postings by city, coloured by the share open to beginners; a filterable table of live beginner postings with links; which fields hire beginners most | `gold/postings_by_city`, `clean/dou`, `gold/entry_by_category` |
| 🔍 **Vacancy checker** | Paste any vacancy text → probability that it accepts beginners, expected salary with an 80% range, skills found, closest job profile | junior classifier, salary model, job-profile model |
| 🧠 **Skill planner** | Pick your skills and a target field → closest job profile, estimated salary now, and the next skills to learn ranked by how often the profile asks for them, with the model's salary effect | job-profile model, salary model |
| 📄 **CV → Top 10 jobs** | Upload a CV as PDF → skills found (editable), the 10 best-matching live DOU vacancies with links, the skills you lack for each, and a downloadable file per vacancy with free courses for those skills | `clean/dou`, skill dictionary, TF-IDF (`src/cv_match.py`) |
| ℹ️ **Models** | Quality of each model against its baseline, error by experience level, limitations | `reports/ml_metrics.json`, `reports/figures/08_salary_model.png` |

### "Beginner" in the app

A posting counts as a **beginner posting** when it asks for **at most 1 year of experience**, or
its text **explicitly mentions students, interns, trainees or "no experience"** (in English or
Ukrainian). The "Entry-level jobs" table has a checkbox to keep only the second, stricter group.

## Typical walkthrough (also our demo script)

1. **Market** → choose *DOU now*, field *QA*: see what a QA posting asks for today.
2. **Entry-level jobs** → the map shows where beginner postings are; filter *Field = QA*,
   *Remote only*, tick *Explicitly mentions students* → a short list of real postings with links.
3. Copy one posting's text into **Vacancy checker** → *Analyse*: beginner probability, salary range,
   skills, profile.
4. **Skill planner** → skills *Python, SQL, Git*, field *Python*, experience *< 1 year* → the
   profile and the next skills worth learning.
5. **CV → Top 10 jobs** → upload a CV PDF: top 10 live vacancies with links; press *Download* next to one
   to get the skills you lack for it, with free courses.
6. **Models** → how much to trust the numbers above.

## How to read the numbers

- **Salaries** come only from the DOU postings that publish one (about 1 in 5), converted to USD at
  41.5 UAH/USD. Small groups are noisy; the app hides groups with fewer than 5 postings.
- **The 80% salary range** comes from quantile models with conformal calibration: in 5-fold
  cross-validation it contained 80% of real salaries (median width about $1,900). It is a range,
  not a promise.
- **"Salary effect" of a skill** in the planner is what the model predicts when the skill is added,
  with everything else fixed. It is a correlation learned from postings, not a guarantee that
  learning the skill raises your pay.
- **Beginner probability** is learned from 169k Djinni postings (2020-2023) whose experience field
  is known. Postings written very differently from those (e.g. non-IT vacancies) get less reliable scores.

## Known limitations

- Two sources only: Work.ua and Robota.ua block automated clients, so non-IT jobs are under-represented.
- The DOU snapshot is a single date; history over time comes from the Djinni dataset (to 2023).
- Skill extraction uses a fixed dictionary of 93 skills; skills outside it are invisible.
- The app is a local Streamlit app; it is not deployed publicly.
