# Analysis report: what the Ukrainian job market asks of beginners

All numbers below are produced by `src/analysis.py` and `src/ml.py` and saved in
`reports/analysis_stats.json`, `reports/ml_metrics.json` and `reports/data_quality.json`.
Figures are in `reports/figures/`.

## 1. Questions

1. **Skills.** Which skills do employers ask for, how do they combine, and how has demand changed?
2. **Beginners.** How many postings are open to people with ≤ 1 year of experience, in which fields,
   and did that change after February 2022?
3. **Salaries.** What does a beginner earn, what drives salary, and how far can salary be predicted
   from the posting text?

## 2. Data and its quality

| | Djinni (lang-uk dataset) | DOU (our scrape) |
|---|---|---|
| Period | Jan 2020 - Dec 2023 | snapshot 29 Nov 2026 |
| Raw rows | 169,358 | 4,336 |
| After cleaning | 169,277 (4 too short, 77 duplicates) | 4,336 (no duplicate ids) |
| Full description | all | 4,335 (one page failed) |
| Experience known | all (`exp_years`) | all (filter bucket 0-1 / 1-3 / 3-5 / 5+) |
| Salary | none | 763 postings give one; 759 usable after removing 4 outliers |
| Other gaps | English level missing in 17,134 (10%) | 224 postings have neither a city nor "remote" |

The two sources differ in time (2020-23 vs late 2026) and in coverage (Djinni is mostly IT,
DOU also has many non-IT and military postings). We therefore compare them only where the
definitions match (entry-level flag, skill dictionary applied to full descriptions) and say
which source each number comes from.

**Same definitions for both sources.** *Entry-level* = experience ≤ 1 year, **or** the text
mentions students, interns, trainees or "no experience" (English or Ukrainian). *Skills* = 93
regular expressions run in Spark on the full description; the patterns are checked by
`tests/test_skills.py` (for example Java vs JavaScript, and "go" used as an ordinary word).

## 3. Skills

**What is asked for (fig. 1, 2).** English is in 68% of Djinni postings and 61% of DOU postings,
far ahead of any technical skill. Communication comes next (35% / 23%). The top technical skills
are JavaScript (27%), Git, SQL and AWS on Djinni, and Python (18%), CI/CD and SQL on DOU. DOU has
more sales skills (B2B Sales 13%, CRM 11%, Excel 10%) because it covers more non-IT fields. The
heat map (fig. 2) shows how specific each field is. Most fields have 3-5 defining skills, and the
soft skills appear in every row.

**The two sources rank skills alike.** The Spearman rank correlation of skill shares between
Djinni and DOU is **ρ = 0.74 (p < 10⁻¹⁶)**. The skill picture from the 2020-23 dataset still
broadly holds for the 2026 market.

**Skills come in bundles.** Lift = how many times more often two skills appear together than
they would by chance (pairs with n ≥ 200 co-occurrences):

| Pair | Lift | n |
|---|---|---|
| Hadoop + Spark | 38.3 | 1,254 |
| Scala + Spark | 23.4 | 1,006 |
| Google Analytics + PPC/Ads | 20.5 | 1,131 |
| Deep Learning + Machine Learning | 19.1 | 1,416 |
| Ansible + Terraform | 14.5 | 2,667 |
| Figma + Photoshop | 14.4 | 2,438 |
| Swift + iOS | 14.4 | 2,809 |

For a learner, this means skills should be learned as a stack, not one at a time. The
job-profile model (§6.3) builds on this.

**How demand changed, 2020-21 vs 2023 (fig. 7).** Each skill's share of postings was compared
with a two-proportion z-test (n = 74,962 vs 37,049; skills with ≥ 500 mentions).

- **Growing:** CRM +3.2 pp, B2B Sales +2.9, SEO +2.6, Figma +2.4, Excel +2.3, PPC/Ads +1.6, Next.js +0.9.
- **Declining:** JavaScript −8.7 pp, Agile/Scrum −8.2, English −6.5, Java −5.9, SQL −5.2, React −4.9, C# −4.1.
- All of these changes have p < 10⁻³⁰.

Much of this is a change in **who posts**, not in what a given job requires. Non-technical fields
(sales, marketing, HR, design, management, support, other) grew from **28% to 46%** of Djinni
postings. Within technical fields only, the declines are smaller but still there: JavaScript
39% → 35%, Java 20% → 16%, Agile/Scrum 28% → 23%, SQL 25% → 24%. The honest reading: the 2023
market had fewer developer openings relative to sales and marketing, and within development the
mainstream web stack lost some share.

## 4. Beginners

**Share of postings open to beginners (fig. 4).**

| | Djinni 2020-23 | DOU Nov 2026 | DOU without "Військова справа" |
|---|---|---|---|
| ≤ 1 year experience | 22.8% | 11.9% | 9.2% |
| Entry-level (≤ 1 y or mentions students / no experience) | 24.3% | 13.8% | 11.2% |
| Mentions students / interns / no experience | 3.7% | 3.7% | |
| Asks for 0 years exactly | 4.8% | | |

The ≤ 1 year share is about half as high on DOU in 2026 as on Djinni in 2020-23
(z-test p < 10⁻⁶⁴). Because the sources and years differ, this is a difference between the two
snapshots, not a measured trend. The share that explicitly mentions students is the same in
both sources, **3.7%**: roughly one posting in 27.

**Where beginners are hired.** On Djinni, the most open fields are Lead Generation (77% of
postings accept ≤ 1 year), Support (62%), Recruiter (56%), Sales (51%), HR (50%) and Technical
Writing (46%), not software development. On DOU, the largest "entry" group is **military
recruitment ("Військова справа", 223 postings, 62% entry)**. These are army recruiting adverts
posted on the job board. We report DOU shares both with and without them. After them come
Assistant (37%), Support (34%), Hardware (20%), SysAdmin (19%), Design (15%) and QA (15%).

**English for beginners.** Entry-level Djinni postings ask for upper-intermediate English less
often (31% vs 47%) and more often leave the level unspecified (17% vs 8%).

**Before and after February 2022 (fig. 3).** The mean experience asked for rose from **2.48 to
2.70 years** (Mann-Whitney p < 10⁻¹⁹⁹; large n makes even small shifts significant). The ≤ 1
year share fell from 23.5% to 22.0%, and the "0 years" share stayed at 4.8%. Posting volume
peaked in **January 2022 (6,353 postings/month)**, then fell sharply and recovered only partly.
For beginners, the main change after the invasion is fewer postings in total, not a much
lower share open to them.

## 5. Salaries (DOU, 759 postings with a salary)

**By experience (fig. 5, left).** Median monthly salary with bootstrap 95% CI:

| Experience | n | Median, USD | 95% CI | Share of postings that publish a salary |
|---|---|---|---|---|
| < 1 year | 228 | **1,150** | 1,025 - 1,348 | 44% |
| 1-3 years | 284 | 1,500 | 1,432 - 1,700 | 20% |
| 3-5 years | 170 | 2,300 | 2,050 - 2,500 | 12% |
| 5+ years | 77 | 3,500 | 3,250 - 4,500 | 8% |

The differences are significant (Kruskal-Wallis p < 10⁻⁴⁶). Beginner postings publish a salary
**five times as often** as senior ones, so the salary sample is skewed toward junior jobs. Senior
medians rest on few postings and probably understate the market.

**Remote vs office: a confounded comparison (fig. 5, right).** Overall, remote postings pay more
(median **$2,000 vs $1,500**, CIs 1,850-2,250 vs 1,450-1,700, Mann-Whitney p = 7×10⁻⁸). Split by
experience, the picture changes:

| Experience | Remote median (n) | Office median (n) |
|---|---|---|
| < 1 year | 913 (34) | 1,200 (194) |
| 1-3 years | 1,400 (87) | 1,600 (197) |
| 3-5 years | 2,500 (94) | 2,000 (76) |
| 5+ years | 4,000 (41) | 2,875 (36) |

Remote postings are mostly for experienced people, so the overall "remote premium" is mainly an
experience effect. For beginners, remote jobs pay **less** than office jobs, and they are rare
(34 of 228). We would have reported the wrong conclusion without this split.

**By city.** Among cities with ≥ 10 postings, the medians are Kharkiv $2,000 (n = 12), remote
$2,000, Kyiv $1,700, Lviv $1,550, and abroad / unspecified $1,350. Smaller cities are shown in the
app but hidden here because their medians are unreliable.

**What a skill is worth (fig. 6).** We fitted OLS on log(salary) with experience, field and remote
as controls (R² = 0.46). The coefficients are significant at p < 0.05 for:

- Kubernetes **+41%** and SQL **+28%**;
- PostgreSQL −25%, REST API −21%, Figma −21% and Excel −15%.

31 skills were tested. With a Bonferroni correction (p < 0.0016), **none** of these coefficients
stays significant, so we treat them as hints. The negative signs most likely mark cheaper job
types within a field (Excel in office and sales roles, Figma in junior design) and do not mean
the skill lowers pay.

## 6. Machine learning (the core of the data product)

### 6.1 Salary model

- **Data and features.** 759 DOU postings. Features: experience bucket, field, remote / abroad,
  seniority words in the title, top cities, 93 skill flags and the number of skills.
- **Model.** LightGBM on log(salary), evaluated by 5-fold CV.
- **Baseline.** The median salary of the same field × experience in the training fold.

| Metric (out of fold) | Baseline | LightGBM |
|---|---|---|
| MAE, USD | 926 | **770** (−17%) |
| MAPE | 50% | **39%** |
| R² on log salary | 0.13 | **0.41** |

**Error by experience (fig. 8).** The model beats the baseline at every level. MAE is $452 for
< 1 year (baseline $610) and $1,676 for 5+ years (baseline $2,214). The largest features by gain
are experience (30%), the number of skills (17% – longer, more demanding postings pay more),
field (10%), and "lead" in the title (5%).

**Salary range.** The app shows an 80% range, not just one number.

- The raw LightGBM quantile models (10% and 90%) covered only **58%** of held-out salaries.
- Quantile models trained on a few hundred points are too narrow.
- We added **conformalized quantile regression (CQR)**: each interval is widened by the 80%
  quantile of the out-of-fold non-conformity scores (0.20 on the log scale).
- Coverage is now **80.1%**, at a median width of $1,936 (it was $1,299). The intervals are
  wide, and that width honestly reflects how noisy published salaries are.

### 6.2 Beginner-friendly classifier

**Task.** Predict whether a posting accepts ≤ 1 year of experience from its title and
description, so the app can score any pasted vacancy.

**Setup.** 169k Djinni postings (22.8% positive), with a stratified 80/20 split. Features are
TF-IDF 1-2-grams (up to 200k). The model is logistic regression with balanced class weights.

| | ROC AUC | F1 (positive class) |
|---|---|---|
| Full model, test set (n = 33,856) | **0.923** | 0.730 (precision 0.67, recall 0.80) |
| English postings (n = 28,375) | 0.921 | |
| Ukrainian postings (n = 5,481) | 0.906 | |
| **Ablation:** description only, seniority words and all numbers / "years" masked | 0.868 | 0.637 |

The strongest words are what one would expect ("junior", "trainee", "intern", "рік досвіду"
vs "senior", "years", "років", "lead"). The **ablation** answers whether the model only reads
"junior" and "3+ years". With all such cues removed, AUC drops to 0.87, not to 0.5. The rest of
the text (tasks, stack, tone, words like "coordinator", "sourcer", "associate") still carries
most of the signal. The model works almost as well on Ukrainian text, which is only 16% of the
training data.

### 6.3 Job profiles

**Method.** Each posting's skills are a multi-hot vector, IDF-weighted, without the near-universal
soft skills. K-Means was run for k = 8…20 and k chosen by silhouette on a 15k sample.

**Result.** The best was **k = 20 (silhouette 0.16)**, giving readable profiles. Examples:

- "Python / AWS / Docker" (30k postings: DevOps, Python, Data Science);
- "Manual testing / Agile / Test automation" (9k, QA);
- "Photoshop / Figma / UI/UX" (5k, design);
- "PPC / Google Analytics / SEO" (3k, marketing).

The app uses the closest profile to suggest the next skills to learn. The silhouette was still
rising at k = 20, and its absolute value is low. Real jobs overlap, so the profiles are a useful
grouping, not sharp categories.

## 7. Limitations

- **Two sources from different years.** Djinni 2020-23 and DOU 2026 are compared as two
  snapshots. Work.ua and Robota.ua block automated clients, so non-IT jobs are under-covered.
- **DOU is one snapshot** (4,336 postings). Repeated pipeline runs would build a time series.
- **Salaries** come only from the 18% of DOU postings that publish one, and those skew junior.
  UAH is converted at a fixed 41.5 per USD.
- **Skills** come from a fixed dictionary of 93 patterns; anything outside it is invisible.
- **Associations, not causes.** Skill premiums and model "salary effects" describe postings.
  They do not show what learning a skill would do for one person.

## 8. Main findings

1. English and communication matter more than any single technology. Technical skills come in
   stable stacks (lift 10-38).
2. About **one posting in four (2020-23) and one in seven (2026)** is open to someone with ≤ 1
   year of experience. Only **one in 27** explicitly invites students. The most open fields are
   support, sales, recruiting and lead generation, not development.
3. A beginner can expect about **$1,150/month** (95% CI 1,025-1,348). The overall remote premium
   disappears at entry level, where remote jobs pay less.
4. The ML models beat simple baselines clearly:
   - salary MAE −17%, with a calibrated 80% range;
   - beginner classifier AUC 0.92, and 0.87 with no explicit cues.

   This makes them usable inside the Junior Compass app.
