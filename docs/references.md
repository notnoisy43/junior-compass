# References and data sources

## Data

1. **DOU Jobs**, public vacancy listings and vacancy pages, https://jobs.dou.ua/vacancies/ ,
   scraped 29 Nov - 1 Dec 2026 by `src/ingest_dou.py` (1 request/s, pages allowed by
   https://jobs.dou.ua/robots.txt, identifying User-Agent). Used for non-commercial educational research.
2. **lang-uk, Djinni recruitment dataset (English job descriptions)**,
   https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english
3. **lang-uk, Djinni recruitment dataset (Ukrainian job descriptions)**,
   https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-ukrainian
   Both: Drushchak N., Romanyshyn M. et al., *Introducing the Djinni Recruitment Dataset: A Corpus of
   Anonymized CVs and Job Postings*, UNLP 2024 workshop, ACL Anthology.
4. **DOU salary surveys**, https://jobs.dou.ua/salaries/ , mentioned in the proposal as a reference
   for checking our salary numbers. We compared against it by hand only; it is not ingested.
5. Exchange rate: a fixed 41.5 UAH per USD (approximate National Bank of Ukraine rate, Nov 2026),
   https://bank.gov.ua/en/markets/exchangerates
6. **Work.ua** (https://www.work.ua/jobs/) and **Robota.ua** (https://robota.ua/) were planned in the
   proposal and **not used**: both answer automated clients with HTTP 403 / a Cloudflare challenge.

## Software

| Library | Use |
|---|---|
| Apache Spark / PySpark 4 | cleaning, skill extraction, aggregates |
| pandas, PyArrow | Parquet I/O, analysis |
| requests, Beautiful Soup 4, lxml | scraping |
| SciPy, statsmodels | Kruskal-Wallis, Mann-Whitney U, Spearman, two-proportion z-tests, OLS |
| scikit-learn | TF-IDF, logistic regression, K-Means, metrics |
| LightGBM | salary model and quantile models |
| matplotlib, Plotly | report figures, app charts |
| Streamlit | the data product |
| pytest | unit tests |

## Methods

- Ke G. et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Koenker R., Bassett G., *Regression Quantiles*, Econometrica 46(1), 1978 (quantile loss behind the salary range).
- Romano Y., Patterson E., Candès E., *Conformalized Quantile Regression*, NeurIPS 2019 (calibrated salary ranges).
- Rousseeuw P., *Silhouettes: a graphical aid to the interpretation and validation of cluster analysis*, 1987.
- Efron B., Tibshirani R., *An Introduction to the Bootstrap*, 1993 (confidence intervals for medians).

## AI assistance

See the "Use of AI assistants" section of the README.
