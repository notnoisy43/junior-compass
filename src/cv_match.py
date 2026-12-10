"""CV -> top-N live DOU vacancies.

Score = 0.6 * idf-weighted skill cosine + 0.4 * TF-IDF cosine (CV text vs title + description),
multiplied by a seniority penalty for postings that ask for more experience than the candidate has.
Usage: python src/cv_match.py path/to/cv.pdf [exp_bucket 0|2|4|6]
"""
import re
import sys
from io import BytesIO

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

from skills import SKILLS

PATTERNS = {k: re.compile(p) for k, p in SKILLS.items()}
PATTERNS["TypeScript"] = re.compile(PATTERNS["TypeScript"].pattern + r"|(?<![a-z0-9+#])ts(?![a-z0-9+#])")  # "TS" in CVs
GENERIC = {"English", "Communication", "Teamwork"}  # in nearly every CV and posting: no signal
MAX_PDF_BYTES = 10 * 1024 * 1024


def pdf_to_text(data: bytes) -> str:
    if len(data) > MAX_PDF_BYTES:
        raise ValueError("PDF is larger than 10 MB")
    text = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(data)).pages)
    text = re.sub(r"\b(?:[A-Z] ){3,}[A-Z]\b", lambda m: m.group().replace(" ", ""), text)  # "S K I L L S" -> "SKILLS"
    if len(text.strip()) < 50:
        raise ValueError("No text found in the PDF (scanned image?). Paste the text instead.")
    return text


def cv_skills(text: str) -> list:
    t = text.lower()
    return sorted(k for k, p in PATTERNS.items() if p.search(t))


def guess_exp(text: str) -> int:
    """Experience bucket used by the dataset (0, 2, 4, 6) from '3 years of experience' style mentions."""
    t = text.lower()
    if re.search(r"student|студент|bachelor|бакалавр", t) and not re.search(r"\d+\+?\s*(?:years|роки|років)", t):
        return 0
    yrs = [int(y) for y in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs|роки|років|рок)", t)]
    y = max(yrs, default=0)
    return 0 if y < 1 else 2 if y < 3 else 4 if y < 5 else 6


def match(cv_text: str, skills: list, exp: int, jobs: pd.DataFrame, n: int = 10, remote_only=False, city=None):
    jobs = jobs.reset_index(drop=True)
    names = list(SKILLS)
    S = np.zeros((len(jobs), len(names)))
    idx = {s: i for i, s in enumerate(names)}
    for r, sk in enumerate(jobs["skills"]):
        for s in sk:
            S[r, idx[s]] = 1
    idf = np.log((1 + len(jobs)) / (1 + S.sum(0))) + 1
    c = np.array([idf[idx[s]] if s in skills and s not in GENERIC else 0.0 for s in names])
    W = S * idf
    skill_cos = W @ c / (np.linalg.norm(W, axis=1) * np.linalg.norm(c) + 1e-9)

    docs = (jobs["title"].fillna("") + " ") * 3 + jobs["description"].fillna("")
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english", max_features=40000)
    D = vec.fit_transform(docs)
    text_cos = (D @ vec.transform([cv_text]).T).toarray().ravel()

    score = 0.6 * skill_cos / (skill_cos.max() or 1) + 0.4 * text_cos / (text_cos.max() or 1)
    score *= 0.6 ** np.maximum(0, (jobs["exp_years"].to_numpy() - exp) / 2)  # asks for more than the CV shows
    if exp == 0:
        score *= np.where(jobs["entry_level"], 1.15, 1.0)
    ok = np.ones(len(jobs), bool)
    if remote_only:
        ok &= jobs["remote"].to_numpy()
    if city:
        ok &= jobs["cities"].apply(lambda l: city in l).to_numpy()
    top = np.argsort(-np.where(ok, score, -1))[:n]
    top = [i for i in top if ok[i]]
    out = jobs.loc[top, ["title", "company", "category", "cities_raw", "salary_raw", "exp_years", "published", "url"]].copy()
    out["match"] = (score[top] / (score[top[0]] if top else 1) * 100).round()
    mine = set(skills)
    out["you_have"] = [", ".join(s for s in jobs["skills"][i] if s in mine) for i in top]
    out["you_lack"] = [", ".join(s for s in jobs["skills"][i] if s not in mine) for i in top]
    return out.reset_index(drop=True)


# Free official / well-known starting points. Any skill not listed falls back to search links.
COURSES = {
    "Python": "https://www.freecodecamp.org/learn/scientific-computing-with-python/",
    "SQL": "https://sqlbolt.com/", "PostgreSQL": "https://www.postgresqltutorial.com/",
    "Git": "https://git-scm.com/book/en/v2", "Docker": "https://docs.docker.com/get-started/",
    "Kubernetes": "https://kubernetes.io/docs/tutorials/", "Node.js": "https://nodejs.org/en/learn",
    "React": "https://react.dev/learn", "Redux": "https://redux.js.org/tutorials/essentials/part-1-overview-concepts",
    "TypeScript": "https://www.typescriptlang.org/docs/handbook/intro.html", "GraphQL": "https://graphql.org/learn/",
    "MongoDB": "https://learn.mongodb.com/", "Redis": "https://university.redis.io/",
    "AWS": "https://aws.amazon.com/training/digital/", "Django": "https://docs.djangoproject.com/en/stable/intro/tutorial01/",
    "Vue": "https://vuejs.org/tutorial/", "Angular": "https://angular.dev/tutorials",
    "Next.js": "https://nextjs.org/learn", "Spring": "https://spring.io/guides", "Linux": "https://linuxjourney.com/",
    "CI/CD": "https://docs.github.com/en/actions/learn-github-actions", "Kafka": "https://developer.confluent.io/courses/",
    "FastAPI": "https://fastapi.tiangolo.com/tutorial/", "Flask": "https://flask.palletsprojects.com/en/stable/tutorial/",
    "HTML/CSS": "https://www.freecodecamp.org/learn/2022/responsive-web-design/",
    "JavaScript": "https://javascript.info/", "Airflow": "https://airflow.apache.org/docs/apache-airflow/stable/tutorial/index.html",
    "Spark": "https://spark.apache.org/docs/latest/quick-start.html", "Terraform": "https://developer.hashicorp.com/terraform/tutorials",
    "Pandas": "https://pandas.pydata.org/docs/getting_started/intro_tutorials/index.html",
}


def learning_plan(res: pd.DataFrame) -> str:
    """Markdown with every skill missing from the matched vacancies (most demanded first) + free learning links."""
    need = pd.Series([s for x in res["you_lack"] for s in x.split(", ") if s and s not in GENERIC]).value_counts()
    one = len(res) == 1
    out = [f"# Skills to learn for: {res['title'].iloc[0]} ({res['company'].iloc[0]})\n\n{res['url'].iloc[0]}\n" if one else
           f"# Skills to learn\n\nMissing skills across your top {len(res)} matched vacancies, most requested first.\n"]
    for skill, k in need.items():
        q = skill.replace(" ", "+")
        out.append(f"## {skill}\n" if one else f"## {skill} (needed in {k} of {len(res)} vacancies)\n")
        if skill in COURSES:
            out.append(f"- Free course / docs: {COURSES[skill]}")
        out.append(f"- YouTube: https://www.youtube.com/results?search_query={q}+full+course+for+beginners")
        out.append(f"- Search: https://www.google.com/search?q=free+{q}+course+for+beginners\n")
    if need.empty:
        out.append("You already have every skill listed.")
    return "\n".join(out)


if __name__ == "__main__":
    from config import CLEAN
    txt = pdf_to_text(open(sys.argv[1], "rb").read())
    sk = cv_skills(txt)
    e = int(sys.argv[2]) if len(sys.argv) > 2 else guess_exp(txt)
    print("skills:", sk, "| exp bucket:", e)
    res = match(txt, sk, e, pd.read_parquet(CLEAN / "dou.parquet"))
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(res[["match", "title", "company", "exp_years", "you_lack", "url"]].to_string())
