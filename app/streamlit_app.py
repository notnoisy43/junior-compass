"""Junior Compass - data product on top of the UA job-market pipeline.

Run: streamlit run app/streamlit_app.py
Reads only the gold/clean layers and the trained models (no scraping at runtime).
"""
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import CLEAN, GOLD, MODELS, REPORTS  # noqa: E402
from cv_match import cv_skills, guess_exp, learning_plan, match, pdf_to_text  # noqa: E402
from ml import salary_features  # noqa: E402
from skills import ENTRY_PATTERN, SKILLS  # noqa: E402

st.set_page_config(page_title="Junior Compass - UA job market", page_icon="🧭", layout="wide")
PATTERNS = {k: re.compile(p) for k, p in SKILLS.items()}
CITY_COORDS = {"Київ": (50.45, 30.52), "Львів": (49.84, 24.03), "Харків": (49.99, 36.23), "Дніпро": (48.46, 35.05),
               "Одеса": (46.48, 30.73), "Вінниця": (49.23, 28.47), "Івано-Франківськ": (48.92, 24.71),
               "Ужгород": (48.62, 22.29), "Запоріжжя": (47.84, 35.14), "Тернопіль": (49.55, 25.59),
               "Чернівці": (48.29, 25.94), "Луцьк": (50.75, 25.33), "Рівне": (50.62, 26.25),
               "Житомир": (50.25, 28.66), "Хмельницький": (49.42, 26.99), "Полтава": (49.59, 34.55),
               "Черкаси": (49.44, 32.06), "Суми": (50.91, 34.80), "Чернігів": (51.50, 31.29),
               "Миколаїв": (46.98, 31.99), "Кропивницький": (48.51, 32.26), "Херсон": (46.64, 32.62)}
EXP_LABEL = {0: "< 1 year", 2: "1-3 years", 4: "3-5 years", 6: "5+ years"}


def extract_skills(text):
    t = (text or "").lower()
    return sorted(k for k, p in PATTERNS.items() if p.search(t))


@st.cache_data
def load_data():
    dou = pd.read_parquet(CLEAN / "dou.parquet")
    dj = pd.read_parquet(CLEAN / "djinni.parquet", columns=["category", "skills", "entry_level", "exp_years",
                                                            "month", "english_level"])
    gold = {n: pd.read_parquet(GOLD / f"{n}.parquet") for n in
            ["skill_by_category", "djinni_monthly", "entry_by_category", "salary_by_city", "salary_by_cat_exp",
             "postings_by_city"]}
    metrics = json.loads((REPORTS / "ml_metrics.json").read_text(encoding="utf-8"))
    return dou, dj, gold, metrics


@st.cache_resource
def load_models():
    return (joblib.load(MODELS / "salary_model.joblib"), joblib.load(MODELS / "junior_classifier.joblib"),
            joblib.load(MODELS / "job_profiles.joblib"))


def predict_salary(sal, category, exp, cities, remote, skills, title=""):
    row = pd.DataFrame([{"title": title, "exp_years": exp, "remote": remote, "abroad": False,
                         "cities": cities, "skills": skills, "category": category}])
    X = salary_features(row, sal["categories"])[sal["columns"]]
    q = sal.get("conformal_q_log", 0.0)  # calibration so the 80% range really holds ~80%
    lo, med, hi = (float(sal[k].predict(X)[0]) for k in ("q10", "median", "q90"))
    return float(np.exp(lo - q)), float(np.exp(med)), float(np.exp(hi + q))


def nearest_profile(prof, skills):
    v = np.array([1.0 if n in skills else 0.0 for n in prof["names"]]) * prof["idf"]
    if v.sum() == 0:
        return None
    v = v / np.linalg.norm(v)
    return int(prof["km"].predict(v.reshape(1, -1))[0])


dou, dj, gold, metrics = load_data()
sal_m, jun_m, prof_m = load_models()
categories = sorted(dou["category"].dropna().unique())

st.title("🧭 Junior Compass")
st.caption(f"Ukrainian job market from {len(dj):,} Djinni postings (2020-2023) and {len(dou):,} live DOU postings "
           f"(scraped {dou['published'].max()}). Built for students looking for their first job.")
tabs = st.tabs(["📊 Market", "💰 Salaries", "🎓 Entry-level jobs", "🔍 Vacancy checker", "🧠 Skill planner",
                "📄 CV → Top 10 jobs", "ℹ️ Models"])

# ------------------------------------------------------------------ market
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Postings analysed", f"{len(dj) + len(dou):,}")
    c[1].metric("Beginner postings (DOU)", f"{dou['entry_level'].mean():.1%}",
                help="Asks for at most 1 year of experience, or explicitly mentions students / interns / "
                     "no experience")
    c[2].metric("Publish a salary (DOU)", f"{dou['salary_usd'].notna().mean():.1%}")
    c[3].metric("Median salary, <1y exp.", f"${dou.loc[dou.exp_years == 0, 'salary_usd'].median():,.0f}")
    src = st.radio("Source", ["djinni", "dou"], horizontal=True,
                   format_func=lambda s: {"djinni": "Djinni 2020-23 (large)", "dou": "DOU now (live)"}[s])
    sbc = gold["skill_by_category"].query("source == @src")
    cats_src = sbc.groupby("category")["postings"].first().sort_values(ascending=False)
    cat = st.selectbox("Field", ["All fields"] + cats_src.index.tolist())
    if cat == "All fields":
        top = sbc.groupby("skill")["count"].sum().div(cats_src.sum()).sort_values().tail(20)
    else:
        top = sbc.query("category == @cat").set_index("skill")["share"].sort_values().tail(20)
    fig = px.bar(top, orientation="h", labels={"value": "share of postings", "index": ""})
    fig.update_layout(showlegend=False, height=520, xaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    m = gold["djinni_monthly"].groupby("month").agg(postings=("postings", "sum")).reset_index()
    st.plotly_chart(px.line(m, x="month", y="postings", title="Djinni postings per month"),
                    width="stretch")

# ------------------------------------------------------------------ salaries
with tabs[1]:
    paid = dou[dou["salary_usd"].notna()]
    st.info(f"Only {len(paid):,} of {len(dou):,} DOU postings ({len(paid) / len(dou):.0%}) publish a salary, "
            "so treat small groups with care.")
    city = gold["salary_by_city"].dropna()
    city = city[city["city"].isin(CITY_COORDS)]
    city["lat"] = city["city"].map(lambda c: CITY_COORDS[c][0])
    city["lon"] = city["city"].map(lambda c: CITY_COORDS[c][1])
    a, b = st.columns(2)
    fig = px.scatter_geo(city, lat="lat", lon="lon", size="n", color="median_usd", hover_name="city",
                         color_continuous_scale="Blues", title="Median salary by city (USD, DOU)")
    fig.update_geos(center={"lat": 48.5, "lon": 31.2}, projection_scale=5.5, showcountries=True)
    a.plotly_chart(fig, width="stretch")
    paid = paid.assign(experience=paid["exp_years"].map(EXP_LABEL))
    b.plotly_chart(px.box(paid, x="experience", y="salary_usd", points=False,
                          category_orders={"experience": list(EXP_LABEL.values())},
                          title="Salary by experience (USD)"), width="stretch")
    t = gold["salary_by_cat_exp"].query("n >= 5").assign(experience=lambda d: d.exp_years.map(EXP_LABEL))
    st.plotly_chart(px.bar(t.sort_values("median_usd"), x="median_usd", y="category", color="experience",
                           barmode="group", orientation="h", height=700,
                           title="Median salary by field and experience (groups with n >= 5)"),
                    width="stretch")

# ------------------------------------------------------------------ entry level
with tabs[2]:
    st.subheader("Where the live postings are")
    pc = gold["postings_by_city"]
    pc = pc[pc["city"].isin(CITY_COORDS)].copy()
    pc["lat"] = pc["city"].map(lambda c: CITY_COORDS[c][0])
    pc["lon"] = pc["city"].map(lambda c: CITY_COORDS[c][1])
    other = gold["postings_by_city"].query("city in ['Віддалено', 'За кордоном']").set_index("city")["postings"]
    m1, m2 = st.columns([2, 1])
    fig = px.scatter_geo(pc, lat="lat", lon="lon", size="postings", color="entry_share", hover_name="city",
                         hover_data={"postings": True, "entry_share": ":.0%", "lat": False, "lon": False},
                         color_continuous_scale="Viridis", size_max=45,
                         title="DOU postings by city (size = postings, colour = share for beginners)")
    fig.update_geos(center={"lat": 48.7, "lon": 31.2}, projection_scale=5.5, showcountries=True,
                    showsubunits=True, resolution=50)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0), coloraxis_colorbar_tickformat=".0%")
    m1.plotly_chart(fig, width="stretch")
    m2.dataframe(pc.sort_values("postings", ascending=False)[["city", "postings", "entry_share"]].head(12),
                 hide_index=True, column_config={"entry_share": st.column_config.ProgressColumn(
                     "beginner share", format="percent", min_value=0, max_value=1)})
    m2.caption(f"Plus {int(other.get('Віддалено', 0)):,} remote-only and {int(other.get('За кордоном', 0)):,} "
               "abroad-only postings. A posting with several cities is counted in each.")

    st.subheader("Live postings for students and beginners")
    e = dou[dou["entry_level"]]
    f1, f2, f3 = st.columns(3)
    fc = f1.multiselect("Field", sorted(e["category"].unique()))
    fcity = f2.selectbox("City", ["Any"] + sorted({c for l in e["cities"] for c in l}))
    frem = f3.checkbox("Remote only")
    fstud = f3.checkbox("Explicitly mentions students / interns / no experience")
    if fc:
        e = e[e["category"].isin(fc)]
    if fcity != "Any":
        e = e[e["cities"].apply(lambda l: fcity in l)]
    if frem:
        e = e[e["remote"]]
    if fstud:
        e = e[e["student_friendly"]]
    st.write(f"{len(e)} postings")
    show = e[["published", "title", "company", "category", "cities_raw", "salary_raw", "url"]] \
        .sort_values("published", ascending=False)
    st.dataframe(show, width="stretch", hide_index=True,
                 column_config={"url": st.column_config.LinkColumn("link")})
    eb = gold["entry_by_category"].query("source == 'djinni' and postings >= 500").sort_values("entry_share")
    st.plotly_chart(px.bar(eb, x="entry_share", y="category", orientation="h", height=650,
                           title="Which fields hire beginners most often (Djinni 2020-23, share of postings)")
                    .update_layout(xaxis_tickformat=".0%"), width="stretch")

# ------------------------------------------------------------------ vacancy checker
with tabs[3]:
    st.subheader("Paste a vacancy: how realistic is it for a beginner, and what does it pay?")
    txt = st.text_area("Vacancy text (title + description, English or Ukrainian)", height=220,
                       value="Junior Python Developer. We are looking for a student or graduate with basic "
                             "knowledge of Python, SQL and Git. Experience with Django is a plus. "
                             "Remote work, mentoring, English Intermediate.")
    c1, c2, c3 = st.columns(3)
    cat_in = c1.selectbox("Field", categories, index=categories.index("Python") if "Python" in categories else 0)
    city_in = c2.selectbox("City", ["Київ", "Львів", "Харків", "Дніпро", "Одеса", "other / none"])
    rem_in = c3.checkbox("Remote", value=True)
    if st.button("Analyse", type="primary") and txt.strip():
        p = float(jun_m["clf"].predict_proba(jun_m["vec"].transform([txt.lower()]))[0, 1])
        sk = extract_skills(txt)
        exp_guess = 0 if p > 0.5 else 2
        lo, med, hi = predict_salary(sal_m, cat_in, exp_guess, [city_in] if city_in != "other / none" else [],
                                     rem_in, sk, title=txt.split(".")[0])
        k1, k2, k3 = st.columns(3)
        k1.metric("Beginner-friendly probability", f"{p:.0%}")
        k2.metric("Expected salary (median)", f"${med:,.0f}")
        k3.metric("80% range", f"${lo:,.0f} - ${hi:,.0f}")
        st.write("**Skills found:** " + (", ".join(sk) if sk else "none recognised"))
        if re.search(ENTRY_PATTERN, txt.lower()):
            st.success("The text explicitly mentions students / interns / no experience.")
        pid = nearest_profile(prof_m, sk)
        if pid is not None:
            pr = prof_m["profiles"][pid]
            st.write(f"**Job profile:** {pr['name']} ({pr['size']:,} similar postings; "
                     f"{pr['entry_share']:.0%} of them open to beginners)")
        st.caption(f"Salary assumes experience '{EXP_LABEL[exp_guess]}' based on the beginner probability.")

# ------------------------------------------------------------------ skill planner
with tabs[4]:
    st.subheader("I know these skills. What should I learn next?")
    mine = st.multiselect("Your skills", sorted(SKILLS), default=["Python", "SQL", "Git"])
    c1, c2 = st.columns(2)
    cat_p = c1.selectbox("Target field", categories, index=categories.index("Python") if "Python" in categories else 0,
                         key="cat_p")
    exp_p = c2.select_slider("Your experience", options=list(EXP_LABEL), format_func=EXP_LABEL.get)
    pid = nearest_profile(prof_m, mine)
    if pid is None:
        st.warning("Pick at least one technical skill.")
    else:
        pr = prof_m["profiles"][pid]
        st.write(f"Closest job profile: **{pr['name']}** - typical fields: {', '.join(pr['top_categories'])}; "
                 f"{pr['size']:,} postings, {pr['entry_share']:.0%} beginner-friendly.")
        base = predict_salary(sal_m, cat_p, exp_p, ["Київ"], True, mine)[1]
        rows = []
        for skill, share in pr["skill_share"].items():
            if skill in mine:
                continue
            new = predict_salary(sal_m, cat_p, exp_p, ["Київ"], True, mine + [skill])[1]
            rows.append({"skill": skill, "in % of profile postings": share, "salary effect (model), USD": new - base})
        rec = pd.DataFrame(rows).head(10)
        st.metric("Estimated salary now (remote/Kyiv)", f"${base:,.0f}")
        st.dataframe(rec.style.format({"in % of profile postings": "{:.0%}",
                                       "salary effect (model), USD": "{:+,.0f}"}),
                     width="stretch", hide_index=True)
        st.caption("Skills are ranked by how often they appear in your profile's postings. The salary effect is "
                   "what the model predicts, not a causal effect.")

# ------------------------------------------------------------------ models
with tabs[6]:
    s = metrics["salary"]
    j = metrics["junior_classifier"]
    st.markdown(f"""
**Salary model** (LightGBM, {s['n']} DOU postings with salary, 5-fold CV)
- MAE **${s['model_MAE_usd']:,.0f}** vs baseline (median of field x experience) ${s['baseline_MAE_usd']:,.0f}
- R² on log salary **{s['model_R2_log']:.2f}** vs baseline {s['baseline_R2_log']:.2f}
- raw quantile models put only {s['interval_80_coverage_cv']:.0%} of held-out salaries inside the "80%" range;
  after conformal calibration the range shown in the app covers **{s['interval_80_coverage_cv_conformal']:.0%}**
  (median width ${s['interval_80_median_width_usd_conformal']:,.0f})

**Beginner-friendly classifier** (TF-IDF + logistic regression, {j['n_train']:,} train / {j['n_test']:,} test Djinni postings)
- ROC-AUC **{j['roc_auc']:.3f}**, F1 {j['f1']:.2f} (positive class = accepts ≤ 1 year of experience, {j['positive_share']:.0%} of postings)
- without explicit cues (words like junior/senior and every number masked): ROC-AUC {j['ablation_no_explicit_cues']['roc_auc']:.3f},
  so the model also reads the tasks and stack, not only "1 year of experience"

**Job profiles**: K-Means on skill vectors, k = {metrics['profiles']['best_k']} picked by silhouette.
""")
    fig_path = REPORTS / "figures" / "08_salary_model.png"
    if fig_path.exists():
        st.image(str(fig_path))
    st.json(s["top_features_gain"], expanded=False)
    st.markdown("**Limitations.** Salaries come from the ~1 in 5 DOU postings that publish one; Djinni history "
                "ends in 2023; the skill dictionary is keyword-based and misses unusual wording. The salary "
                "effect of a skill is a model prediction, not a causal effect.")

# ------------------------------------------------------------------ CV matcher
with tabs[5]:
    st.subheader("Upload your CV (PDF): get the 10 best-matching live vacancies")
    st.caption("Matches your skills and CV text against the live DOU postings. The file is processed in memory and not stored.")
    up = st.file_uploader("CV as PDF", type="pdf")
    if up:
        try:
            cv_txt = pdf_to_text(up.getvalue())
        except Exception as ex:  # corrupt / scanned / too large PDF
            st.error(f"Could not read this PDF: {ex}")
            st.stop()
        c1, c2 = st.columns([3, 1])
        my = c1.multiselect("Skills found in your CV (edit if something is missing)", sorted(SKILLS),
                            default=cv_skills(cv_txt))
        exp_c = c2.select_slider("Your experience", options=list(EXP_LABEL), value=guess_exp(cv_txt),
                                 format_func=EXP_LABEL.get, key="exp_cv")
        f1, f2 = st.columns(2)
        cv_remote = f1.checkbox("Remote only", key="cv_remote")
        cv_city = f2.selectbox("City", ["Any"] + sorted({c for l in dou["cities"] for c in l}), key="cv_city")
        if not my:
            st.warning("No known skills found. Add some above.")
        else:
            res = match(cv_txt, my, exp_c, dou, 10, cv_remote, None if cv_city == "Any" else cv_city)
            st.write(f"**Top {len(res)} vacancies** (scraped {dou['published'].max()}; a posting may be closed by now)")
            st.dataframe(res.rename(columns={"cities_raw": "city", "salary_raw": "salary", "exp_years": "min. exp (y)",
                                             "you_have": "you have", "you_lack": "you lack"}),
                         width="stretch", hide_index=True,
                         column_config={"url": st.column_config.LinkColumn("link", display_text="open"),
                                        "match": st.column_config.ProgressColumn("match", min_value=0, max_value=100,
                                                                                 format="%d")})
            st.markdown("**Skills you lack, per vacancy** (download a list with free courses)")
            for i, r in res.iterrows():
                a, b = st.columns([4, 1])
                a.write(f"{i + 1}. [{r['title']}]({r['url']}), {r['company']}: "
                        f"{r['you_lack'] or 'nothing missing'}")
                b.download_button("⬇ Download", learning_plan(res.iloc[[i]]), key=f"dl{i}",
                                  file_name=f"skills_{i + 1}_{re.sub(r'[^A-Za-z0-9]+', '_', r['company'])[:30]}.md",
                                  mime="text/markdown", disabled=not r["you_lack"])
            st.download_button("⬇ Download skills I lack for all 10 + free courses (.md)", learning_plan(res),
                               file_name="skills_to_learn.md", mime="text/markdown")
            st.caption("Match is relative to the best result (100). It mixes idf-weighted skill overlap (60%) and "
                       "TF-IDF similarity of your CV to the posting (40%), and is reduced for postings that ask "
                       "for more experience than you selected.")
