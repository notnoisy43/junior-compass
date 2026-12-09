"""Machine-learning layer (main part of the data product).

Three models, all trained on the clean (silver) layer:

1. Salary model (DOU postings with a published salary)
   LightGBM on log(salary): experience, category, city, remote, seniority words in
   the title and skill flags. Quantile models (10/50/90%) give a salary range.
   Compared with a baseline = median salary of the same category x experience.

2. Junior-accessibility classifier (Djinni, ~169k postings)
   TF-IDF (word 1-2 grams) + logistic regression on title+description,
   target = posting accepts <= 1 year of experience. Lets a student paste any
   vacancy text and see how realistic it is to apply.

3. Job profiles (Djinni)
   K-Means on skill vectors (TF-IDF-weighted multi-hot) -> typical job profiles,
   used to recommend "next skills to learn" for a given skill set.

Run: python src/ml.py   -> models/*.joblib, reports/ml_metrics.json
"""
import json
import re

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, f1_score, mean_absolute_error, r2_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from config import CLEAN, GOLD, MODELS, REPORTS
from skills import SKILLS

SEED = 42
ALL_SKILLS = sorted(SKILLS)
TOP_CITIES = ["Київ", "Львів", "Харків", "Дніпро", "Одеса", "Вінниця", "Івано-Франківськ", "Ужгород"]
SENIORITY = {"junior": r"junior|intern|trainee|молодш|стаж", "middle": r"middle|mid-level",
             "senior": r"senior|старш|sr\.", "lead": r"lead|head|principal|architect|chief|cto|director|керівник"}


# ------------------------------------------------------------ salary
def salary_features(df: pd.DataFrame, categories=None) -> pd.DataFrame:
    title = df["title"].fillna("").str.lower()
    X = pd.DataFrame(index=df.index)
    X["exp_years"] = df["exp_years"].astype(float)
    X["remote"] = df["remote"].astype(int)
    X["abroad"] = df["abroad"].astype(int)
    for k, p in SENIORITY.items():
        X[f"title_{k}"] = title.str.contains(p, regex=True).astype(int)
    cities = df["cities"].apply(lambda c: list(c) if c is not None else [])
    for c in TOP_CITIES:
        X[f"city_{c}"] = cities.apply(lambda l: int(c in l))
    sk = df["skills"].apply(lambda s: set(s) if s is not None else set())
    X = pd.concat([X, pd.DataFrame({f"skill_{s}": sk.apply(lambda l, s=s: int(s in l)) for s in ALL_SKILLS},
                                   index=df.index)], axis=1)
    X["n_skills"] = sk.apply(len)
    cats = categories if categories is not None else sorted(df["category"].dropna().unique())
    X["category"] = pd.Categorical(df["category"], categories=cats)
    return X


def train_salary(metrics):
    dou = pd.read_parquet(CLEAN / "dou.parquet")
    df = dou[dou["salary_usd"].notna()].reset_index(drop=True)
    print(f"salary model: {len(df)} postings with salary")
    cats = sorted(df["category"].dropna().unique())
    X, y = salary_features(df, cats), np.log(df["salary_usd"].values)
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=10,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=SEED, verbose=-1)

    # 5-fold CV vs. baseline (median of the same category x experience in the training fold)
    pred, base = np.zeros(len(df)), np.zeros(len(df))
    lo, hi = np.zeros(len(df)), np.zeros(len(df))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        m = lgb.LGBMRegressor(**params).fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
        lo[te] = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        hi[te] = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **params).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        tr_df = df.iloc[tr].assign(ly=y[tr])
        med = tr_df.groupby(["category", "exp_years"])["ly"].median()
        cat_med = tr_df.groupby("category")["ly"].median()
        for i in te:
            key = (df.at[i, "category"], df.at[i, "exp_years"])
            base[i] = med.get(key, cat_med.get(key[0], np.median(y[tr])))
    yt = df["salary_usd"].values
    scores = np.maximum(lo - y, y - hi)
    cq = float(np.quantile(scores, min(1.0, np.ceil((len(y) + 1) * 0.8) / len(y))))
    metrics["salary"] = {
        "n": int(len(df)),
        "model_MAE_usd": float(mean_absolute_error(yt, np.exp(pred))),
        "baseline_MAE_usd": float(mean_absolute_error(yt, np.exp(base))),
        "model_R2_log": float(r2_score(y, pred)), "baseline_R2_log": float(r2_score(y, base)),
        "model_MAPE": float(np.mean(np.abs(np.exp(pred) - yt) / yt)),
        "baseline_MAPE": float(np.mean(np.abs(np.exp(base) - yt) / yt)),
        # share of held-out salaries that fall inside the predicted 10-90% range (target: 0.80)
        "interval_80_coverage_cv": float(np.mean((np.exp(lo) <= yt) & (yt <= np.exp(hi)))),
        "interval_80_median_width_usd": float(np.median(np.exp(hi) - np.exp(lo))),
        # conformalized quantile regression (Romano et al., 2019): widen the range by the
        # 80% quantile of out-of-fold conformity scores so the stated coverage is honest
        "conformal_q_log": cq,
        "interval_80_coverage_cv_conformal": float(np.mean((np.exp(lo - cq) <= yt) & (yt <= np.exp(hi + cq)))),
        "interval_80_median_width_usd_conformal": float(np.median(np.exp(hi + cq) - np.exp(lo - cq))),
        "mae_by_exp": {int(e): {"n": int(m.sum()), "model": float(mean_absolute_error(yt[m], np.exp(pred[m]))),
                                "baseline": float(mean_absolute_error(yt[m], np.exp(base[m])))}
                       for e in sorted(df["exp_years"].unique()) for m in [(df["exp_years"] == e).values]},
    }
    salary_figure(yt, np.exp(pred), np.exp(base), df["exp_years"].values)

    final = lgb.LGBMRegressor(**params).fit(X, y)
    quant = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **params).fit(X, y) for q in (0.1, 0.9)}
    imp = pd.Series(final.booster_.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    imp = (imp / imp.sum()).head(25)
    metrics["salary"]["top_features_gain"] = {k: round(float(v), 4) for k, v in imp.items()}
    pd.DataFrame({"actual": yt, "cv_pred": np.exp(pred), "baseline": np.exp(base),
                  "category": df["category"], "exp_years": df["exp_years"]}).to_parquet(GOLD / "salary_cv_predictions.parquet")
    joblib.dump({"median": final, "q10": quant[0.1], "q90": quant[0.9], "conformal_q_log": cq, "categories": cats,
                 "columns": list(X.columns)}, MODELS / "salary_model.joblib")


def salary_figure(yt, pred, base, exp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.scatter(yt, pred, s=6, alpha=0.4, color="#2a6fdb")
    lim = [150, max(yt.max(), pred.max())]
    ax.plot(lim, lim, color="black", lw=0.7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual salary, USD"); ax.set_ylabel("predicted (5-fold CV), USD")
    ax.set_title("Salary model: out-of-fold predictions")
    labels = {0: "<1y", 2: "1-3y", 4: "3-5y", 6: "5y+"}
    es = sorted(set(exp))
    mm = [mean_absolute_error(yt[exp == e], pred[exp == e]) for e in es]
    mb = [mean_absolute_error(yt[exp == e], base[exp == e]) for e in es]
    x = np.arange(len(es))
    axes[1].bar(x - 0.2, mb, 0.4, color="#888888", label="baseline (median field x exp)")
    axes[1].bar(x + 0.2, mm, 0.4, color="#2a6fdb", label="LightGBM")
    axes[1].set_xticks(x, [labels.get(e, e) for e in es])
    axes[1].set_ylabel("MAE, USD"); axes[1].set_title("Error by experience level"); axes[1].legend()
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "08_salary_model.png", dpi=130)
    plt.close()


# ------------------------------------------------------------ junior classifier
# Explicit cues that almost give the label away. The ablation masks them to see how much the
# model learns from the rest of the text (tasks, tech stack, tone).
CUE = re.compile(r"\b(junior|middle|senior|lead|intern\w*|trainee|джуніор|сеньйор|\d+\+?|"
                 r"years?|months?|рок\w*|рік|міс\w*)\b")
def train_junior(metrics, dj):
    text = (dj["title"].fillna("") + " . " + dj["title"].fillna("") + " . " + dj["description"].fillna("")).str.lower()
    y = (dj["exp_years"] <= 1).astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(text, y, test_size=0.2, random_state=SEED, stratify=y)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True)
    A = vec.fit_transform(Xtr)
    clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(A, ytr)
    p = clf.predict_proba(vec.transform(Xte))[:, 1]
    metrics["junior_classifier"] = {
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "positive_share": float(y.mean()),
        "roc_auc": float(roc_auc_score(yte, p)), "f1": float(f1_score(yte, p > 0.5)),
        "report": classification_report(yte, p > 0.5, output_dict=True),
    }
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    metrics["junior_classifier"]["top_junior_terms"] = names[order[-30:]][::-1].tolist()
    metrics["junior_classifier"]["top_senior_terms"] = names[order[:30]].tolist()
    # per-language quality (the dataset is ~84% English, ~16% Ukrainian)
    lang_te = dj["lang"].reindex(Xte.index).values
    metrics["junior_classifier"]["roc_auc_by_lang"] = {
        str(l): {"n": int((lang_te == l).sum()), "auc": float(roc_auc_score(yte[lang_te == l], p[lang_te == l]))}
        for l in pd.unique(lang_te) if (lang_te == l).sum() > 500}
    joblib.dump({"vec": vec, "clf": clf}, MODELS / "junior_classifier.joblib")

    # ablation: description only, with seniority words and every number / "year(s)" masked
    desc = dj["description"].fillna("").str.lower().str.replace(CUE, " ", regex=True)
    Dtr, Dte = desc.loc[Xtr.index], desc.loc[Xte.index]
    vec2 = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True)
    clf2 = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(vec2.fit_transform(Dtr), ytr)
    p2 = clf2.predict_proba(vec2.transform(Dte))[:, 1]
    metrics["junior_classifier"]["ablation_no_explicit_cues"] = {
        "roc_auc": float(roc_auc_score(yte, p2)), "f1": float(f1_score(yte, p2 > 0.5))}


# ------------------------------------------------------------ job profiles
def train_profiles(metrics, dj, k_range=range(8, 21, 2)):
    mlb = MultiLabelBinarizer(classes=ALL_SKILLS)
    M = mlb.fit_transform(dj["skills"].apply(list)).astype(float)
    # drop near-universal soft skills from clustering (they do not separate profiles)
    keep = [i for i, s in enumerate(ALL_SKILLS) if s not in ("English", "Communication", "Teamwork")]
    M = M[:, keep]
    names = [ALL_SKILLS[i] for i in keep]
    idf = np.log(len(M) / (1 + M.sum(0)))
    Z = normalize(M * idf)
    mask = Z.sum(1) > 0
    rng = np.random.default_rng(SEED)
    sample = rng.choice(np.where(mask)[0], 15000, replace=False)
    scores = {}
    for k in k_range:
        km = KMeans(k, n_init=4, random_state=SEED).fit(Z[sample])
        scores[k] = float(silhouette_score(Z[sample], km.labels_, sample_size=5000, random_state=SEED))
    best_k = max(scores, key=scores.get)
    km = KMeans(best_k, n_init=8, random_state=SEED).fit(Z[mask])
    labels = np.full(len(dj), -1)
    labels[mask] = km.labels_
    dj = dj.assign(profile=labels)
    profiles = []
    for c in range(best_k):
        sub = M[labels == c]
        share = sub.mean(0)
        top = [names[i] for i in np.argsort(share)[::-1][:8]]
        d = dj[dj.profile == c]
        profiles.append({"profile": c, "name": " / ".join(top[:3]), "top_skills": top,
                         "skill_share": {names[i]: round(float(share[i]), 3) for i in np.argsort(share)[::-1][:20]},
                         "size": int(len(d)), "top_categories": d["category"].value_counts().head(3).index.tolist(),
                         "entry_share": float(d["entry_level"].mean()), "avg_exp": float(d["exp_years"].mean())})
    metrics["profiles"] = {"silhouette_by_k": scores, "best_k": best_k}
    pd.DataFrame(profiles).to_json(GOLD / "job_profiles.json", orient="records", force_ascii=False, indent=1)
    joblib.dump({"km": km, "names": names, "idf": idf, "profiles": profiles}, MODELS / "job_profiles.joblib")
    return profiles


def main():
    metrics = {}
    dj = pd.read_parquet(CLEAN / "djinni.parquet",
                         columns=["title", "description", "exp_years", "skills", "category", "entry_level", "lang"])
    train_salary(metrics)
    print(json.dumps({k: v for k, v in metrics["salary"].items() if k != "top_features_gain"}, indent=1))
    train_junior(metrics, dj)
    print("junior classifier AUC", round(metrics["junior_classifier"]["roc_auc"], 3))
    profiles = train_profiles(metrics, dj)
    for p in profiles:
        print(p["profile"], p["size"], p["name"], p["top_categories"])
    (REPORTS / "ml_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
