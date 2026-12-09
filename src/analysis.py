"""Exploratory + statistical analysis -> reports/figures/*.png and reports/analysis_stats.json

Run after pipeline_spark.py (uses clean + gold layers).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import CLEAN, FIGURES, GOLD, REPORTS

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 9})
C1, C2, C3 = "#2a6fdb", "#e0a526", "#888888"
OUT = {}


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png")
    plt.close()


def skills_section(dj, dou):
    so = pd.read_parquet(GOLD / "skill_overall.parquet")
    n = {"djinni": len(dj), "dou": len(dou)}
    so["share"] = so.apply(lambda r: r["count"] / n[r["source"]], axis=1)
    piv = so.pivot(index="skill", columns="source", values="share").fillna(0)
    top = piv.sort_values("djinni", ascending=False).head(25)[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    y = np.arange(len(top))
    ax.barh(y + 0.2, top["djinni"], 0.4, color=C1, label=f"Djinni 2020-23 (n={n['djinni']:,})")
    ax.barh(y - 0.2, top["dou"], 0.4, color=C2, label=f"DOU Nov 2026 (n={n['dou']:,})")
    ax.set_yticks(y, top.index)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Share of postings mentioning a skill")
    ax.legend(loc="lower right")
    save("01_top_skills")
    OUT["top_skills_djinni"] = piv["djinni"].sort_values(ascending=False).head(15).round(3).to_dict()
    OUT["top_skills_dou"] = piv["dou"].sort_values(ascending=False).head(15).round(3).to_dict()
    # rank correlation between the two sources: is demand stable over time?
    rho, p = stats.spearmanr(piv["djinni"], piv["dou"])
    OUT["skill_rank_spearman_djinni_vs_dou"] = {"rho": round(rho, 3), "p": float(p)}
    # Skill trend inside ONE source (Djinni), so text length and field mix are comparable:
    # share of postings in 2020-2021 vs 2023, with a two-proportion z-test per skill.
    skill_trend(dj)

    # heatmap: categories x skills (Djinni)
    sc = pd.read_parquet(GOLD / "skill_by_category.parquet").query("source == 'djinni'")
    cats = dj["category"].value_counts().head(16).index
    sk = [s for s in piv.sort_values("djinni", ascending=False).index if s not in ("English", "Communication")][:22]
    hm = sc[sc.category.isin(cats) & sc.skill.isin(sk)].pivot(index="category", columns="skill", values="share") \
        .reindex(index=cats, columns=sk).fillna(0)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(hm.values, cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(sk)), sk, rotation=60, ha="right")
    ax.set_yticks(range(len(cats)), cats)
    fig.colorbar(im, ax=ax, format=matplotlib.ticker.PercentFormatter(1), shrink=0.8)
    ax.set_title("Which skills each field asks for (Djinni, share of postings)")
    save("02_skill_heatmap")

    # co-occurrence lift
    pairs = pd.read_parquet(GOLD / "skill_pairs.parquet")
    cnt = dj["skills"].explode().value_counts()
    pairs["lift"] = pairs["count"] * len(dj) / (pairs["a"].map(cnt) * pairs["b"].map(cnt))
    top_pairs = pairs[pairs["count"] >= 1000].sort_values("lift", ascending=False).head(15)
    OUT["top_skill_pairs_by_lift"] = [f"{r.a} + {r.b} (lift {r.lift:.1f}, n={r['count']})" for _, r in top_pairs.iterrows()]


def skill_trend(dj):
    from statsmodels.stats.proportion import proportions_ztest
    early = dj[dj["published"].dt.year.isin([2020, 2021])]
    late = dj[dj["published"].dt.year == 2023]
    ce, cl = early["skills"].explode().value_counts(), late["skills"].explode().value_counts()
    rows = []
    for sk in sorted(set(ce.index) | set(cl.index)):
        a, b = int(ce.get(sk, 0)), int(cl.get(sk, 0))
        if a + b < 500:
            continue
        p = proportions_ztest([b, a], [len(late), len(early)])[1]
        rows.append({"skill": sk, "share_2020_21": a / len(early), "share_2023": b / len(late), "p": p})
    t = pd.DataFrame(rows)
    t["change_pp"] = (t["share_2023"] - t["share_2020_21"]) * 100
    t = t.sort_values("change_pp")
    OUT["skill_trend_n"] = {"2020_21": int(len(early)), "2023": int(len(late))}
    fmt = lambda d: {r.skill: {"pp": round(r.change_pp, 1), "from": round(r.share_2020_21, 3),
                               "to": round(r.share_2023, 3), "p": float(r.p)} for r in d.itertuples()}
    OUT["skills_growing_2020_21_to_2023"] = fmt(t.tail(10)[::-1])
    OUT["skills_declining_2020_21_to_2023"] = fmt(t.head(10))
    show = pd.concat([t.head(10), t.tail(10)])
    fig, ax = plt.subplots(figsize=(7, 6))
    col = [C3 if p >= 0.05 else (C1 if v > 0 else C2) for v, p in zip(show["change_pp"], show["p"])]
    ax.barh(show["skill"], show["change_pp"], color=col)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("change in share of postings, percentage points")
    ax.set_title(f"Djinni: skills 2020-21 (n={len(early):,}) vs 2023 (n={len(late):,})\n"
                 "blue = growing, orange = declining, grey = n.s. (z-test)", fontsize=9)
    save("07_skill_trend")


def boot_median_ci(x, n=2000, seed=0):
    """95% bootstrap confidence interval for the median."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    meds = np.median(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return [round(float(np.percentile(meds, 2.5)), 0), round(float(np.percentile(meds, 97.5)), 0)]


def trend_section(dj):
    m = dj.groupby("month").agg(postings=("id", "size"), entry=("entry_level", "mean"),
                                exp=("exp_years", "mean")).reset_index()
    m = m[m["postings"] > 200]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(m["month"], m["postings"], color=C1)
    ax.axvline(pd.Timestamp("2022-02-24"), color="crimson", ls="--", lw=1)
    ax.text(pd.Timestamp("2022-03-10"), m["postings"].max() * 0.95, "24 Feb 2022", color="crimson")
    ax.set_ylabel("postings / month", color=C1)
    ax2 = ax.twinx()
    ax2.plot(m["month"], m["exp"], color=C2)
    ax2.set_ylabel("avg required experience, years", color=C2)
    ax.set_title("Djinni: posting volume and required experience over time")
    save("03_trend")
    pre = dj[dj["published"] < pd.Timestamp("2022-02-24")]
    post = dj[dj["published"] >= pd.Timestamp("2022-03-01")]
    OUT["exp_years_pre_war_mean"] = round(pre["exp_years"].mean(), 2)
    OUT["exp_years_post_war_mean"] = round(post["exp_years"].mean(), 2)
    OUT["mannwhitney_exp_pre_vs_post_p"] = float(stats.mannwhitneyu(pre["exp_years"], post["exp_years"]).pvalue)
    OUT["no_exp_share_pre"] = round((pre["exp_years"] == 0).mean(), 4)
    OUT["no_exp_share_post"] = round((post["exp_years"] == 0).mean(), 4)
    OUT["le1y_share_pre"] = round((pre["exp_years"] <= 1).mean(), 4)
    OUT["le1y_share_post"] = round((post["exp_years"] <= 1).mean(), 4)
    OUT["monthly_postings_peak"] = {str(m.loc[m.postings.idxmax(), "month"].date()): int(m.postings.max())}


def entry_section(dj, dou):
    e = pd.read_parquet(GOLD / "entry_by_category.parquet")
    d = e.query("source == 'djinni' and postings >= 500").sort_values("entry_share")
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    axes[0].barh(d["category"], d["entry_share"], color=C1)
    axes[0].set_title("Djinni: beginner postings (<=1y or student/intern)")
    o = e.query("source == 'dou' and postings >= 30").sort_values("entry_share")
    axes[1].barh(o["category"], o["entry_share"], color=C2)
    axes[1].set_title("DOU (Nov 2026): same definition")
    for a in axes:
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save("04_entry_by_category")
    # comparable definitions in both sources (see pipeline_spark.add_entry_flags)
    OUT["entry_share_overall"] = {"djinni": round(dj["entry_level"].mean(), 4), "dou": round(dou["entry_level"].mean(), 4)}
    OUT["le1y_share_overall"] = {"djinni": round((dj["exp_years"] <= 1).mean(), 4),
                                 "dou": round((dou["exp_years"] == 0).mean(), 4)}
    OUT["student_mention_share"] = {"djinni": round(dj["student_friendly"].mean(), 4),
                                    "dou": round(dou["student_friendly"].mean(), 4)}
    OUT["djinni_no_exp_share"] = round((dj["exp_years"] == 0).mean(), 4)
    # military recruitment is a large, very entry-friendly DOU category with no Djinni counterpart
    civ = dou[dou["category"] != "Військова справа"]
    OUT["dou_entry_share_excl_military"] = {"n": int(len(civ)), "entry": round(civ["entry_level"].mean(), 4),
                                            "le1y": round((civ["exp_years"] == 0).mean(), 4)}
    from statsmodels.stats.proportion import proportions_ztest
    OUT["le1y_djinni_vs_dou_p"] = float(proportions_ztest(
        [int((dj["exp_years"] <= 1).sum()), int((dou["exp_years"] == 0).sum())], [len(dj), len(dou)])[1])
    OUT["dou_entry_by_category_top"] = (pd.read_parquet(GOLD / "entry_by_category.parquet")
                                        .query("source == 'dou' and postings >= 30")
                                        .sort_values("entry_share", ascending=False).head(8)
                                        [["category", "postings", "entry_share", "student_share"]]
                                        .round(3).values.tolist())
    OUT["most_entry_friendly_djinni"] = d.tail(6)[["category", "entry_share"]].round(3).values.tolist()
    OUT["english_by_entry"] = pd.crosstab(dj["entry_level"], dj["english_level"], normalize="index").round(3).to_dict()


def salary_section(dou):
    paid = dou[dou["salary_usd"].notna()]
    OUT["dou_salary_published_share"] = round(len(paid) / len(dou), 4)
    OUT["dou_salary_median_by_exp"] = paid.groupby("exp_years")["salary_usd"].median().round(0).to_dict()
    OUT["dou_salary_median_ci95_by_exp"] = {int(k): boot_median_ci(g) for k, g in paid.groupby("exp_years")["salary_usd"]}
    OUT["dou_salary_n_by_exp"] = paid.groupby("exp_years").size().to_dict()
    OUT["salary_published_share_by_exp"] = dou.groupby("exp_years")["salary_usd"].apply(
        lambda x: round(x.notna().mean(), 3)).to_dict()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    groups = [g["salary_usd"].values for _, g in paid.groupby("exp_years")]
    labels = {0: "<1y", 2: "1-3y", 4: "3-5y", 6: "5y+"}
    axes[0].boxplot(groups, tick_labels=[labels[k] for k in sorted(paid.exp_years.unique())], showfliers=False)
    axes[0].set_title("Salary by experience (USD)")
    city = pd.read_parquet(GOLD / "salary_by_city.parquet").fillna({"city": "abroad / unspecified"})
    city = city[city["n"] >= 10].sort_values("median_usd")  # medians of < 10 salaries are noise
    axes[1].barh(city["city"] + " (" + city["n"].astype(str) + ")", city["median_usd"], color=C1)
    axes[1].set_title("Median salary by city, USD (n >= 10)")
    rem = [paid.loc[paid.remote, "salary_usd"], paid.loc[~paid.remote, "salary_usd"]]
    # remote vs office WITHIN each experience level (the overall gap is mostly an experience effect)
    es = sorted(paid.exp_years.unique())
    mr = [paid[(paid.exp_years == e) & paid.remote]["salary_usd"].median() for e in es]
    mo = [paid[(paid.exp_years == e) & ~paid.remote]["salary_usd"].median() for e in es]
    x = np.arange(len(es))
    axes[2].bar(x - 0.2, mo, 0.4, color=C3, label=f"office/hybrid (n={len(rem[1])})")
    axes[2].bar(x + 0.2, mr, 0.4, color=C1, label=f"remote (n={len(rem[0])})")
    axes[2].set_xticks(x, [labels[e] for e in es])
    axes[2].legend(fontsize=8)
    axes[2].set_title("Remote vs office, median USD")
    save("05_salary")
    OUT["kruskal_salary_by_exp_p"] = float(stats.kruskal(*groups).pvalue)
    u = stats.mannwhitneyu(*rem)
    OUT["remote_vs_office"] = {"median_remote": float(rem[0].median()), "median_office": float(rem[1].median()),
                               "ci95_remote": boot_median_ci(rem[0]), "ci95_office": boot_median_ci(rem[1]),
                               "n_remote": int(len(rem[0])), "n_office": int(len(rem[1])), "mannwhitney_p": float(u.pvalue)}
    OUT["salary_by_city"] = city[["city", "n", "median_usd"]].values.tolist()
    # is the remote premium just an experience effect? compare within the same experience bucket
    OUT["remote_premium_within_exp"] = {
        int(e): {"remote": float(g.loc[g.remote, "salary_usd"].median()),
                 "office": float(g.loc[~g.remote, "salary_usd"].median()),
                 "n_remote": int(g.remote.sum()), "n_office": int((~g.remote).sum())}
        for e, g in paid.groupby("exp_years") if g.remote.sum() >= 10 and (~g.remote).sum() >= 10}

    # skill premium: OLS on log salary controlling for experience + category
    import statsmodels.formula.api as smf
    top = paid["skills"].explode().value_counts()
    top = [s for s in top[top >= 25].index if s != "English"]
    if not top:  # needs full descriptions (ingest_dou.py --details)
        return
    X = paid[["exp_years", "category", "remote"]].copy()
    X["log_sal"] = np.log(paid["salary_usd"])
    safe = {s: "sk_" + "".join(ch if ch.isalnum() else "_" for ch in s) for s in top}
    for s in top:
        X[safe[s]] = paid["skills"].apply(lambda l: int(s in l))
    f = "log_sal ~ C(exp_years) + C(category) + remote + " + " + ".join(safe.values())
    res = smf.ols(f, data=X).fit()
    prem = pd.DataFrame({"skill": top, "coef": [res.params[safe[s]] for s in top],
                         "p": [res.pvalues[safe[s]] for s in top]})
    prem["premium_pct"] = (np.exp(prem["coef"]) - 1) * 100
    prem = prem.sort_values("premium_pct")
    OUT["ols_r2"] = round(res.rsquared, 3)
    OUT["skill_premium_pct"] = prem.round(3).set_index("skill")[["premium_pct", "p"]].to_dict("index")
    fig, ax = plt.subplots(figsize=(6, 6))
    col = [C1 if p < 0.05 else C3 for p in prem["p"]]
    ax.barh(prem["skill"], prem["premium_pct"], color=col)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title("Salary premium of a skill, % (OLS, controls: exp,\ncategory, remote; blue = p<0.05)")
    save("06_skill_premium")


def main():
    dj = pd.read_parquet(CLEAN / "djinni.parquet", columns=["id", "category", "skills", "entry_level", "student_friendly",
                                                            "exp_years", "english_level", "published", "month"])
    dj["published"] = pd.to_datetime(dj["published"])
    dj["month"] = pd.to_datetime(dj["month"])
    dou = pd.read_parquet(CLEAN / "dou.parquet")
    OUT["n_djinni"], OUT["n_dou"] = len(dj), len(dou)
    OUT["data_quality"] = json.loads((REPORTS / "data_quality.json").read_text(encoding="utf-8"))
    skills_section(dj, dou)
    trend_section(dj)
    entry_section(dj, dou)
    salary_section(dou)
    (REPORTS / "analysis_stats.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
    print(json.dumps(OUT, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
