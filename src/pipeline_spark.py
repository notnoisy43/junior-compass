"""PySpark pipeline: raw (bronze) -> clean (silver) -> gold.

  raw/djinni/*/*.parquet   -> clean/djinni.parquet
  raw/dou/*/vacancies.jsonl -> clean/dou.parquet
  clean/*                  -> gold/*.parquet  (aggregates used by analysis + dashboard)

Run: python src/pipeline_spark.py
"""
import glob
import os
import shutil

import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import CLEAN, GOLD, RAW, REPORTS
from skills import ENTRY_PATTERN, SKILLS

UAH_PER_USD = 41.5  # fixed rate used to convert UAH salaries (Nov 2026 approx.)
APP_COLS = ["category", "skills", "entry_level", "exp_years", "month", "english_level"]
QUALITY = {}        # row counts and null shares per cleaning step -> reports/data_quality.json


def spark():
    import sys
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return (SparkSession.builder.master("local[*]").appName("ua-job-market")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.session.timeZone", "Europe/Kyiv")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.sql.ansi.enabled", "false")  # empty regex matches -> NULL instead of error
            .config("spark.sql.shuffle.partitions", "16").getOrCreate())


def write(df: DataFrame, name: str, layer=CLEAN):
    """Write a Spark DataFrame to Parquet.

    Native Spark writes need Hadoop's winutils on Windows; when that is missing we
    fall back to Arrow (fine at our data size). On Linux/Databricks the native
    path is used.
    """
    path = layer / f"{name}.parquet"
    if path.exists():
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        df.write.mode("overwrite").parquet(str(path))
    else:
        df.toPandas().to_parquet(path, index=False)
    print(f"  wrote {name}: {df.count():,} rows")


def read_parquet(s, pattern):
    files = glob.glob(str(pattern))
    if os.name == "nt" and not os.environ.get("HADOOP_HOME"):
        return s.createDataFrame(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    return s.read.parquet(*files)


def add_skills(df, text_col="text"):
    lower = F.lower(F.col(text_col))
    arr = F.array(*[F.when(lower.rlike(p), F.lit(k)) for k, p in SKILLS.items()])
    return df.withColumn("skills", F.array_compact(arr)).withColumn("n_skills", F.size("skills"))


def add_entry_flags(df, text_col="text"):
    """Two entry-level measures defined the same way for both sources.

    student_friendly: the text explicitly mentions students / interns / trainees / no experience.
    entry_level:      asks for at most 1 year of experience (Djinni exp_years <= 1, DOU "0-1"
                      filter bucket, stored as exp_years = 0) OR is student_friendly.
    """
    df = df.withColumn("student_friendly", F.lower(F.col(text_col)).rlike(ENTRY_PATTERN))
    return df.withColumn("entry_level", (F.col("exp_years") <= 1) | F.col("student_friendly"))


# ---------------------------------------------------------------- Djinni
def clean_djinni(s):
    raw = read_parquet(s, RAW / "djinni" / "*" / "*.parquet")
    df = (raw.select(
            F.col("id").cast("string").alias("id"),
            F.trim("Position").alias("title"),
            F.trim("Company Name").alias("company"),
            F.col("Long Description").alias("description"),
            F.col("Primary Keyword").alias("category"),
            F.col("English Level").alias("english_level"),
            F.col("Long Description_lang").alias("lang"),
            F.to_date(F.substring("Published", 1, 10)).alias("published"),
            F.when(F.col("Exp Years") == "no_exp", 0)
             .otherwise(F.regexp_extract("Exp Years", r"(\d+)", 1).cast("int")).alias("exp_years"))
          .withColumn("description", F.regexp_replace("description", r"\s+", " ")))
    q = QUALITY.setdefault("djinni", {})
    q["raw_rows"] = df.count()
    q["missing_title"] = df.filter(F.col("title").isNull()).count()
    q["short_description_lt100"] = df.filter(F.length("description") < 100).count()
    df = df.filter(F.col("title").isNotNull() & (F.length("description") >= 100))

    # quality: duplicate postings (same text re-published) -> keep the earliest
    df = df.withColumn("text_hash", F.sha2(F.concat_ws("|", F.lower("title"), F.lower("company"),
                                                        F.substring("description", 1, 500)), 256))
    w = Window.partitionBy("text_hash").orderBy("published")
    df = df.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")
    q["after_filter"] = int(q["raw_rows"] - q["missing_title"] - q["short_description_lt100"])
    q["after_dedup"] = df.count()
    q["duplicates_removed"] = q["after_filter"] - q["after_dedup"]
    q["missing_category"] = df.filter(F.col("category").isNull()).count()
    q["missing_english_level"] = df.filter(F.col("english_level").isNull()).count()
    q["missing_exp_years"] = df.filter(F.col("exp_years").isNull()).count()
    df = df.withColumn("category", F.coalesce("category", F.lit("Other")))
    df = df.withColumn("english_level", F.coalesce("english_level", F.lit("unknown")))
    df = df.withColumn("text", F.concat_ws(" ", "title", "description"))
    df = add_skills(df)
    df = add_entry_flags(df)
    df = df.withColumn("month", F.date_trunc("month", "published").cast("date"))
    return df.drop("text").withColumn("source", F.lit("djinni"))


# ---------------------------------------------------------------- DOU
MONTHS = {"січня": 1, "лютого": 2, "березня": 3, "квітня": 4, "травня": 5, "червня": 6, "липня": 7,
          "серпня": 8, "вересня": 9, "жовтня": 10, "листопада": 11, "грудня": 12}
EXP_YEARS = {"0-1": 0, "1-3": 2, "3-5": 4, "5plus": 6}


def clean_dou(s):
    files = glob.glob(str(RAW / "dou" / "*" / "vacancies.jsonl")) or \
        glob.glob(str(RAW / "dou" / "*" / "vacancies_list.jsonl"))
    raw = s.read.json(files).withColumn(
        "ingest_date", F.regexp_extract(F.input_file_name(), r"ingest_date=(\d{4}-\d{2}-\d{2})", 1))
    if "description" not in raw.columns:
        raw = raw.withColumn("description", F.lit(None).cast("string"))
    q = QUALITY.setdefault("dou", {})
    q["raw_rows"] = raw.count()
    q["unique_ids"] = raw.select("id").distinct().count()
    q["with_full_description"] = raw.filter(F.length("description") > 0).count()
    q["with_salary_text"] = raw.filter(F.col("salary_raw").isNotNull()).count()

    sal = F.regexp_replace(F.col("salary_raw"), r"[\s   ]", "")
    n1 = F.regexp_extract(sal, r"(\d+)", 1).cast("double")
    n2 = F.regexp_extract(sal, r"\d+[–\-—](\d+)", 1).cast("double")
    is_uah = sal.rlike("грн|₴")
    rate = F.when(is_uah, 1 / UAH_PER_USD).otherwise(1.0)
    smin = F.when(sal.startswith("до"), None).otherwise(n1) * rate
    smax = F.when(sal.startswith("від"), None).when(n2 > 0, n2).otherwise(n1) * rate

    month_map = F.create_map(*[x for k, v in MONTHS.items() for x in (F.lit(k), F.lit(v))])
    exp_map = F.create_map(*[x for k, v in EXP_YEARS.items() for x in (F.lit(k), F.lit(v))])
    day = F.regexp_extract("date_raw", r"(\d+)", 1).cast("int")
    mon = month_map[F.regexp_extract("date_raw", r"\d+\s+(\S+)", 1)]
    # ingest date comes from the partition folder name (ingest_date=YYYY-MM-DD)
    ing = F.to_date(F.col("ingest_date"))
    yr = F.when(mon > F.month(ing), F.year(ing) - 1).otherwise(F.year(ing))

    df = (raw.dropDuplicates(["id"]).select(
            "id", "url", F.trim("title").alias("title"), F.trim("company").alias("company"),
            "category", "salary_raw", "cities_raw",
            F.coalesce("description", "short_desc").alias("description"),
            exp_map[F.col("exp_bucket")].alias("exp_years"),
            F.make_date(yr, mon, day).alias("published"),
            smin.alias("salary_min_usd"), smax.alias("salary_max_usd"))
          .withColumn("salary_usd", F.coalesce((F.col("salary_min_usd") + F.col("salary_max_usd")) / 2,
                                               "salary_min_usd", "salary_max_usd"))
          # outliers: obviously wrong salaries (hourly rates, typos) -> null
          .withColumn("salary_parsed", F.col("salary_usd"))
          .withColumn("salary_usd", F.when(F.col("salary_usd").between(150, 20000), F.col("salary_usd")))
          .withColumn("remote", F.lower(F.coalesce("cities_raw", F.lit(""))).rlike("віддалено|remote"))
          .withColumn("abroad", F.lower(F.coalesce("cities_raw", F.lit(""))).rlike("за кордоном|abroad"))
          .withColumn("cities", F.filter(F.transform(F.split(F.coalesce("cities_raw", F.lit("")), r",\s*"),
                                                     # "Київ (правий берег)" -> "Київ"
                                                     lambda c: F.trim(F.regexp_replace(c, r"\s*\((правий|лівий) берег\)", ""))),
                                         lambda c: (c != "") & ~F.lower(c).rlike("віддалено|за кордоном|remote")))
          .withColumn("text", F.concat_ws(" ", "title", "description")))
    q["salary_parsed"] = df.filter(F.col("salary_parsed").isNotNull()).count()
    q["salary_outliers_removed"] = df.filter(F.col("salary_parsed").isNotNull() & F.col("salary_usd").isNull()).count()
    q["salary_usable"] = df.filter(F.col("salary_usd").isNotNull()).count()
    q["missing_published_date"] = df.filter(F.col("published").isNull()).count()
    q["no_city_no_remote"] = df.filter((F.size("cities") == 0) & ~F.col("remote") & ~F.col("abroad")).count()
    df = add_skills(df)
    df = add_entry_flags(df)
    return df.drop("text", "salary_parsed").withColumn("source", F.lit("dou"))


# ---------------------------------------------------------------- gold
def build_gold(djinni, dou):
    cols = ["source", "category", "skills", "entry_level", "student_friendly", "exp_years"]
    both = djinni.select(*cols).unionByName(dou.select(*cols))
    ex = both.select("source", "category", F.explode("skills").alias("skill"))
    tot = both.groupBy("source", "category").agg(F.count("*").alias("postings"))
    write(ex.groupBy("source", "category", "skill").count().join(tot, ["source", "category"])
          .withColumn("share", F.col("count") / F.col("postings")), "skill_by_category", GOLD)
    write(ex.groupBy("source", "skill").count(), "skill_overall", GOLD)

    # co-occurrence of skills (Djinni, large sample)
    a = djinni.select("id", F.explode("skills").alias("a"))
    b = djinni.select("id", F.explode("skills").alias("b"))
    pairs = a.join(b, "id").filter("a < b").groupBy("a", "b").count().filter("count >= 200")
    write(pairs, "skill_pairs", GOLD)

    write(djinni.groupBy("month", "category").agg(
              F.count("*").alias("postings"), F.avg(F.col("entry_level").cast("int")).alias("entry_share"),
              F.avg("exp_years").alias("avg_exp")), "djinni_monthly", GOLD)
    write(both.groupBy("source", "category").agg(
              F.count("*").alias("postings"), F.avg(F.col("entry_level").cast("int")).alias("entry_share"),
              F.avg(F.col("student_friendly").cast("int")).alias("student_share")), "entry_by_category", GOLD)
    # where the live postings are: counts per city (all DOU postings, not only those with a salary)
    loc = dou.select("*", F.explode_outer("cities").alias("city")) \
        .withColumn("city", F.when(F.col("city").isNull() & F.col("remote"), "Віддалено")
                    .when(F.col("city").isNull() & F.col("abroad"), "За кордоном").otherwise(F.col("city")))
    write(loc.groupBy("city").agg(F.count("*").alias("postings"),
                                  F.avg(F.col("entry_level").cast("int")).alias("entry_share"),
                                  F.avg(F.col("student_friendly").cast("int")).alias("student_share"),
                                  F.avg(F.col("remote").cast("int")).alias("remote_share"))
          .filter(F.col("city").isNotNull()), "postings_by_city", GOLD)

    paid = dou.filter(F.col("salary_usd").isNotNull())
    city = paid.select("*", F.explode_outer("cities").alias("city")) \
        .withColumn("city", F.when(F.col("remote") & F.col("city").isNull(), "Віддалено").otherwise(F.col("city")))
    write(city.groupBy("city").agg(F.count("*").alias("n"), F.percentile_approx("salary_usd", 0.5).alias("median_usd"))
          .filter("n >= 5"), "salary_by_city", GOLD)
    write(paid.groupBy("category", "exp_years").agg(F.count("*").alias("n"),
          F.percentile_approx("salary_usd", 0.5).alias("median_usd")), "salary_by_cat_exp", GOLD)


def main():
    s = spark()
    s.sparkContext.setLogLevel("ERROR")
    print("djinni ->")
    dj = clean_djinni(s).cache()
    write(dj, "djinni")
    pd.read_parquet(CLEAN / "djinni.parquet", columns=APP_COLS).to_parquet(CLEAN / "djinni_app.parquet", index=False)  # small, committed, used by the app
    print("dou ->")
    dou = clean_dou(s).cache()
    write(dou, "dou")
    print("gold ->")
    build_gold(dj, dou)
    import json
    (REPORTS / "data_quality.json").write_text(json.dumps(QUALITY, indent=1), encoding="utf-8")
    print("quality:", json.dumps(QUALITY))
    s.stop()


if __name__ == "__main__":
    main()
