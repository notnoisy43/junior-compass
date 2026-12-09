"""End-to-end orchestration: ingest -> Spark pipeline -> analysis -> ML.

python src/run_all.py                 # full run (scrapes DOU list pages, ~15 min)
python src/run_all.py --details       # also fetch full DOU descriptions (~1.5 h)
python src/run_all.py --skip-ingest   # reprocess existing raw data only
Schedule it daily (cron / Windows Task Scheduler) to grow the DOU history:
each run lands in its own data/raw/dou/ingest_date=YYYY-MM-DD partition.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent


def step(name, *args):
    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    subprocess.run([sys.executable, str(SRC / name), *args], check=True, cwd=SRC)
    print(f"--- {name} done in {time.time() - t:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--details", action="store_true")
    a = ap.parse_args()
    if not a.skip_ingest:
        step("ingest_djinni.py")
        step("ingest_dou.py", *(["--details"] if a.details else []))
    step("pipeline_spark.py")
    step("analysis.py")
    step("ml.py")


if __name__ == "__main__":
    main()
