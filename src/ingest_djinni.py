"""Ingestion: Djinni job descriptions (lang-uk, Hugging Face) -> data/raw/djinni/<name>/*.parquet

~142k English + ~27k Ukrainian IT job postings (2020-2023) published by the lang-uk
project. We download the parquet export as-is (bronze layer).
"""
import requests

from config import HF_DATASETS, RAW

API = "https://huggingface.co/api/datasets/{ds}/parquet/default/train"


def main():
    for name, ds in HF_DATASETS.items():
        out = RAW / "djinni" / name
        out.mkdir(parents=True, exist_ok=True)
        urls = requests.get(API.format(ds=ds), timeout=60).json()
        for i, u in enumerate(urls):
            fn = out / f"part-{i:03d}.parquet"
            if fn.exists():
                continue
            with requests.get(u, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(fn, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            print("saved", fn)


if __name__ == "__main__":
    main()
