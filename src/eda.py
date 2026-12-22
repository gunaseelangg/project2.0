"""Explore processed data without loading the entire job corpus into memory."""
from collections import Counter
import json
from pathlib import Path
import re

import pandas as pd

from src.engine import SKILLS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"


def explore_jobs():
    sources, locations, titles, skills = Counter(), Counter(), Counter(), Counter()
    missing = Counter()
    patterns = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(s) for s in sorted(SKILLS, key=len, reverse=True)) + r")(?!\w)",
        re.IGNORECASE,
    )
    canonical = {s.casefold(): s for s in SKILLS}
    for chunk in pd.read_csv(DATA / "jobs.csv", chunksize=5000, keep_default_na=False):
        sources.update(chunk["source"])
        locations.update(v for v in chunk["location"] if v)
        titles.update(chunk["title"].str.casefold())
        missing.update({col: int(chunk[col].eq("").sum()) for col in chunk})
        for value in chunk["skills"] + " " + chunk["description"]:
            skills.update({canonical[m.casefold()] for m in patterns.findall(value)})
    expected = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))["jobs"]
    if dict(sources) != expected:
        raise ValueError(f"Job file does not match preparation summary: {dict(sources)} != {expected}")
    return sources, locations, titles, skills, missing


def save_bar(series, title, filename, horizontal=False):
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, max(4, len(series) * 0.32) if horizontal else 5))
    series.plot(kind="barh" if horizontal else "bar", ax=ax, color="#397d9d")
    ax.set_title(title)
    ax.set_xlabel("Count" if horizontal else "")
    ax.set_ylabel("" if horizontal else "Count")
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=150)
    return fig
