"""Create reproducible model-ready CSV files from the downloaded raw datasets."""
import hashlib
import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def clean_text(value):
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_resumes():
    frame = pd.read_csv(RAW / "UpdatedResumeDataSet.csv")
    frame = frame.rename(columns={"Category": "category", "Resume": "text"})
    frame = frame[["category", "text"]].dropna()
    frame["category"] = frame["category"].astype(str).str.strip()
    frame["text"] = frame["text"].map(clean_text)
    frame = frame[(frame["category"] != "") & (frame["text"] != "")]
    frame["key"] = frame["text"].str.casefold()
    # Exclude identical texts with conflicting labels.
    conflicts = frame.groupby("key")["category"].nunique()
    conflict_keys = set(conflicts[conflicts > 1].index)
    frame = frame[~frame["key"].isin(conflict_keys)].drop_duplicates("key")
    frame = frame.drop(columns="key")
    frame.to_csv(PROCESSED / "resumes.csv", index=False)
    return {"rows": len(frame), "categories": int(frame["category"].nunique()),
            "conflicting_texts_excluded": len(conflict_keys)}


def job_chunks():
    yield from (
        ("Naukri", chunk.rename(columns={
            "jobtitle": "title", "joblocation_address": "location",
            "jobdescription": "description"
        }))
        for chunk in pd.read_csv(RAW / "naukri_com-job_sample.csv", chunksize=5000)
    )
    yield from (
        ("LinkedIn", chunk.rename(columns={
            "company_name": "company", "skills_desc": "skills",
            "formatted_experience_level": "experience"
        }))
        for chunk in pd.read_csv(RAW / "linkedin_postings.csv.zip", compression="zip", chunksize=5000)
    )


def prepare_jobs():
    columns = ["title", "company", "location", "skills", "description", "experience"]
    seen = set()
    counts = {"Naukri": 0, "LinkedIn": 0}
    first = True
    destination = PROCESSED / "jobs.csv.tmp"
    for source, frame in job_chunks():
        frame = frame.reindex(columns=columns).fillna("")
        for column in columns:
            frame[column] = frame[column].map(clean_text)
        frame = frame[(frame["title"] != "") & (frame["description"] != "")]
        keep = []
        for row in frame[["title", "company", "location", "description"]].itertuples(index=False, name=None):
            key = hashlib.sha256("\x1f".join(row).casefold().encode("utf-8")).digest()
            keep.append(key not in seen)
            seen.add(key)
        frame = frame.loc[keep].copy()
        frame["source"] = source
        frame.to_csv(destination, index=False, mode="w" if first else "a", header=first)
        first = False
        counts[source] += len(frame)
    actual = {source: 0 for source in counts}
    for chunk in pd.read_csv(destination, usecols=["source"], chunksize=5000):
        for source, count in chunk["source"].value_counts().items():
            actual[source] += int(count)
    if actual != counts:
        raise ValueError(f"Job count mismatch: wrote {counts}, read {actual}")
    destination.replace(PROCESSED / "jobs.csv")
    return counts


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    report = {"resumes": prepare_resumes(), "jobs": prepare_jobs()}
    (PROCESSED / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
