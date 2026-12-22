"""Summarize clusters with actual listings and common skill mentions."""
from collections import Counter
from functools import lru_cache
import json
import re

import pandas as pd

from src.build_job_index import INDEX, ROOT
from src.skill_gap import find_skills

# These descriptions are approximate interpretations of the current clusters.
# Check the leading terms when a new clustering model is built.
LABELS = {
    (0, "service"): "Customer service",
    (1, "manager"): "Management and operations",
    (2, "intern"): "Mixed professional roles",
    (3, "specialist"): "Specialist roles",
    (4, "software"): "Software engineering",
    (5, "supervisor"): "Supervision and administration",
    (6, "technician"): "Maintenance and service technicians",
    (7, "developer"): "Software development",
    (8, "therapist"): "Therapy and rehabilitation",
    (9, "assistant"): "Assistant roles",
    (10, "sales"): "Sales",
    (11, "analyst"): "Business analysis",
    (12, "director"): "Finance and advisory leadership",
    (13, "time"): "Retail and cashier roles",
    (14, "project"): "Project management",
    (15, "senior"): "Senior professional roles",
    (16, "engineer"): "Engineering",
    (17, "support"): "Support and field roles",
    (18, "lead"): "Team leadership",
    (19, "coordinator"): "Coordination roles",
    (20, "marketing"): "Marketing",
    (21, "nurse"): "Nursing",
    (22, "accountant"): "Accounting",
    (23, "associate"): "Associate roles",
}

DOMAIN_TERMS = ("Patient care", "Nursing", "Clinical care", "Customer service",
                "Sales", "Software development", "Project management",
                "Financial reporting", "Retail", "Maintenance", "Therapy")
DOMAIN_PATTERNS = {
    term: re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
    for term in DOMAIN_TERMS
}


@lru_cache(maxsize=50000)
def mentioned_skills(text):
    return find_skills(text) | {term for term, pattern in DOMAIN_PATTERNS.items()
                                if pattern.search(text)}


def main():
    report = ROOT / "reports/clustering"
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((INDEX / "manifest.json").read_text(encoding="utf-8"))
    skills = {f["cluster"]: Counter() for f in summary["families"]}
    titles = {f["cluster"]: Counter() for f in summary["families"]}
    listings = {f["cluster"]: {} for f in summary["families"]}
    for number in range(manifest["chunks"]):
        jobs = pd.read_csv(INDEX / f"jobs_{number:03}.csv",
                           usecols=["title", "company", "location", "skills"],
                           keep_default_na=False)
        labels = pd.read_csv(INDEX / f"clusters_{number:03}.csv")["cluster"]
        if len(jobs) != len(labels):
            raise ValueError(f"Cluster rows do not match jobs in chunk {number}")
        for job, label in zip(jobs.to_dict("records"), labels):
            label = int(label)
            title = job["title"].strip()
            key = re.sub(r"\s+", " ", title).casefold()
            if not key:
                continue
            detected = sorted(mentioned_skills(job["skills"] + " " + title))
            skills[label].update(detected)
            titles[label][key] += 1
            if key not in listings[label]:
                listings[label][key] = {
                    "title": title, "company": job["company"],
                    "location": job["location"], "skills": detected,
                }
    families = []
    for family in summary["families"]:
        label = family["cluster"]
        terms = family["top_terms"][:3]
        fallback = " / ".join(t.title() for t in terms[:2])
        families.append({
            "cluster": label, "jobs": family["jobs"],
            "label": LABELS.get((label, terms[0] if terms else ""), fallback),
            "terms": terms,
            "common_skills": [s for s, _ in skills[label].most_common(6)],
            "listings": [listings[label][key] for key, _ in titles[label].most_common(5)],
        })
    (report / "examples.json").write_text(json.dumps(families, indent=2), encoding="utf-8")
    print(f"Saved career examples for {len(families)} groups.")


if __name__ == "__main__":
    main()
