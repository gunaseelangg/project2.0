"""Evaluate example queries using title-based relevance proxies."""
import json
import re

import pandas as pd

from src.build_job_index import ROOT
from src.job_recommender import JobRecommender

QUERIES = [
    ("Data analyst Python SQL Excel dashboards", r"data analyst|analytics analyst|reporting analyst"),
    ("Frontend developer JavaScript React HTML CSS", r"front.?end|react developer|web developer"),
    ("Java developer Spring backend programming", r"java developer|java engineer|backend developer"),
    ("Human resources recruitment employee relations", r"recruit|human resources|\bhr\b"),
    ("Accounting finance financial reporting ledger", r"accountant|accounting|financial analyst"),
]


def main():
    engine = JobRecommender()
    rows = []
    for query, pattern in QUERIES:
        results = engine.recommend(query, top_n=5)
        for rank, job in enumerate(results, 1):
            rows.append({"query": query, "rank": rank, "title": job["title"],
                         "similarity": job["similarity"],
                         "proxy_relevant": bool(re.search(pattern, job["title"], re.IGNORECASE))})
    report = ROOT / "reports" / "recommendation"
    report.mkdir(parents=True, exist_ok=True)
    details = pd.DataFrame(rows)
    details.to_csv(report / "ranked_examples.csv", index=False)
    # Missing results count as non-relevant at K.
    hits = details.groupby("query")["proxy_relevant"].sum() if len(details) else pd.Series(dtype=float)
    precision = {query: float(hits.get(query, 0) / 5) for query, _ in QUERIES}
    metrics = {"k": 5, "queries": len(QUERIES), "precision_at_5_by_query": precision,
               "mean_precision_at_5": sum(precision.values()) / len(precision),
               "relevance": "Title regex proxy, not human relevance labels"}
    (report / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
