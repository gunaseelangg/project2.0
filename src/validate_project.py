"""Check the saved artifacts used by the integrated app."""
import json
from pathlib import Path

import joblib
import pandas as pd
from scipy import sparse

from src.build_job_index import INDEX, ROOT


def main():
    manifest = json.loads((INDEX / "manifest.json").read_text(encoding="utf-8"))
    prepared = json.loads((ROOT / "data/processed/summary.json").read_text(encoding="utf-8"))
    clustering = json.loads((ROOT / "reports/clustering/summary.json").read_text(encoding="utf-8"))
    expected = sum(prepared["jobs"].values())
    assert manifest["jobs"] == expected, "Rebuild the job index after preparing data."
    assert clustering["jobs"] == expected, "Rebuild job clusters after rebuilding the index."
    assert sum(f["jobs"] for f in clustering["families"]) == expected, "Cluster counts disagree."
    vectorizer = joblib.load(INDEX / "vectorizer.joblib")
    assert len(vectorizer.vocabulary_) == manifest["features"], "Vectorizer size mismatch."
    total = 0
    for number, size in enumerate(manifest["chunk_sizes"]):
        vectors = sparse.load_npz(INDEX / f"vectors_{number:03}.npz")
        jobs = pd.read_csv(INDEX / f"jobs_{number:03}.csv", usecols=["title"])
        clusters = pd.read_csv(INDEX / f"clusters_{number:03}.csv")
        assert vectors.shape == (size, manifest["features"]), f"Vector shape mismatch in chunk {number}"
        assert len(jobs) == len(clusters) == size, f"Row mismatch in chunk {number}"
        assert clusters["row"].tolist() == list(range(size)), f"Row order mismatch in chunk {number}"
        assert clusters["cluster"].between(0, clustering["selected_k"] - 1).all(), "Invalid cluster ID."
        total += size
    assert total == expected, "Total row count mismatch."
    classifier = joblib.load(ROOT / "models/resume_classifier.joblib")
    assert len(classifier.classes_) == prepared["resumes"]["categories"], "Category count mismatch."
    assert len(classifier.predict(["Python SQL data analysis"])) == 1
    assert (ROOT / "models/job_clusters.joblib").exists(), "Clustering model missing."
    print(f"Validation passed: {total:,} jobs, {len(classifier.classes_)} resume categories.")


if __name__ == "__main__":
    main()
