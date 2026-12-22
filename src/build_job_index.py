"""Build a chunked TF-IDF index for the cleaned job corpus."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "data" / "processed" / "jobs.csv"
INDEX = ROOT / "models" / "job_index"
CHUNK_SIZE = 5000


def documents(frame):
    return (frame["title"] + " " + frame["skills"] + " " + frame["description"]).tolist()


def job_chunks():
    return pd.read_csv(JOBS, chunksize=CHUNK_SIZE, keep_default_na=False)


def main():
    # Fit on a reproducible sample from every chunk, spanning both sources.
    sample = pd.concat([chunk.sample(frac=0.08, random_state=42) for chunk in job_chunks()],
                       ignore_index=True)
    vectorizer = TfidfVectorizer(
        max_features=20000, min_df=3, max_df=0.95, stop_words="english",
        sublinear_tf=True, dtype=np.float32,
    )
    vectorizer.fit(documents(sample))
    del sample
    INDEX.mkdir(parents=True, exist_ok=True)
    # A missing manifest marks an index as incomplete during a rebuild.
    manifest = INDEX / "manifest.json"
    manifest.unlink(missing_ok=True)
    joblib.dump(vectorizer, INDEX / "vectorizer.joblib")
    sizes = []
    for number, chunk in enumerate(job_chunks()):
        vectors = vectorizer.transform(documents(chunk))
        sparse.save_npz(INDEX / f"vectors_{number:03}.npz", vectors)
        metadata = chunk.copy()
        metadata["description"] = metadata["description"].str.slice(0, 1200)
        metadata.to_csv(INDEX / f"jobs_{number:03}.csv", index=False)
        sizes.append(len(chunk))
        print(f"Indexed chunk {number + 1}: {len(chunk)} jobs", flush=True)
    manifest.write_text(json.dumps({"chunks": len(sizes), "jobs": sum(sizes),
                                    "chunk_sizes": sizes, "features": len(vectorizer.vocabulary_)},
                                   indent=2), encoding="utf-8")
    print(f"Index complete: {sum(sizes)} jobs")


if __name__ == "__main__":
    main()
