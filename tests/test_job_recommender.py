import json

import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.job_recommender import JobRecommender


def test_rank_across_chunks(tmp_path):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(["Python SQL analyst", "React web developer"])
    joblib.dump(vectorizer, tmp_path / "vectorizer.joblib")
    (tmp_path / "manifest.json").write_text(json.dumps({"chunks": 2}), encoding="utf-8")
    for i, title in enumerate(["Analyst", "Developer"]):
        sparse.save_npz(tmp_path / f"vectors_{i:03}.npz", vectors[i])
        pd.DataFrame([{"title": title, "company": "Example", "location": "Remote",
                       "skills": ["Python SQL", "React"][i],
                       "description": ["Python SQL analyst", "React web developer"][i],
                       "experience": ["Entry level", "Senior"][i],
                       "source": "Test"}]).to_csv(tmp_path / f"jobs_{i:03}.csv", index=False)
    engine = JobRecommender(tmp_path)
    assert engine.recommend("Python SQL", 1)[0]["title"] == "Analyst"
    assert engine.recommend("zzzzunknown", 1) == []
    assert engine.recommend("Python SQL", 1, location="remote", experience="Mid / senior") == []
    assert engine.recommend("React developer", 1, experience="Mid / senior")[0]["title"] == "Developer"
