"""Rank jobs by cosine similarity against a saved TF-IDF index."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.build_job_index import INDEX


def experience_group(value):
    value = str(value).strip().casefold()
    if not value:
        return "Not specified"
    if "intern" in value or "entry" in value:
        return "Entry / internship"
    if "associate" in value:
        return "Associate"
    if "director" in value or "executive" in value:
        return "Director / executive"
    if "senior" in value or "mid" in value:
        return "Mid / senior"
    years = re.search(r"\d+", value)
    if years:
        return "Entry / internship" if int(years.group()) <= 1 else "Mid / senior"
    return "Not specified"


class JobRecommender:
    def __init__(self, index_dir=INDEX):
        self.index_dir = Path(index_dir)
        self.manifest = json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.vectorizer = joblib.load(self.index_dir / "vectorizer.joblib")
        self._filters = {}

    def filter_metadata(self, number):
        if number not in self._filters:
            frame = pd.read_csv(self.index_dir / f"jobs_{number:03}.csv",
                                usecols=["location", "experience"], keep_default_na=False)
            self._filters[number] = (
                frame["location"].str.casefold(), frame["experience"].map(experience_group)
            )
        return self._filters[number]

    def recommend(self, resume, top_n=5, location="", experience="Any"):
        if not resume.strip():
            raise ValueError("Resume text is empty.")
        if top_n < 1:
            raise ValueError("Number of results must be positive.")
        query = self.vectorizer.transform([resume])
        if query.nnz == 0:
            return []
        candidates = []
        for number in range(self.manifest["chunks"]):
            vectors = sparse.load_npz(self.index_dir / f"vectors_{number:03}.npz")
            # TF-IDF rows have unit L2 norm, so the dot product is cosine similarity.
            scores = (vectors @ query.T).toarray().ravel()
            if location.strip() or experience != "Any":
                locations, levels = self.filter_metadata(number)
                mask = pd.Series(True, index=locations.index)
                if location.strip():
                    mask &= locations.str.contains(location.strip().casefold(), regex=False)
                if experience != "Any":
                    mask &= levels.eq(experience)
                scores[~mask.to_numpy()] = 0
            for index in np.argsort(-scores, kind="stable")[:top_n]:
                if scores[index] > 0:
                    candidates.append((float(scores[index]), number, int(index)))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        from src.skill_gap import find_skills
        candidate_skills = find_skills(resume)
        results = []
        frames = {}
        for score, number, index in candidates[:top_n]:
            if number not in frames:
                frames[number] = pd.read_csv(self.index_dir / f"jobs_{number:03}.csv",
                                             keep_default_na=False)
            job = frames[number].iloc[index]
            required = find_skills(job["skills"] + " " + job["description"])
            results.append({
                "title": job["title"], "company": job["company"], "location": job["location"],
                "similarity": score, "matched": sorted(required & candidate_skills),
                "missing": sorted(required - candidate_skills), "description": job["description"],
                "source": job["source"], "skills_text": job["skills"],
                "experience": job.get("experience", ""),
            })
        return results
