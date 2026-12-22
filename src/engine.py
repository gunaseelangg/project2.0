import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

SKILLS = (
    "Python", "SQL", "Pandas", "Excel", "Power BI", "Tableau", "Java",
    "JavaScript", "React", "HTML", "CSS", "Git", "Statistics", "Recruitment",
    "Communication", "Accounting", "Marketing"
)


def extract_skills(text):
    return {skill for skill in SKILLS if re.search(
        r"(?<!\w)" + re.escape(skill) + r"(?!\w)", str(text), re.IGNORECASE
    )}


class SmartHire:
    """Small content-based demo. Train with labeled resumes before evaluation."""

    def __init__(self, resumes, jobs, classifier=None):
        self.jobs = jobs.reset_index(drop=True).copy()
        self.classifier = classifier
        if self.classifier is None:
            self.classifier = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2)),
                LogisticRegression(max_iter=1000)
            )
            self.classifier.fit(resumes["text"], resumes["category"])
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.job_vectors = self.vectorizer.fit_transform(
            self.jobs["description"].fillna("")
        )

    def analyze(self, resume, top_n=5):
        if not resume.strip():
            raise ValueError("Resume text is empty.")
        category = self.classifier.predict([resume])[0]
        query = self.vectorizer.transform([resume])
        scores = cosine_similarity(query, self.job_vectors).ravel()
        indices = scores.argsort()[::-1][:top_n]
        candidate_skills = extract_skills(resume)
        results = []
        for index in indices:
            job = self.jobs.iloc[index]
            required = extract_skills(job["skills"])
            results.append({
                "title": job["title"], "company": job["company"],
                "location": job["location"], "similarity": float(scores[index]),
                "matched": sorted(candidate_skills & required),
                "missing": sorted(required - candidate_skills),
                "description": job["description"],
            })
        return category, results


def load_demo():
    root = Path(__file__).resolve().parents[1] / "data" / "raw"
    return SmartHire(pd.read_csv(root / "demo_resumes.csv"),
                     pd.read_csv(root / "demo_jobs.csv"))


def load_app_engine():
    import joblib
    from src.job_recommender import JobRecommender

    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "resume_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Train the classifier with python -m src.train_classifier first.")
    classifier = joblib.load(model_path)
    return AppEngine(classifier, JobRecommender())


class AppEngine:
    def __init__(self, classifier, recommender):
        self.classifier = classifier
        self.recommender = recommender

    def analyze(self, resume, top_n=5, location="", experience="Any"):
        if not resume.strip():
            raise ValueError("Resume text is empty.")
        category = self.classifier.predict([resume])[0]
        return category, self.recommender.recommend(resume, top_n, location, experience)
