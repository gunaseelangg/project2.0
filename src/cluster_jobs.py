"""Discover job families using titles and skills to reduce boilerplate effects."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer
from threadpoolctl import threadpool_limits

from src.build_job_index import INDEX, ROOT

OUTPUT = ROOT / "reports" / "clustering"
MODEL = ROOT / "models" / "job_clusters.joblib"


def read_chunk(number):
    return pd.read_csv(INDEX / f"jobs_{number:03}.csv", usecols=["title", "skills"],
                       keep_default_na=False)


def documents(frame):
    return (frame["title"] + " " + frame["title"] + " " + frame["skills"]).tolist()


def main():
    manifest = json.loads((INDEX / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(42)
    samples = []
    for number in range(manifest["chunks"]):
        frame = read_chunk(number)
        samples.append(frame.sample(n=min(300, len(frame)), random_state=42))
    sample = pd.concat(samples, ignore_index=True)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, min_df=2,
                                 stop_words="english", dtype=np.float32)
    matrix = vectorizer.fit_transform(documents(sample))
    svd = TruncatedSVD(n_components=40, random_state=42)
    normalizer = Normalizer()
    with threadpool_limits(limits=2):
        reduced = normalizer.fit_transform(svd.fit_transform(matrix))
        scores = []
        for k in (4, 6, 8, 10, 12, 16, 20, 24):
            model = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1024,
                                    n_init=3, max_iter=100)
            labels = model.fit_predict(reduced)
            scores.append({"k": k, "inertia": float(model.inertia_),
                           "silhouette": float(silhouette_score(
                               reduced, labels, sample_size=1500, random_state=42))})
        best_k = max(scores, key=lambda row: row["silhouette"])["k"]
        clusters = MiniBatchKMeans(n_clusters=best_k, random_state=42, batch_size=2048, n_init=3)
        clusters.fit(reduced)
        features = []
        for number in range(manifest["chunks"]):
            vectors = vectorizer.transform(documents(read_chunk(number)))
            features.append(normalizer.transform(svd.transform(vectors)))
        all_features = np.vstack(features)
        for batch in np.array_split(rng.permutation(len(all_features)), max(1, len(all_features) // 2048)):
            clusters.partial_fit(all_features[batch])
        counts = np.zeros(best_k, dtype=np.int64)
        offset = 0
        for number, size in enumerate(manifest["chunk_sizes"]):
            labels = clusters.predict(all_features[offset:offset + size])
            counts += np.bincount(labels, minlength=best_k)
            pd.DataFrame({"row": np.arange(size), "cluster": labels}).to_csv(
                INDEX / f"clusters_{number:03}.csv", index=False)
            offset += size
        sample_labels = clusters.predict(reduced)
        terms = vectorizer.get_feature_names_out()
        families = []
        for label in range(best_k):
            subset = matrix[sample_labels == label]
            weights = np.asarray(subset.mean(axis=0)).ravel() if subset.shape[0] else np.zeros(len(terms))
            top = [str(terms[i]) for i in weights.argsort()[::-1][:12] if weights[i] > 0]
            families.append({"cluster": label, "jobs": int(counts[label]), "top_terms": top})
        xy = PCA(n_components=2, random_state=42).fit_transform(reduced[:2000])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "svd": svd, "normalizer": normalizer,
                 "clusters": clusters}, MODEL)
    summary = {"jobs": int(counts.sum()), "selected_k": best_k, "scores": scores, "families": families}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(scores).to_csv(OUTPUT / "k_selection.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([s["k"] for s in scores], [s["inertia"] for s in scores], marker="o")
    axes[0].set(xlabel="Clusters", ylabel="Inertia", title="Elbow plot")
    axes[1].plot([s["k"] for s in scores], [s["silhouette"] for s in scores], marker="o")
    axes[1].set(xlabel="Clusters", ylabel="Silhouette", title="Cluster selection")
    fig.tight_layout()
    fig.savefig(OUTPUT / "k_selection.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(xy[:, 0], xy[:, 1], c=sample_labels[:len(xy)], s=8, cmap="tab20", alpha=0.6)
    ax.set(title="Job families — PCA of sample features", xlabel="PC 1", ylabel="PC 2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(OUTPUT / "job_clusters.png", dpi=150)
    plt.close(fig)
    print(f"Clustered {counts.sum()} jobs into {best_k} families.")


if __name__ == "__main__":
    main()
