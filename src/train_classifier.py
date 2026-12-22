"""Train and evaluate the resume category classifier on cleaned resumes."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "resume_classifier.joblib"
REPORT = ROOT / "reports" / "classification"


def make_classifier():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )


def main():
    print("1/5 Loading cleaned resumes...", flush=True)
    data = pd.read_csv(ROOT / "data" / "processed" / "resumes.csv")
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["category"], test_size=0.25, random_state=42,
        stratify=data["category"],
    )
    model = make_classifier()
    print(f"2/5 Training on {len(x_train)} resumes; holding out {len(x_test)}...", flush=True)
    model.fit(x_train, y_train)
    print(f"Optimizer iterations used: {int(model[-1].n_iter_.max())}", flush=True)
    print("3/5 Evaluating on held-out resumes...", flush=True)
    predictions = model.predict(x_test)
    labels = list(model.classes_)
    report = classification_report(y_test, predictions, labels=labels,
                                   output_dict=True, zero_division=0)
    metrics = {
        "train_rows": len(x_train), "test_rows": len(x_test),
        "categories": len(labels), "accuracy": accuracy_score(y_test, predictions),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    if set(y_test) == set(labels):
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            y_test, model.predict_proba(x_test), labels=labels,
            multi_class="ovr", average="macro",
        )
    REPORT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    (REPORT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(report).T.to_csv(REPORT / "classification_report.csv")
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(REPORT / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(15, 13))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title("Resume classifier — held-out test set")
    fig.colorbar(image, ax=ax, label="Count")
    fig.tight_layout()
    fig.savefig(REPORT / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    # Refit on all cleaned data for the app after evaluating the held-out model.
    print("4/5 Refitting the app model on all cleaned resumes...", flush=True)
    final_model = make_classifier().fit(data["text"], data["category"])
    joblib.dump(final_model, MODEL)
    print("5/5 Training and evaluation complete.", flush=True)
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODEL}")


if __name__ == "__main__":
    main()
