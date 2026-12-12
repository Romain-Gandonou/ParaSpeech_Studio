import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

FEATURE_COLS = [
    "src_duration", "tgt_duration", "duration_ratio", "log_duration_ratio",
    "time_gap", "index_diff",
    "src_rms", "tgt_rms", "rms_diff",
    "src_silence_ratio", "tgt_silence_ratio", "silence_ratio_diff",
    "rel_pos_src", "rel_pos_tgt",
    "zcr_diff", "speaker_change_proxy",
]


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(set(y_true)) > 1 else None,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def train_and_compare(
    labeled_csv: str = "data/annotations/pairs_labeled.csv",
    output_dir: str = "models",
):
    df = pd.read_csv(labeled_csv).dropna(subset=["label"]).reset_index(drop=True)
    X = df[FEATURE_COLS].fillna(0.0)
    y = df["label"].astype(int)
    groups = df["video_id"]

    n_videos = groups.nunique()
    print(f"Dataset annoté : {len(df)} paires ({int(y.sum())} positives, {int((y == 0).sum())} négatives) sur {n_videos} vidéos.")

    if n_videos >= 2:
        splitter = GroupKFold(n_splits=min(n_videos, 5))
        splits = list(splitter.split(X, y, groups=groups))
        cv_mode = f"GroupKFold ({len(splits)} folds par vidéo)"
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(X, y))
        cv_mode = "StratifiedKFold (5 folds)"

    print(f"Protocole d'évaluation : {cv_mode}\n")

    results = {}

    # 1. Baseline mathématique (seuil 0.5)
    base_prob = df["baseline_score"].values
    base_pred = (base_prob >= 0.5).astype(int)
    results["Baseline_Math"] = evaluate_predictions(y, base_pred, base_prob)

    # 2. Modèles supervisés Scikit-learn
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, class_weight="balanced", random_state=42)),
        ]),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42
        ),
    }

    best_name, best_score, best_estimator = None, -1.0, None

    for name, model in models.items():
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)

        for train_idx, test_idx in splits:
            m = clone(model)
            m.fit(X.iloc[train_idx], y.iloc[train_idx])
            oof_pred[test_idx] = m.predict(X.iloc[test_idx])
            oof_prob[test_idx] = m.predict_proba(X.iloc[test_idx])[:, 1]

        metrics = evaluate_predictions(y, oof_pred, oof_prob)
        results[name] = metrics

        # Sélection sur le F1-score (départage au ROC-AUC)
        rank_score = (metrics["f1"], metrics["roc_auc"] or 0.0)
        if best_name is None or rank_score > best_score:
            best_score = rank_score
            best_name = name
            best_estimator = model

    # Ré-entraînement du meilleur modèle sur 100 % du jeu annoté
    best_estimator.fit(X, y)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model_file = out_path / "alignment_classifier_v2.joblib"
    metrics_file = out_path / "phase2_metrics.json"

    joblib.dump(
        {
            "model_name": best_name,
            "model": best_estimator,
            "features": FEATURE_COLS,
            "cv_mode": cv_mode,
            "metrics": results[best_name],
        },
        model_file,
    )

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("=== Comparaison des modèles (Phase 2) ===")
    print(pd.DataFrame(results).T[["accuracy", "precision", "recall", "f1", "roc_auc", "tp", "fp", "fn"]])
    print(f"\nMeilleur modèle sauvegardé : {best_name} -> {model_file}")
    print(f"Rapport métriques sauvegardé : {metrics_file}")


if __name__ == "__main__":
    train_and_compare()
