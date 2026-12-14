import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_metrics(metrics_path: str = "models/phase2_metrics.json") -> dict:
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_model_comparison(metrics: dict, out_file: Path):
    labels_map = {
        "Baseline_Math": "Baseline Math",
        "LogisticRegression": "Rég. Logistique",
        "KNN": "KNN",
        "SVM": "SVM",
        "DecisionTree": "Arbre Décision",
        "RandomForest": "Random Forest",
        "GradientBoosting": "Gradient Boosting",
    }

    keys = [k for k in labels_map if k in metrics]
    names = [labels_map[k] for k in keys]
    f1_scores = [metrics[k]["f1"] for k in keys]
    roc_scores = [metrics[k]["roc_auc"] or 0.0 for k in keys]
    prec_scores = [metrics[k]["precision"] for k in keys]
    rec_scores = [metrics[k]["recall"] for k in keys]

    x = np.arange(len(names))
    width = 0.20

    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.bar(x - 1.5 * width, f1_scores, width, label="F1-score", color="#1f77b4")
    b2 = ax.bar(x - 0.5 * width, roc_scores, width, label="ROC-AUC", color="#2ca02c")
    b3 = ax.bar(x + 0.5 * width, prec_scores, width, label="Precision", color="#ff7f0e")
    b4 = ax.bar(x + 1.5 * width, rec_scores, width, label="Recall", color="#9467bd")

    ax.set_ylabel("Score")
    ax.set_title("Phase 2 (V2) — Comparaison des modèles d'alignement (GroupKFold par vidéo)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    for bar in b1:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"[OK] Graphique sauvegardé : {out_file}")


def plot_confusion_matrices(metrics: dict, out_file: Path):
    models_to_show = [
        ("Baseline_Math", "Baseline Mathématique (seuil 0,5)"),
        ("RandomForest", "Meilleur modèle : Random Forest (V2)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    for ax, (key, title) in zip(axes, models_to_show):
        m = metrics[key]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        total = cm.sum()

        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(55, cm.max()))
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Prédit : 0 (Non)", "Prédit : 1 (Oui)"])
        ax.set_yticklabels(["Réel : 0 (Non)", "Réel : 1 (Oui)"])

        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = 100.0 * val / total if total > 0 else 0.0
                color = "white" if val > cm.max() * 0.55 else "black"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    fig.suptitle("Matrices de confusion hors-échantillon (69 paires annotées)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"[OK] Matrice sauvegardée : {out_file}")


if __name__ == "__main__":
    metrics = load_metrics()
    out_dir = Path("reports/graphiques/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_model_comparison(metrics, out_dir / "comparaison_modeles_v2.png")
    plot_confusion_matrices(metrics, out_dir / "matrice_confusion_v2.png")
