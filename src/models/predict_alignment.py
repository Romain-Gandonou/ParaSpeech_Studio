from pathlib import Path
import joblib
import pandas as pd


def sec_to_hms(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def assign_status(score: float, accept_thr: float = 0.75, review_thr: float = 0.40) -> str:
    if score >= accept_thr:
        return "ACCEPTÉ"
    if score >= review_thr:
        return "À_VALIDER"
    return "REJETÉ"


def score_all_pairs(
    pairs_csv: str = "data/annotations/pairs_to_label.csv",
    model_path: str = "models/alignment_classifier_v2.joblib",
    output_csv: str = "data/processed/pairs_scored_v2.csv",
):
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    model_name = bundle["model_name"]

    df = pd.read_csv(pairs_csv)
    X = df[features].fillna(0.0)

    df["ml_score"] = model.predict_proba(X)[:, 1].round(4)
    df["statut"] = df["ml_score"].apply(assign_status)
    df["source_interval"] = df["src_start"].apply(sec_to_hms) + "-" + df["src_end"].apply(sec_to_hms)
    df["interp_interval"] = df["tgt_start"].apply(sec_to_hms) + "-" + df["tgt_end"].apply(sec_to_hms)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Modèle utilisé : {model_name}")
    print(f"Total paires scorées : {len(df)} -> {out_path}")
    print("\nRépartition des statuts :")
    print(df["statut"].value_counts().to_string())

    print("\nTop 10 paires détectées (format ParaSpeech Studio) :")
    top = df.sort_values("ml_score", ascending=False).head(10)
    for _, r in top.iterrows():
        print(
            f"{r['pair_id']} | Source {r['source_interval']} | "
            f"Interprétation {r['interp_interval']} | "
            f"Durées {r['src_duration']:.1f}s / {r['tgt_duration']:.1f}s | "
            f"Score {r['ml_score']:.2f} | Statut: {r['statut']}"
        )


if __name__ == "__main__":
    score_all_pairs()
