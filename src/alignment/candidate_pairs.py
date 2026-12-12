import glob
from pathlib import Path
import pandas as pd

from src.features.pair_features import compute_pair_features
from src.alignment.baseline import compute_baseline_score


def load_all_segments(pattern: str = "data/annotations/V00*_segments_v03.csv") -> pd.DataFrame:
    """Charge et concatène tous les fichiers segments_v03."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé pour le motif : {pattern}")
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def generate_candidate_pairs(
    segments_df: pd.DataFrame,
    max_lookahead: int = 3,
    max_gap_sec: float = 15.0
) -> pd.DataFrame:
    """Génère les paires candidates (S_i, T_j) au sein de chaque vidéo."""
    pairs = []

    for video_id, group in segments_df.groupby("source_id"):
        group = group.sort_values("debut_s").reset_index(drop=True)
        n = len(group)

        for i in range(n):
            src = group.iloc[i]
            for j in range(i + 1, min(i + 1 + max_lookahead, n)):
                tgt = group.iloc[j]
                gap = tgt["debut_s"] - src["fin_s"]

                if 0 <= gap <= max_gap_sec:
                    pairs.append({
                        "pair_id": f"{video_id}_P{i:04d}_{j:04d}",
                        "video_id": video_id,
                        "src_id": src["segment_id"],
                        "tgt_id": tgt["segment_id"],
                        "src_idx": i,
                        "tgt_idx": j,
                        "n_segments": n,
                        "src_start": src["debut_s"],
                        "src_end": src["fin_s"],
                        "tgt_start": tgt["debut_s"],
                        "tgt_end": tgt["fin_s"],
                        "src_duration": src["duree_s"],
                        "tgt_duration": tgt["duree_s"],
                        "src_amplitude_max": src["amplitude_max"],
                        "tgt_amplitude_max": tgt["amplitude_max"],
                        "src_rms": src["rms"],
                        "tgt_rms": tgt["rms"],
                        "src_silence_ratio": src["ratio_silence"],
                        "tgt_silence_ratio": tgt["ratio_silence"],
                        "src_zcr": src["zcr"],
                        "tgt_zcr": tgt["zcr"],
                        "src_audio": src["fichier_audio"],
                        "tgt_audio": tgt["fichier_audio"],
                    })

    return pd.DataFrame(pairs)


if __name__ == "__main__":
    segments = load_all_segments()
    print(f"Segments chargés : {len(segments)} ({segments['source_id'].nunique()} vidéos)")

    pairs = generate_candidate_pairs(segments, max_lookahead=3, max_gap_sec=15.0)
    pairs = compute_pair_features(pairs)
    pairs = compute_baseline_score(pairs)
    pairs["label"] = ""

    out_file = Path("data/annotations/pairs_to_label.csv")
    pairs.to_csv(out_file, index=False)

    print(f"Paires candidates générées : {len(pairs)}")
    print(f"Fichier sauvegardé : {out_file}")
    print("\nAperçu des 5 premières paires (baseline_score) :")
    print(pairs[["pair_id", "src_start", "src_end", "tgt_start", "tgt_end", "baseline_score"]].head())
