import numpy as np
import pandas as pd

def compute_pair_features(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les features ML pour chaque paire candidate (S_i, T_j)."""
    df = pairs_df.copy()
    eps = 1e-6

    # 1. Durées et ratio des durées
    df["duration_ratio"] = df["tgt_duration"] / (df["src_duration"] + eps)
    df["duration_diff"] = np.abs(df["tgt_duration"] - df["src_duration"])
    df["log_duration_ratio"] = np.log(df["duration_ratio"] + eps)

    # 2. Distance temporelle entre segments
    df["time_gap"] = df["tgt_start"] - df["src_end"]
    df["index_diff"] = df["tgt_idx"] - df["src_idx"]  # 1 si immédiatement consécutifs

    # 3. Énergie / RMS et ratio de silence
    df["rms_diff"] = np.abs(df["tgt_rms"] - df["src_rms"])
    df["rms_ratio"] = df["tgt_rms"] / (df["src_rms"] + eps)
    df["silence_ratio_diff"] = np.abs(df["tgt_silence_ratio"] - df["src_silence_ratio"])

    # 4. Position relative dans la séquence (entre 0 et 1)
    df["rel_pos_src"] = df["src_idx"] / (df["n_segments"] + eps)
    df["rel_pos_tgt"] = df["tgt_idx"] / (df["n_segments"] + eps)

    # 5. Changement de locuteur estimé (proxy acoustique simple via ZCR + RMS)
    df["zcr_diff"] = np.abs(df["tgt_zcr"] - df["src_zcr"])
    df["speaker_change_proxy"] = (
        df["zcr_diff"] / (df["zcr_diff"].max() + eps)
        + df["rms_diff"] / (df["rms_diff"].max() + eps)
    ) / 2.0

    return df