import numpy as np
import pandas as pd

def compute_baseline_score(
    df: pd.DataFrame,
    w1: float = 0.35,  # Proximité temporelle (T)
    w2: float = 0.30,  # Cohérence des durées (D)
    w3: float = 0.20,  # Ordre dans la séquence (P)
    w4: float = 0.15,  # Compatibilité acoustique / changement de locuteur (A)
    tau_gap: float = 5.0,
    sigma_dur: float = 0.6
) -> pd.DataFrame:
    """Calcule le score de la baseline mathématique dans [0, 1]."""
    out = df.copy()

    # T : décroissance exponentielle avec l'écart temporel (1 si gap = 0s)
    out["T_score"] = np.exp(-out["time_gap"] / tau_gap)

    # D : gaussienne centrée sur log(duration_ratio) = 0 (durées proches => proche de 1)
    out["D_score"] = np.exp(-(out["log_duration_ratio"] ** 2) / (2 * sigma_dur ** 2))

    # P : 1 si immédiatement consécutifs (tgt_idx == src_idx + 1), décroît sinon
    out["P_score"] = 1.0 / out["index_diff"]

    # A : compatibilité acoustique (changement de locuteur attendu entre source et cible)
    out["A_score"] = out["speaker_change_proxy"].clip(0, 1)

    out["baseline_score"] = (
        w1 * out["T_score"]
        + w2 * out["D_score"]
        + w3 * out["P_score"]
        + w4 * out["A_score"]
    )
    return out