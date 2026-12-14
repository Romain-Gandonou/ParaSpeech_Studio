import glob
import subprocess
from pathlib import Path
import pandas as pd

PAIRS_FILE = Path("data/annotations/pairs_to_label.csv")
LABELED_FILE = Path("data/annotations/pairs_labeled.csv")


def find_audio_map() -> dict:
    """Associe chaque video_id à son fichier .wav extrait."""
    wavs = sorted(glob.glob("data/processed/audio/extrait/*.wav"))
    mapping = {}
    for w in wavs:
        name = Path(w).name
        if name.startswith("V002"):
            mapping["V002"] = w
        elif name.startswith("V003"):
            mapping["V003"] = w
        else:
            mapping["V001"] = w
    return mapping


def play_clip(audio_path: str, start: float, duration: float):
    """Joue un extrait audio avec ffplay (sans fenêtre vidéo)."""
    if not audio_path or not Path(audio_path).exists():
        print("  [Audio introuvable pour lecture auto]")
        return
    try:
        subprocess.run(
            [
                "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", audio_path
            ],
            check=False
        )
    except FileNotFoundError:
        print("  [ffplay non installé : ouvrez le fichier audio manuellement aux timestamps affichés]")


def build_sample(df: pd.DataFrame, v001_n: int = 80) -> pd.DataFrame:
    """Sélectionne toutes les paires de V002/V003 + un échantillon stratifié de V001."""
    other = df[df["video_id"] != "V001"]
    v1 = df[df["video_id"] == "V001"].sort_values("baseline_score")

    # Prend moitié scores élevés, moitié scores faibles/moyens pour équilibrer les classes
    half = v001_n // 2
    v1_sample = pd.concat([v1.head(half), v1.tail(half)])
    sample = pd.concat([other, v1_sample]).drop_duplicates(subset=["pair_id"])
    return sample.sample(frac=1.0, random_state=42).reset_index(drop=True)


def main():
    audio_map = find_audio_map()

    if LABELED_FILE.exists():
        sample = pd.read_csv(LABELED_FILE)
        print(f"Reprise de l'annotation depuis {LABELED_FILE}")
    else:
        df = pd.read_csv(PAIRS_FILE)
        sample = build_sample(df, v001_n=80)
        sample["label"] = pd.NA
        sample.to_csv(LABELED_FILE, index=False)
        print(f"Échantillon créé : {len(sample)} paires dans {LABELED_FILE}")

    todo = sample[sample["label"].isna()]
    done = len(sample) - len(todo)
    print(f"Progression : {done}/{len(sample)} paires annotées.")
    print("Commandes : [1] Bonne paire | [0] Mauvaise paire | [r] Réécouter | [s] Passer | [q] Quitter\n")

    for idx, row in todo.iterrows():
        vid = row["video_id"]
        audio = audio_map.get(vid)

        print("-" * 60)
        print(f"Paire {row['pair_id']} | Vidéo: {vid} | Baseline: {row['baseline_score']:.3f}")
        print(f"  SOURCE : {row['src_start']:.2f}s -> {row['src_end']:.2f}s ({row['src_duration']:.2f}s)")
        print(f"  CIBLE  : {row['tgt_start']:.2f}s -> {row['tgt_end']:.2f}s ({row['tgt_duration']:.2f}s) | Écart: {row['time_gap']:.2f}s")

        while True:
            print("  > Lecture SOURCE...")
            play_clip(audio, row["src_start"], row["src_duration"])
            print("  > Lecture CIBLE...")
            play_clip(audio, row["tgt_start"], row["tgt_duration"])

            choice = input("Verdict [1=Oui, 0=Non, r=Réécouter, s=Passer, q=Quitter] : ").strip().lower()
            if choice in ("0", "1"):
                sample.at[idx, "label"] = int(choice)
                sample.to_csv(LABELED_FILE, index=False)
                break
            elif choice == "r":
                continue
            elif choice == "s":
                break
            elif choice == "q":
                print(f"Sauvegardé dans {LABELED_FILE}. Vous pourrez reprendre plus tard.")
                return
            else:
                print("Entrée non reconnue.")

    labeled_count = sample["label"].notna().sum()
    print(f"\nTerminé ! {labeled_count} paires annotées dans {LABELED_FILE}.")


if __name__ == "__main__":
    main()
