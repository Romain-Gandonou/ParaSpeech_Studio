"""
Script de segmentation vocale V1 (Phase 1 - ParaSpeech).
Combine Silero VAD (détection rapide des vraies pauses vocales sans surchauffe CPU),
le rangement par sous-dossier source et les 5 mesures acoustiques du cahier des charges.
"""

import csv
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

# 1 seul thread CPU : exécution en 2 secondes et zéro surchauffe
torch.set_num_threads(1)

def obtenir_chemins_projet() -> Path:
    chemin_actuel = Path(__file__).resolve()
    for parent in chemin_actuel.parents:
        if (parent / "data").exists() and (parent / "src").exists():
            return parent
    return chemin_actuel.parents[2]

def extraire_source_id(nom_fichier: str) -> str:
    return Path(nom_fichier).stem.split("_")[0]

def obtenir_chemin_csv_versionne(dossier_annotations: Path, source_id: str, type_table: str) -> Path:
    version = 1
    while True:
        chemin_candidat = dossier_annotations / f"{source_id}_{type_table}_v{version:02d}.csv"
        if not chemin_candidat.exists():
            return chemin_candidat
        version += 1

def calculer_ratio_silence(segment: np.ndarray, facteur_relatif: float = 0.15) -> float:
    """
    Calcule la proportion d'échantillons sous un seuil RELATIF au niveau RMS du segment
    (mesure les vraies pauses internes, indépendamment du volume global).
    """
    if len(segment) == 0:
        return 1.0
    rms_seg = float(np.sqrt(np.mean(segment**2)))
    if rms_seg == 0.0:
        return 1.0
    seuil_relatif = facteur_relatif * rms_seg
    return float(np.sum(np.abs(segment) < seuil_relatif) / len(segment))


def segmenter_phase1_vad(
    chemin_audio: Path,
    modele_vad,
    dossier_segments: Path,
    dossier_annotations: Path,
    racine: Path,
) -> int:
    source_id = extraire_source_id(chemin_audio.name)
    dossier_seg_source = dossier_segments / source_id
    dossier_seg_source.mkdir(parents=True, exist_ok=True)

    # 1. Lecture de l'audio normalisé (16 kHz, Mono)
    signal, sr = sf.read(chemin_audio, dtype="float32")
    duree_totale_s = len(signal) / sr if sr > 0 else 0.0

    # 2. Détection des pauses vocales naturelles (Silero VAD)
    # - min_silence_duration_ms=400 : coupe dès qu'il y a une vraie pause de 0,4s
    # - speech_pad_ms=150 : ajoute 150ms avant/après pour éviter les coupures brusques
    # - min_speech_duration_ms=1000 : élimine les micro-bruits (< 1s)
    intervalles = get_speech_timestamps(
        signal,
        modele_vad,
        sampling_rate=sr,
        threshold=0.5,
        min_speech_duration_ms=1000,
        min_silence_duration_ms=400,
        max_speech_duration_s=15,
        speech_pad_ms=150,
        return_seconds=False,
    )

    if not intervalles:
        print(f"  [ATTENTION] Aucun segment valide trouvé dans {chemin_audio.name}")
        return 0

    chemin_csv_seg = obtenir_chemin_csv_versionne(dossier_annotations, source_id, "segments")
    chemin_csv_sil = obtenir_chemin_csv_versionne(dossier_annotations, source_id, "silences")

    colonnes_seg = [
        "segment_id", "source_id", "debut_s", "fin_s", "duree_s",
        "silence_apres_s", "role", "langue", "locuteur",
        "amplitude_max", "rms", "ratio_silence", "zcr", "fichier_audio",
    ]
    colonnes_sil = ["silence_id", "source_id", "debut_s", "fin_s", "duree_s"]

    compteur_silence = 1

    with open(chemin_csv_seg, mode="w", encoding="utf-8", newline="") as f_seg, \
         open(chemin_csv_sil, mode="w", encoding="utf-8", newline="") as f_sil:

        ecrivain_seg = csv.DictWriter(f_seg, fieldnames=colonnes_seg)
        ecrivain_seg.writeheader()
        ecrivain_sil = csv.DictWriter(f_sil, fieldnames=colonnes_sil)
        ecrivain_sil.writeheader()

        debut_premier_s = intervalles[0]["start"] / sr
        if debut_premier_s > 0.05:
            ecrivain_sil.writerow({
                "silence_id": f"{source_id}_SIL{compteur_silence:04d}",
                "source_id": source_id, "debut_s": 0.0,
                "fin_s": round(debut_premier_s, 4), "duree_s": round(debut_premier_s, 4),
            })
            compteur_silence += 1

        for idx, inter in enumerate(intervalles, start=1):
            debut_ech, fin_ech = inter["start"], inter["end"]
            seg_audio = signal[debut_ech:fin_ech]
            debut_s, fin_s = debut_ech / sr, fin_ech / sr
            duree_s = len(seg_audio) / sr

            if idx < len(intervalles):
                fin_silence = intervalles[idx]["start"] / sr
            else:
                fin_silence = duree_totale_s
            duree_silence = max(0.0, fin_silence - fin_s)

            if duree_silence > 0.05:
                ecrivain_sil.writerow({
                    "silence_id": f"{source_id}_SIL{compteur_silence:04d}",
                    "source_id": source_id, "debut_s": round(fin_s, 4),
                    "fin_s": round(fin_silence, 4), "duree_s": round(duree_silence, 4),
                })
                compteur_silence += 1

            seg_id = f"{source_id}_SEG{idx:04d}"
            chemin_wav = dossier_seg_source / f"{seg_id}.wav"
            sf.write(chemin_wav, seg_audio, samplerate=sr, subtype="PCM_16")

            amp_max = float(np.max(np.abs(seg_audio))) if len(seg_audio) > 0 else 0.0
            rms = float(np.sqrt(np.mean(seg_audio**2))) if len(seg_audio) > 0 else 0.0
            ratio_sil = calculer_ratio_silence(seg_audio)
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=seg_audio)[0]))

            ecrivain_seg.writerow({
                "segment_id": seg_id, "source_id": source_id,
                "debut_s": round(debut_s, 4), "fin_s": round(fin_s, 4),
                "duree_s": round(duree_s, 4), "silence_apres_s": round(duree_silence, 4),
                "role": "", "langue": "", "locuteur": "",
                "amplitude_max": round(amp_max, 6), "rms": round(rms, 6),
                "ratio_silence": round(ratio_sil, 4), "zcr": round(zcr, 6),
                "fichier_audio": str(chemin_wav.relative_to(racine)),
            })

    print(f"  [OK] {len(intervalles)} segments -> {dossier_seg_source.relative_to(racine)}/ ({chemin_csv_seg.name})")
    print(f"  [OK] {compteur_silence - 1} silences -> {chemin_csv_sil.name}")
    return len(intervalles)

def executer():
    racine = obtenir_chemins_projet()
    dossier_norm = racine / "data" / "processed" / "audio" / "normalise"
    dossier_seg = racine / "data" / "processed" / "segments"
    dossier_ann = racine / "data" / "annotations"

    dossier_seg.mkdir(parents=True, exist_ok=True)
    dossier_ann.mkdir(parents=True, exist_ok=True)

    modele_vad = load_silero_vad()
    total_segments = 0

    for fichier in sorted(dossier_norm.glob("*.wav")):
        source_id = extraire_source_id(fichier.name)
        dossier_seg_source = dossier_seg / source_id
        if dossier_seg_source.exists() and any(dossier_seg_source.glob(f"{source_id}_SEG*.wav")):
            print(f"[SAUTÉ] {fichier.name}")
            continue
        print(f"[SEGMENTATION V1] {fichier.name}...")
        total_segments += segmenter_phase1_vad(fichier, modele_vad, dossier_seg, dossier_ann, racine)

    print("-" * 50)
    print(f"Segmentation terminée : {total_segments} segments générés.")

if __name__ == "__main__":
    executer()
