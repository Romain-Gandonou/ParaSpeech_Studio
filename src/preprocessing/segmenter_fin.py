from pathlib import Path
import csv
import numpy as np
import soundfile as sf
import librosa
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

torch.set_num_threads(1)

from src.preprocessing.segmenter import (
    obtenir_chemins_projet,
    calculer_ratio_silence,
    obtenir_chemin_csv_versionne,
)

def segmenter_fin(chemin_audio: Path, source_id: str, modele_vad, racine: Path):
    dossier_seg = racine / "data" / "processed" / "segments_v03" / source_id
    dossier_ann = racine / "data" / "annotations"
    dossier_seg.mkdir(parents=True, exist_ok=True)

    # Lecture et passage forcé en 16 kHz mono pour Silero VAD
    signal, sr = librosa.load(chemin_audio, sr=16000, mono=True)
    duree_totale_s = len(signal) / sr

    # Paramètres plus fins pour séparer orateur et interprète
    intervalles = get_speech_timestamps(
        signal,
        modele_vad,
        sampling_rate=sr,
        threshold=0.60,              # moins sensible à la réverbération
        min_speech_duration_ms=500,  # garde les phrases courtes ("Bonjour")
        min_silence_duration_ms=200, # coupe dès 0,2 s de pause
        max_speech_duration_s=10,
        speech_pad_ms=50,            # marge courte pour ne pas recoller les segments
        return_seconds=False,
    )

    chemin_csv_seg = obtenir_chemin_csv_versionne(dossier_ann, source_id, "segments")
    colonnes_seg = [
        "segment_id", "source_id", "debut_s", "fin_s", "duree_s",
        "silence_apres_s", "role", "langue", "locuteur",
        "amplitude_max", "rms", "ratio_silence", "zcr", "fichier_audio",
    ]

    with open(chemin_csv_seg, mode="w", encoding="utf-8", newline="") as f_seg:
        ecrivain = csv.DictWriter(f_seg, fieldnames=colonnes_seg)
        ecrivain.writeheader()

        for idx, inter in enumerate(intervalles, start=1):
            debut_ech, fin_ech = inter["start"], inter["end"]
            seg_audio = signal[debut_ech:fin_ech]
            debut_s, fin_s = debut_ech / sr, fin_ech / sr
            duree_s = len(seg_audio) / sr
            fin_sil = intervalles[idx]["start"] / sr if idx < len(intervalles) else duree_totale_s
            duree_sil = max(0.0, fin_sil - fin_s)

            seg_id = f"{source_id}_SEG{idx:04d}"
            chemin_wav = dossier_seg / f"{seg_id}.wav"
            sf.write(chemin_wav, seg_audio, samplerate=sr, subtype="PCM_16")

            amp_max = float(np.max(np.abs(seg_audio))) if len(seg_audio) > 0 else 0.0
            rms = float(np.sqrt(np.mean(seg_audio**2))) if len(seg_audio) > 0 else 0.0
            ratio_sil = calculer_ratio_silence(seg_audio)
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=seg_audio)[0]))

            ecrivain.writerow({
                "segment_id": seg_id, "source_id": source_id,
                "debut_s": round(debut_s, 4), "fin_s": round(fin_s, 4),
                "duree_s": round(duree_s, 4), "silence_apres_s": round(duree_sil, 4),
                "role": "", "langue": "", "locuteur": "",
                "amplitude_max": round(amp_max, 6), "rms": round(rms, 6),
                "ratio_silence": round(ratio_sil, 4), "zcr": round(zcr, 6),
                "fichier_audio": str(chemin_wav.relative_to(racine)),
            })

    print(f"[OK] {source_id} : {len(intervalles)} segments -> {chemin_csv_seg.name}")

if __name__ == "__main__":
    racine = obtenir_chemins_projet()
    modele_vad = load_silero_vad()
    dossier_extrait = racine / "data" / "processed" / "audio" / "extrait"

    for wav in sorted(dossier_extrait.glob("*.wav")):
        if wav.name.startswith("V002"):
            sid = "V002"
        elif wav.name.startswith("V003"):
            sid = "V003"
        else:
            sid = "V001"
        print(f"Traitement {sid} ({wav.name})...")
        segmenter_fin(wav, sid, modele_vad, racine)
