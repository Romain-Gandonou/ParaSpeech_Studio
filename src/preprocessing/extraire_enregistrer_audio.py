import os
import subprocess
import json
import csv
import cv2
from pathlib import Path

# Définition des chemins selon l'arborescence officielle de ParaSpeech
fichier = Path(__file__).resolve()
RACINE = fichier.parents[2]
DOSSIER_RAW = RACINE / "data" / "raw"
DOSSIER_AUDIO = RACINE / "data" / "processed" / "audio" / "extrait"
FICHIER_REGISTRE = RACINE / "data" / "processed" / "videos.csv"


def charger_videos_deja_traitees(chemin_csv: Path) -> set:
    """Lit videos.csv s'il existe et retourne l'ensemble des video_id déjà enregistrés."""
    deja_traitees = set()
    if chemin_csv.exists():
        with open(chemin_csv, mode="r", encoding="utf-8", newline="") as f:
            for ligne in csv.DictReader(f):
                if ligne.get("video_id"):
                    deja_traitees.add(ligne["video_id"])
    return deja_traitees


def inspecter_et_extraire_tout():
    # 1. S'assurer que les dossiers de sortie existent
    os.makedirs(DOSSIER_AUDIO, exist_ok=True)
    FICHIER_REGISTRE.parent.mkdir(parents=True, exist_ok=True)

    # 2. Charger les vidéos déjà traitées pour éviter les doublons
    videos_traitees = charger_videos_deja_traitees(FICHIER_REGISTRE)

    # 3. Préparer l'en-tête du CSV s'il n'existe pas encore
    fichier_existe = FICHIER_REGISTRE.exists() and FICHIER_REGISTRE.stat().st_size > 0
    if not fichier_existe:
        with open(FICHIER_REGISTRE, mode="w", newline="", encoding="utf-8") as f:
            ecrivain = csv.writer(f)
            ecrivain.writerow([
                "video_id", "provenance", "titre", "date",
                "licence_ou_autorisation", "langue_source",
                "langue_interpretation", "fichier_original",
                "duree_s", "frequence_hz", "fps", "resolution",
            ])

    EXTENSIONS_VIDEOS = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".webm")

    # 4. Parcourir les vidéos triées par nom dans data/raw/
    for nom_fichier in sorted(os.listdir(DOSSIER_RAW)):
        if not nom_fichier.lower().endswith(EXTENSIONS_VIDEOS):
            continue

        video_id = os.path.splitext(nom_fichier)[0]

        # Contrôle anti-doublon : saute la vidéo si elle est déjà dans videos.csv
        if video_id in videos_traitees:
            print(f"[SAUTÉ] {video_id} (déjà présent dans videos.csv)")
            continue

        chemin_video_complete = os.path.join(DOSSIER_RAW, nom_fichier)
        nom_audio = f"{video_id}.wav"
        chemin_audio_complet = os.path.join(DOSSIER_AUDIO, nom_audio)

        print(f"--- Traitement de {video_id} ---")

        # 5. Inspection vidéo avec valeurs par défaut sécurisées
        fps = 0.0
        resolution = "Inconnue"
        cap = cv2.VideoCapture(chemin_video_complete)
        if cap.isOpened():
            fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
            largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            resolution = f"{largeur}x{hauteur}"
            cap.release()

        # 6. Appel à FFPROBE (Inspection audio et durée exacte)
        commande_probe = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            chemin_video_complete,
        ]
        resultat_probe = subprocess.run(commande_probe, capture_output=True, text=True)
        infos = json.loads(resultat_probe.stdout)

        duree = infos.get("format", {}).get("duration", "0")
        frequence = 0
        for flux in infos.get("streams", []):
            if flux.get("codec_type") == "audio":
                frequence = flux.get("sample_rate", 0)
                break

        # 7. Appel à FFMPEG (Extraction audio en WAV 16 kHz PCM 16-bit)
        commande_ffmpeg = [
            "ffmpeg", "-y",
            "-i", chemin_video_complete,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            chemin_audio_complet,
        ]
        subprocess.run(commande_ffmpeg, capture_output=True)

        # 8. Enregistrement dans videos.csv
        with open(FICHIER_REGISTRE, mode="a", newline="", encoding="utf-8") as f:
            ecrivain = csv.writer(f)
            ecrivain.writerow([
                video_id,
                "YouTube (à compléter)",
                "Titre à compléter",
                "En attente",
                "En attente d'autorisation",
                "fr",
                "fon",
                nom_fichier,
                duree,
                frequence,
                fps,
                resolution,
            ])

        print(f"✅ {video_id} traité et enregistré dans le registre.")


if __name__ == "__main__":
    inspecter_et_extraire_tout()
