
"""
Script de lecture, et normalisation audio puis extractions des données.
Parcourt chaque fichier dans le dossier 'data/processed/audio/extrait' 
mettre la fréquence à 16000Hz, mettre sur Mono, normaliser le pic à 0.95, 
enregistrer l'audio normaliser dans 'data/audio/normalise' et ecrire les 
nouveaux informations dans 'data/audio_normalise.csv' tout en sautant 
les fichiers déjà traités.
"""

import csv
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf


def obtenir_chemins_projet() -> Path:
    """
    Détermine automatiquement la racine du projet 'paraspeech'
    peu importe le sous-dossier de 'src/' où se trouve ce script.
    """
    chemin_actuel = Path(__file__).resolve()
    for parent in chemin_actuel.parents:
        if (parent / "data").exists() and (parent / "src").exists():
            return parent
    # Solution de repli : 2 niveaux au-dessus (ex: src/preprocessing/script.py -> paraspeech/)
    return chemin_actuel.parents[2]


def charger_audios_deja_normaliser(chemin_csv: Path) -> set:
    """
    Lit le fichier 'data/audio_normalise.csv' s'il existe et retourne l'ensemble (set)
    des noms de fichiers déjà enregistrés pour éviter de les retraiter.
    """
    deja_traites = set()
    if chemin_csv.exists():
        with open(chemin_csv, mode="r", encoding="utf-8", newline="") as fichier:
            lecteur = csv.DictReader(fichier)
            for ligne in lecteur:
                if "nom_fichier" in ligne and ligne["nom_fichier"]:
                    deja_traites.add(ligne["nom_fichier"])
    return deja_traites


def normaliser_audio(
    chemin_audio: Path,
    dossier_sortie: Path,
    racine_projet: Path,
) -> dict:
    """
    Charge un fichier audio, le convertit en 16 kHz Mono, centre et normalise
    son amplitude à 0.95, le sauvegarde en WAV 16-bit PCM et retourne ses métadonnées.
    """
    # 1. Chargement en 16 000 Hz et Mono
    signal, sr = librosa.load(chemin_audio, sr=16000, mono=True)

    # 2. Suppression du décalage continu (centrage autour de 0)
    signal = signal - np.mean(signal)

    # 3. Normalisation du volume à un pic de 0.95 (protection contre la division par zéro)
    pic_max = float(np.max(np.abs(signal))) if len(signal) > 0 else 0.0
    if pic_max > 0:
        signal = (signal / pic_max) * 0.95

    # 4. Création du chemin de sortie en .wav et sauvegarde en 16-bit PCM
    nom_sortie = f"{chemin_audio.stem}.wav"
    chemin_fichier_sortie = dossier_sortie / nom_sortie
    sf.write(chemin_fichier_sortie, signal, samplerate=sr, subtype="PCM_16")

    # 5. Calcul des nouvelles métadonnées pour vérification dans le CSV
    hop_length = 512  # Taille du pas (en échantillons) entre deux fenêtres d'analyse ZCR
    nb_echantillons = len(signal)
    duree_secondes = nb_echantillons / sr if sr > 0 else 0.0
    amplitude_max = float(np.max(np.abs(signal))) if nb_echantillons > 0 else 0.0
    energie_rms = float(np.sqrt(np.mean(signal**2))) if nb_echantillons > 0 else 0.0
    energie_moyenne = float(np.mean(signal)) if nb_echantillons > 0 else 0.0
    variance = float(np.var(signal)) if nb_echantillons > 0 else 0.0
    # Calcul du Zero-Crossing Rate fenêtre par fenêtre, puis sa moyenne globale
    zcr_frames = librosa.feature.zero_crossing_rate(y=signal, hop_length=hop_length)[0]
    zcr_moyen = float(np.mean(zcr_frames))

    return {
        "nom_fichier": nom_sortie,
        "chemin_relatif": str(chemin_fichier_sortie.relative_to(racine_projet)),
        "frequence_echantillonnage_hz": sr,
        "duree_secondes": round(duree_secondes, 4),
        "nombre_echantillons": nb_echantillons,
        "amplitude_max": round(amplitude_max, 6),
        "energie_rms_moyenne": round(energie_rms, 6),
        "energie_moyenne": round(energie_moyenne, 6),
        "variance": round(variance, 6),
        "zcr_moyen": round(zcr_moyen, 6),
    }


def executer_pipeline_audio():
    """
    Fonction principale : parcourt le dossier d'extraction audio, saute les
    fichiers déjà présents dans 'data/processed/audio_normalise.csv' et traite uniquement les nouveaux.
    """
    # Définition des chemins du projet
    racine = obtenir_chemins_projet()
    dossier_audio = racine / "data" / "processed" / "audio" / "extrait"
    dossier_sortie = racine / "data" / "processed" / "audio" / "normalise"
    fichier_csv = racine / "data" / "processed" / "audio_normalise.csv"

    # Vérification de l'existence du dossier source
    if not dossier_audio.exists():
        print(f"[ERREUR] Le dossier source est introuvable : {dossier_audio}")
        return

    # Création des dossiers de destination si nécessaire
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    fichier_csv.parent.mkdir(parents=True, exist_ok=True)

    # Récupération des fichiers déjà traités
    audios_normaliser = charger_audios_deja_normaliser(fichier_csv)
    print(f"Audios déjà enregistrés dans {fichier_csv.name} : {len(audios_normaliser)}")

    # Extensions audio prises en charge
    extensions_valides = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

    # Liste triée de tous les fichiers audio dans le dossier extrait
    fichiers_audio = sorted(
        [
            f
            for f in dossier_audio.iterdir()
            if f.is_file() and f.suffix.lower() in extensions_valides
        ]
    )

    if not fichiers_audio:
        print(f"Aucun fichier audio trouvé dans : {dossier_audio}")
        return

    # Colonnes du fichier CSV (incluant le graphique ZCR et le ZCR moyen)
    colonnes_csv = [
        "nom_fichier",
        "chemin_relatif",
        "frequence_echantillonnage_hz",
        "duree_secondes",
        "nombre_echantillons",
        "amplitude_max",
        "energie_rms_moyenne",
        "energie_moyenne",
        "variance",
        "zcr_moyen",
    ]

    # Ouverture du CSV en mode ajout ('a' = append) pour conserver l'existant
    fichier_existe_deja = fichier_csv.exists() and fichier_csv.stat().st_size > 0
    nouveaux_traites = 0
    ignores = 0

    with open(fichier_csv, mode="a", encoding="utf-8", newline="") as f_csv:
        ecrivain = csv.DictWriter(f_csv, fieldnames=colonnes_csv)

        # Écrire l'en-tête uniquement si le fichier CSV vient d'être créé
        if not fichier_existe_deja:
            ecrivain.writeheader()

        # Parcours de chaque fichier audio
        for chemin_audio in fichiers_audio:
            nom_sortie = f"{chemin_audio.stem}.wav"
            if nom_sortie in audios_normaliser:
                print(f"[SAUTÉ] {nom_sortie} (déjà traité)")
                ignores += 1
                continue


            print(f"[TRAITEMENT] {chemin_audio.name}...")
            try:
                infos_audio = normaliser_audio(
                    chemin_audio=chemin_audio,
                    dossier_sortie=dossier_sortie,
                    racine_projet=racine,
                )
                # Écriture immédiate de la ligne dans le CSV
                ecrivain.writerow(infos_audio)
                f_csv.flush()
                nouveaux_traites += 1
            except Exception as erreur:
                print(f"[ERREUR] Impossible de traiter {chemin_audio.name} : {erreur}")

    print("-" * 50)
    print(f"Résumé : {nouveaux_traites} nouveau(x) traité(s) | {ignores} sauté(s).")
    print(f"Données enregistrées dans : {fichier_csv}")

if __name__ == "__main__":
    executer_pipeline_audio()
        
            