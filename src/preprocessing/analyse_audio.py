
"""
Script de lecture, visualisation et extraction de métadonnées audio.
Parcourt le dossier 'data/processed/audio/extrait', génère les graphiques
amplitude/durée dans 'reports/graphiques/' et enregistre les informations
dans 'data/audio.csv' en sautant les fichiers déjà traités.
"""

import csv
from pathlib import Path
import numpy as np
import librosa
import matplotlib.pyplot as plt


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


def charger_audios_deja_traites(chemin_csv: Path) -> set:
    """
    Lit le fichier 'data/audio.csv' s'il existe et retourne l'ensemble (set)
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


def sauvegarder_graphique_amplitude(
    signal: np.ndarray,
    sr: int,
    duree: float,
    nom_audio: str,
    dossier_sortie: Path,
) -> Path:
    """
    Trace la courbe d'amplitude en fonction du temps (durée),
    la sauvegarde dans 'reports/graphiques/' au format PNG
    et retourne le chemin du fichier image créé.
    """
    # Calcul de l'axe des temps en secondes pour chaque échantillon
    temps = np.arange(len(signal)) / sr

    # Création de la figure
    plt.figure(figsize=(14, 5))
    plt.plot(temps, signal, color="steelblue", linewidth=0.5, alpha=0.85)

    # Habillage du graphique
    plt.title(f"Forme d'onde : {nom_audio} (Durée : {duree:.2f}s | SR : {sr} Hz)")
    plt.xlabel("Temps (secondes)")
    plt.ylabel("Amplitude (normalisée)")
    plt.xlim(0, duree)
    plt.ylim(-1.05, 1.05)  # Échelle fixe entre -1 et 1 pour comparer les audios entre eux
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    # Sauvegarde de l'image et libération de la mémoire
    chemin_image = dossier_sortie / f"{Path(nom_audio).stem}_amplitude.png"
    plt.savefig(chemin_image, dpi=150)
    plt.close()

    return chemin_image

def sauvegarder_graphique_zcr(
    zcr_frames: np.ndarray,
    sr: int,
    hop_length: int,
    duree: float,
    nom_audio: str,
    dossier_sortie: Path,
) -> Path:
    """
    Trace l'évolution du Zero-Crossing Rate (ZCR) dans le temps,
    la sauvegarde dans 'reports/graphiques/' au format PNG
    et retourne le chemin du fichier image créé.
    """
    # Conversion des index de fenêtres (frames) en secondes pour l'axe X
    temps_zcr = librosa.frames_to_time(np.arange(len(zcr_frames)), sr=sr, hop_length=hop_length)

    # Création de la figure ZCR
    plt.figure(figsize=(14, 4))
    plt.plot(temps_zcr, zcr_frames, color="darkorange", linewidth=0.8, alpha=0.9)

    # Ligne de repère visuelle pour identifier les zones de bruit intense ou d'applaudissements
    plt.axhline(0.15, color="red", linestyle="--", linewidth=1, label="Seuil suspect (0.15)")

    # Habillage du graphique
    plt.title(f"Zero-Crossing Rate (ZCR) : {nom_audio} (Durée : {duree:.2f}s)")
    plt.xlabel("Temps (secondes)")
    plt.ylabel("Taux ZCR")
    plt.xlim(0, duree)
    plt.ylim(0, max(0.3, float(np.max(zcr_frames)) * 1.1) if len(zcr_frames) > 0 else 0.3)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    # Sauvegarde de l'image et libération de la mémoire
    chemin_image_zcr = dossier_sortie / f"{Path(nom_audio).stem}_zcr.png"
    plt.savefig(chemin_image_zcr, dpi=150)
    plt.close()

    return chemin_image_zcr


def analyser_et_enregistrer_audio(
    chemin_audio: Path,
    dossier_graphiques_amplitude: Path,
    dossier_graphiques_zcr: Path,
    racine_projet: Path,
) -> dict:
    """
    Charge un fichier audio en mono avec librosa, génère ses graphiques
    (amplitude et ZCR) et retourne un dictionnaire contenant ses métadonnées.
    """
    # 1. Chargement du signal en mono (mono=True) à sa fréquence d'origine (sr=None)
    signal, sr = librosa.load(chemin_audio, sr=None, mono=True)

    # 2. Calcul des informations fondamentales
    nb_echantillons = len(signal)
    duree_secondes = nb_echantillons / sr if sr > 0 else 0.0
    hop_length = 512  # Taille du pas (en échantillons) entre deux fenêtres d'analyse ZCR

    # 3. Calcul des indicateurs d'énergie et de bruit (utiles pour détecter bruit / saturation)
    if nb_echantillons > 0:
        amplitude_max = float(np.max(np.abs(signal)))
        energie_rms = float(np.sqrt(np.mean(signal**2)))
        energie_moyenne = float(np.mean(signal))
        variance = float(np.var(signal))  # Variance statistique autour de la moyenne
        # Calcul du Zero-Crossing Rate fenêtre par fenêtre, puis sa moyenne globale
        zcr_frames = librosa.feature.zero_crossing_rate(y=signal, hop_length=hop_length)[0]
        zcr_moyen = float(np.mean(zcr_frames))
        # Taux d'échantillons atteignant le plafond numérique (>= 0.999) : preuve objective d'écrêtage
        taux_ecretage_pct = float(np.mean(np.abs(signal) >= 0.999) * 100.0)

    else:
        amplitude_max = energie_rms = energie_moyenne = variance = zcr_moyen = 0.0
        zcr_frames = np.array([])

    # 4. Génération et sauvegarde du graphique amplitude / durée
    chemin_image = sauvegarder_graphique_amplitude(
        signal=signal,
        sr=sr,
        duree=duree_secondes,
        nom_audio=chemin_audio.name,
        dossier_sortie=dossier_graphiques_amplitude,
    )

    # 5. Génération et sauvegarde du graphique ZCR / durée
    chemin_image_zcr = sauvegarder_graphique_zcr(
        zcr_frames=zcr_frames,
        sr=sr,
        hop_length=hop_length,
        duree=duree_secondes,
        nom_audio=chemin_audio.name,
        dossier_sortie=dossier_graphiques_zcr,
    )

    # 6. Retour des métadonnées structurées pour le fichier CSV
    return {
        "nom_fichier": chemin_audio.name,
        "chemin_relatif": str(chemin_audio.relative_to(racine_projet)),
        "chemin_graphique": str(chemin_image.relative_to(racine_projet)),
        "chemin_graphique_zcr": str(chemin_image_zcr.relative_to(racine_projet)),
        "frequence_echantillonnage_hz": sr,
        "duree_secondes": round(duree_secondes, 4),
        "nombre_echantillons": nb_echantillons,
        "amplitude_max": round(amplitude_max, 6),
        "energie_rms_moyenne": round(energie_rms, 6),
        "energie_moyenne": round(energie_moyenne, 6),
        "variance": round(variance, 6),
        "zcr_moyen": round(zcr_moyen, 6),
        "taux_ecretage_pct": round(taux_ecretage_pct, 6)
    }


def executer_pipeline_audio():
    """
    Fonction principale : parcourt le dossier d'extraction audio, saute les
    fichiers déjà présents dans 'data/processed/audio.csv' et traite uniquement les nouveaux.
    """
    # Définition des chemins du projet
    racine = obtenir_chemins_projet()
    dossier_audio = racine / "data" / "processed" / "audio" / "extrait"
    dossier_graphiques_amplitude = racine / "reports" / "graphiques" / "amplitude"
    dossier_graphiques_ZCR = racine / "reports" / "graphiques" / "images_ZCR"
    fichier_csv = racine / "data" / "processed" / "audio.csv"

    # Vérification de l'existence du dossier source
    if not dossier_audio.exists():
        print(f"[ERREUR] Le dossier source est introuvable : {dossier_audio}")
        return

    # Création des dossiers de destination si nécessaire
    dossier_graphiques_amplitude.mkdir(parents=True, exist_ok=True)
    dossier_graphiques_ZCR.mkdir(parents=True, exist_ok=True)
    fichier_csv.parent.mkdir(parents=True, exist_ok=True)

    # Récupération des fichiers déjà traités
    audios_traites = charger_audios_deja_traites(fichier_csv)
    print(f"Audios déjà enregistrés dans {fichier_csv.name} : {len(audios_traites)}")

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
        "chemin_graphique",
        "chemin_graphique_zcr",
        "frequence_echantillonnage_hz",
        "duree_secondes",
        "nombre_echantillons",
        "amplitude_max",
        "energie_rms_moyenne",
        "energie_moyenne",
        "variance",
        "zcr_moyen",
        "taux_ecretage_pct",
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
            if chemin_audio.name in audios_traites:
                print(f"[SAUTÉ] {chemin_audio.name} (déjà traité)")
                ignores += 1
                continue

            print(f"[TRAITEMENT] {chemin_audio.name}...")
            try:
                infos_audio = analyser_et_enregistrer_audio(
                    chemin_audio=chemin_audio,
                    dossier_graphiques_amplitude=dossier_graphiques_amplitude,
                    dossier_graphiques_zcr=dossier_graphiques_ZCR,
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
    print(f"Graphiques amplitude dans : {dossier_graphiques_amplitude}")
    print(f"Graphiques ZCR dans : {dossier_graphiques_ZCR}")


if __name__ == "__main__":
    executer_pipeline_audio()
