
"""
Script de construction de la base de données relationnelle SQLite (Phase 1 - ParaSpeech).

Rôle scientifique :
Consolide l'ensemble des métadonnées hétérogènes (vidéos brutes, pistes audio normalisées,
segments vocaux et silences) dans un entrepôt relationnel unique 'data/paraspeech.db'
garantissant l'intégrité référentielle, l'absence de doublons et l'interrogeabilité SQL.
"""

import sqlite3
from pathlib import Path
import pandas as pd


def obtenir_chemins_projet() -> Path:
    """
    Détermine automatiquement la racine du projet 'paraspeech'
    peu importe le sous-dossier depuis lequel le script est lancé.
    """
    chemin_actuel = Path(__file__).resolve()
    for parent in chemin_actuel.parents:
        if (parent / "data").exists() and (parent / "src").exists():
            return parent
    return chemin_actuel.parents[2]

def obtenir_dernieres_versions_csv(dossier_annotations: Path, type_table: str) -> list[Path]:
    """
    Pour chaque source_id (V001, V002...), ne retient QUE le fichier CSV ayant
    le numéro de version le plus élevé (ex: V001_segments_v02.csv) afin d'éviter
    les doublons de clés primaires lors de la reconstruction SQL.
    """
    derniers_fichiers = {}
    for fichier in sorted(dossier_annotations.glob(f"*_{type_table}_v*.csv")):
        source_id = fichier.stem.split("_")[0]
        # Comme la liste est triée par ordre alphabétique (_v01, _v02...),
        # chaque itération écrase la précédente et garde la dernière version.
        derniers_fichiers[source_id] = fichier
    return list(derniers_fichiers.values())


def initialiser_schema_sql(curseur: sqlite3.Cursor) -> None:
    """
    Définit le modèle relationnel (4 tables liées par clés étrangères) :
    - sources  : table mère des contenus audiovisuels d'origine
    - audios   : caractéristiques techniques des pistes standardisées (16 kHz Mono)
    - segments : unités de parole découpées et leurs 5 descripteurs acoustiques
    - silences : intervalles temporels de pause (sans fichiers audio associés)
    """
    # Activation obligatoire de la vérification des clés étrangères dans SQLite
    curseur.execute("PRAGMA foreign_keys = ON;")

    # 1. Table mère : sources
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS sources (
            source_id TEXT PRIMARY KEY,
            provenance TEXT,
            titre TEXT,
            date TEXT,
            licence_ou_autorisation TEXT,
            langue_source TEXT,
            langue_interpretation TEXT,
            fichier_original TEXT,
            duree_s REAL,
            frequence_hz INTEGER,
            fps REAL,
            resolution TEXT
        );
    """)

    # 2. Table des pistes audio normalisées (relation 1-à-1 avec sources)
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS audios (
            source_id TEXT PRIMARY KEY,
            nom_fichier TEXT NOT NULL,
            chemin_relatif TEXT NOT NULL,
            frequence_echantillonnage_hz INTEGER,
            duree_secondes REAL,
            nombre_echantillons INTEGER,
            amplitude_max REAL,
            energie_rms_moyenne REAL,
            energie_moyenne REAL,
            variance REAL,
            zcr_moyen REAL,
            FOREIGN KEY (source_id) REFERENCES sources(source_id)
        );
    """)

    # 3. Table des segments vocaux (relation N-à-1 avec sources)
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS segments (
            segment_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            debut_s REAL NOT NULL,
            fin_s REAL NOT NULL,
            duree_s REAL NOT NULL,
            silence_apres_s REAL,
            role TEXT,
            langue TEXT,
            locuteur TEXT,
            amplitude_max REAL,
            rms REAL,
            ratio_silence REAL,
            zcr REAL,
            fichier_audio TEXT NOT NULL,
            FOREIGN KEY (source_id) REFERENCES sources(source_id)
        );
    """)

    # 4. Table des silences (relation N-à-1 avec sources)
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS silences (
            silence_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            debut_s REAL NOT NULL,
            fin_s REAL NOT NULL,
            duree_s REAL NOT NULL,
            FOREIGN KEY (source_id) REFERENCES sources(source_id)
        );
    """)


def alimenter_base_donnees(racine: Path, connexion: sqlite3.Connection) -> None:
    """
    Lit les fichiers CSV validés du pipeline et les insère dans les tables SQLite
    en garantissant l'idempotence (aucun doublon en cas de réexécution).
    """
    curseur = connexion.cursor()
    initialiser_schema_sql(curseur)

    # Nettoyage ordonné (enfants d'abord, table mère en dernier) pour permettre la mise à jour propre
    curseur.execute("DELETE FROM silences;")
    curseur.execute("DELETE FROM segments;")
    curseur.execute("DELETE FROM audios;")
    curseur.execute("DELETE FROM sources;")

    # --- A. Chargement de la table 'sources' depuis videos.csv ---
    chemin_videos = racine / "data" / "processed" / "videos.csv"
    if not chemin_videos.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin_videos}")

    df_sources = pd.read_csv(chemin_videos)
    # Harmonisation du nom de la clé primaire (video_id -> source_id)
    if "video_id" in df_sources.columns:
        df_sources = df_sources.rename(columns={"video_id": "source_id"})
    df_sources.to_sql("sources", connexion, if_exists="append", index=False)
    print(f"[OK] Table 'sources'  : {len(df_sources)} enregistrement(s) inséré(s).")

    # --- B. Chargement de la table 'audios' depuis audio_normalise.csv ---
    chemin_audios = racine / "data" / "processed" / "audio_normalise.csv"
    if chemin_audios.exists():
        df_audios = pd.read_csv(chemin_audios)
        # Extraction de 'source_id' à partir de 'nom_fichier' (ex: 'V001.wav' -> 'V001')
        df_audios["source_id"] = df_audios["nom_fichier"].apply(lambda nom: Path(nom).stem.split("_")[0])
        df_audios.to_sql("audios", connexion, if_exists="append", index=False)
        print(f"[OK] Table 'audios'   : {len(df_audios)} enregistrement(s) inséré(s).")

    # --- C. Chargement de la table 'segments' (tous les fichiers *_segments_v*.csv) ---
    dossier_annotations = racine / "data" / "annotations"
    fichiers_segments = obtenir_dernieres_versions_csv(dossier_annotations, "segments")
    total_segments = 0

    for fichier_seg in fichiers_segments:
        df_seg = pd.read_csv(fichier_seg)
        # Remplacement des valeurs manquantes (NaN sur role/langue/locuteur) par None (NULL en SQL)
        df_seg = df_seg.where(pd.notnull(df_seg), None)
        df_seg.to_sql("segments", connexion, if_exists="append", index=False)
        total_segments += len(df_seg)

    print(f"[OK] Table 'segments' : {total_segments} segment(s) inséré(s) depuis {len(fichiers_segments)} fichier(s).")

    # --- D. Chargement de la table 'silences' (tous les fichiers *_silences_v*.csv) ---
    fichiers_silences = obtenir_dernieres_versions_csv(dossier_annotations, "silences")

    total_silences = 0

    for fichier_sil in fichiers_silences:
        df_sil = pd.read_csv(fichier_sil)
        df_sil.to_sql("silences", connexion, if_exists="append", index=False)
        total_silences += len(df_sil)

    print(f"[OK] Table 'silences' : {total_silences} silence(s) inséré(s) depuis {len(fichiers_silences)} fichier(s).")


def afficher_rapport_audit_sql(connexion: sqlite3.Connection) -> None:
    """
    Exécute une requête analytique SQL (JOIN + GROUP BY) pour vérifier la cohérence
    mathématique du dataset V1 et produire les statistiques de synthèse.
    """
    requete_synthese = """
        SELECT
            src.source_id AS Source,
            src.langue_source || ' -> ' || src.langue_interpretation AS Paire_Langues,
            ROUND(src.duree_s, 1) AS Duree_Totale_s,
            COUNT(seg.segment_id) AS Nb_Segments,
            ROUND(AVG(seg.duree_s), 2) AS Duree_Moy_Seg_s,
            ROUND(SUM(seg.duree_s), 1) AS Parole_Cumulee_s,
            ROUND(AVG(seg.rms), 4) AS RMS_Moyen,
            ROUND(AVG(seg.zcr), 4) AS ZCR_Moyen
        FROM sources src
        LEFT JOIN segments seg ON src.source_id = seg.source_id
        GROUP BY src.source_id
        ORDER BY src.source_id;
    """
    df_rapport = pd.read_sql_query(requete_synthese, connexion)
    print("\n" + "=" * 85)
    print("SYNTHÈSE SCIENTIFIQUE DU DATASET V1 (EXTRAITE DE data/paraspeech.db)")
    print("=" * 85)
    print(df_rapport.to_string(index=False))
    print("=" * 85)


def executer_construction_db() -> None:
    """Point d'entrée principal du script."""
    racine = obtenir_chemins_projet()
    chemin_db = racine / "data" / "paraspeech.db"

    print(f"Connexion / Création de la base SQLite : {chemin_db}")
    # Le bloc 'with' garantit une transaction atomique (COMMIT automatique si succès, ROLLBACK si erreur)
    with sqlite3.connect(chemin_db) as connexion:
        alimenter_base_donnees(racine, connexion)
        afficher_rapport_audit_sql(connexion)


if __name__ == "__main__":
    executer_construction_db()
