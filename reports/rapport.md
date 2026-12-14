
# ParaSpeech Africa — ParaSpeech Studio

## Rapport scientifique et technique intermédiaire — Phases 0 et 1

**Projet fil rouge :** ParaSpeech Africa (ParaSpeech Studio)

- **Institution :** Académie des Mathématiques Appliquées (AMA) — PIIA, Cohorte 2 (Spécialité Machine Learning)
- **Équipe :** Ablo Romain GANDONOU & Loukouma Paul-Marie WENSEN'NA
- **Mentor :** Obed EGUEDJI
- **Dépôt GitHub :** [github.com/Romain-Gandonou/ParaSpeech_Studio](https://github.com/Romain-Gandonou/ParaSpeech_Studio)
- **Livrables couverts :** V0 (Kick-off & Gouvernance) et V1 (Data Pipeline & Entrepôt SQLite)

---

## Sommaire

- [Résumé exécutif](#résumé-exécutif-abstract)
- [1. Contexte, problématique et objectifs des Phases 0 et 1](#1-contexte-problématique-et-objectifs-des-phases-0-et-1)
- [2. Phase 0 : Gouvernance des données, reproductibilité et architecture logicielle](#2-phase-0--gouvernance-des-données-reproductibilité-et-architecture-logicielle)
- [3. Phase 1 : Modélisation mathématique et pipeline de traitement du signal](#3-phase-1--modélisation-mathématique-et-pipeline-de-traitement-du-signal)
- [4. Résultats quantitatifs et analyse comparative (_v01 vs _v02)](#4-résultats-quantitatifs-et-analyse-comparative-_v01-vs-_v02)
- [5. Références scientifiques, institutionnelles et outils logiciels](#5-références-scientifiques-institutionnelles-et-outils-logiciels)
- [6. Perspectives immédiates : transition vers la Phase 2](#6-perspectives-immédiates--transition-vers-la-phase-2-v2--ml-alignment)

---

## Résumé exécutif (Abstract)

Les langues africaines peu dotées souffrent d'un manque critique de corpus parallèles structurés nécessaires à l'entraînement des modèles d'intelligence artificielle vocale. Pourtant, des milliers de contenus audiovisuels (prédications, conférences, discours publics) présentent une structure naturellement bilingue par interprétation consécutive.

Ce rapport documente la conception, la modélisation mathématique et l'implémentation logicielle des **Phases 0 et 1** du projet **ParaSpeech Africa**. Nous avons établi une architecture reproductible sous contrôle de version, conçu un pipeline complet de traitement du signal audio (extraction FFmpeg à $16\ \text{kHz}$, standardisation Mono, suppression du décalage continu et normalisation par crête à $0{,}95$) et développé un système de segmentation par détection d'activité vocale (Silero VAD) consolidé dans un entrepôt relationnel SQLite (`paraspeech.db`).

Sur un corpus pilote bilingue **Français → Fon** de **55 minutes et 52 secondes** ($3\,352{,}6\ \text{s}$), deux configurations expérimentales de segmentation ont été évaluées :

- la version **V1 (`_v01`)**, basée uniquement sur les pauses naturelles (**280 segments**, **283 silences**) ;
- la version **V2 (`_v02`)**, bornée à $15\ \text{s}$ maximum (**408 segments**, **306 silences**).

Cette analyse comparative met en évidence le compromis fondamental entre pureté des frontières prosodiques et contrôle de la longueur des séquences avant l'alignement supervisé en Phase 2.

> **Observation centrale :** couper brutalement à 15 secondes (`max_speech_duration_s=15`) tranche parfois au milieu d'une phrase, alors que le découpage aux silences naturels (`_v01`, 280 segments) respectait les frontières acoustiques. La comparaison entre `_v01` et `_v02` fournit la preuve expérimentale de ce compromis.

---

## 1. Contexte, problématique et objectifs des Phases 0 et 1

### 1.1 Ancrage institutionnel et linguistique

Au Bénin, la Stratégie Nationale d'Intelligence Artificielle et des Mégadonnées (SNIAM 2023–2027) et l'initiative gouvernementale **JaimeMaLangue** (lancée en novembre 2025) soulignent l'urgence de constituer des ressources linguistiques numériques exploitables pour les langues nationales.

Bien que notre corpus pilote cible le couple **Français (`fr`) → Fon (`fon`)**, l'architecture de **ParaSpeech Studio** est conçue pour être **agnostique de la langue** : elle repose exclusivement sur les propriétés physiques et temporelles du signal acoustique afin d'être généralisable à toute paire de langues à faibles ressources.

### 1.2 Problématique traitée en V0 et V1

> Comment transformer une matière audiovisuelle brute, hétérogène et non structurée en un jeu de données acoustiques normalisé, segmenté, quantifié et interrogeable, sans recourir prématurément à des modèles lourds de reconnaissance automatique de la parole (ASR), tout en mesurant objectivement les biais introduits par les paramètres de traitement du signal ?

---

## 2. Phase 0 : Gouvernance des données, reproductibilité et architecture logicielle

### 2.1 Structure modulaire du dépôt

L'espace de travail sépare strictement les médias bruts, les traitements intermédiaires, les registres versionnés et le code source :

```text
paraspeech/
├── app/                     # Interface applicative (Phase 6 - Streamlit)
├── data/
│   ├── raw/                 # Médias audiovisuels bruts (ignorés par Git)
│   ├── processed/           # Pistes extraites, normalisées, segments et registres CSV
│   ├── annotations/         # Tables de segments et silences versionnées (_v01, _v02...)
│   └── paraspeech.db        # Entrepôt relationnel SQLite (généré, ignoré par Git)
├── notebooks/               # Exploration visuelle et prototypage (Jupyter)
├── reports/
│   └── graphiques/          # Visualisations temporelles et fréquentielles (Amplitude, ZCR)
├── src/
│   ├── preprocessing/       # Scripts du pipeline V1 (extraction, normalisation, VAD, SQL)
│   ├── alignment/           # Génération et notation des paires (Phase 2)
│   ├── features/            # Ingénierie des variables acoustiques
│   ├── models/              # Modèles supervisés sauvegardés (.joblib)
│   ├── evaluation/          # Métriques scientifiques et analyse d'erreurs
│   └── utils/               # Automatisation documentaire (update_readme.py)
└── tests/                   # Tests unitaires et validation d'intégrité
```

### 2.2 Gouvernance, traçabilité et sécurité Git

- **Convention de nommage et versionnement non destructif :** chaque source reçoit un identifiant immuable (`V001`, `V002`, `V003`), propagé à ses dérivés (`V001_SEG0001.wav`, `V001_SIL0001`). Toute modification de paramétrage génère un nouveau fichier incrémental (`_v01.csv`, `_v02.csv`) afin de préserver l'historique expérimental.
- **Protection des données et automatisation :** le fichier `.gitignore` exclut les médias lourds (`*.mp4`, `*.wav`), les bases binaires locales (`*.db`) et les secrets (`.env`). Un hook Git `pre-commit` exécute `src/utils/update_readme.py` à chaque validation pour maintenir l'arborescence documentaire à jour.

---

## 3. Phase 1 : Modélisation mathématique et pipeline de traitement du signal

Le pipeline V1 implémente la chaîne complète :

$$
\text{Vidéo brute}
\longrightarrow \text{Extraction FFmpeg}
\longrightarrow \text{Analyse native}
\longrightarrow \text{Normalisation}
\longrightarrow \text{VAD \& Silences}
\longrightarrow \text{Base SQLite}
$$

### 3.1 Standardisation acoustique et audit d'échantillonnage

Scripts concernés : `analyse_audio.py` et `normalise.py`.

#### 1. Échantillonnage à $f_s = 16\,000\ \text{Hz}$

D'après le théorème d'échantillonnage de Nyquist-Shannon, la fréquence maximale reconstructible sans repliement spectral vaut :

$$
f_{\max} = \frac{f_s}{2} = \frac{16\,000}{2} = 8\,000\ \text{Hz}
$$

**Signification des variables :**

- $f_s$ : fréquence d'échantillonnage, c'est-à-dire le nombre d'échantillons capturés par seconde, en $\text{Hz}$ ;
- $f_{\max}$ : fréquence acoustique maximale conservée sans distorsion.

> **Correction d'audit technique :** lors d'une première analyse avec `librosa.load` sans l'argument `sr=None`, le rééchantillonnage par défaut à $22\,050\ \text{Hz}$ avait provoqué un dépassement d'interpolation (*intersample peak*) artificiel à $1{,}195652$. Après correction (`sr=None`), la mesure directe sur les fichiers WAV 16-bit extraits à $16\,000\ \text{Hz}$ confirme que les crêtes natives sont strictement bornées dans $[-1{,}0\ ;\ +1{,}0]$ ($1{,}0$ sur `V001`, $0{,}997742$ sur `V002`, $0{,}999969$ sur `V003`), avec un taux d'écrêtage réel négligeable ($0{,}000057\,\%$ sur `V001`, soit 30 échantillons sur $52{,}26$ millions).

#### 2. Réduction en canal Mono

$$
x_{\text{mono}}[n] = \frac{x_L[n] + x_R[n]}{2}
$$

**Signification des variables :**

- $n \in \{0, 1, \dots, N-1\}$ : indice temporel discret ;
- $x_L[n]$ et $x_R[n]$ : amplitudes respectives des canaux stéréo gauche et droit ;
- $x_{\text{mono}}[n]$ : signal monophonique résultant.

#### 3. Suppression du décalage continu (DC Offset)

$$
x_c[n] = x_{\text{mono}}[n] - \bar{x},
\qquad
\text{avec }
\bar{x} = \frac{1}{N}\sum_{n=0}^{N-1} x_{\text{mono}}[n]
$$

**Signification des variables :**

- $N$ : nombre total d'échantillons du fichier ;
- $\bar{x}$ : moyenne empirique, c'est-à-dire la composante continue ;
- $x_c[n]$ : signal centré autour de $0$, éliminant toute asymétrie et les clics aux frontières de découpe.

#### 4. Normalisation par crête avec marge de sécurité ($0{,}95$)

$$
x_{\text{norm}}[n]
= 0{,}95 \times
\frac{x_c[n]}{\max_{0 \le k < N} \left|x_c[k]\right|}
$$

**Signification des variables :**

- $\max_{0 \le k < N} \left|x_c[k]\right|$ : amplitude maximale absolue observée ;
- $0{,}95$ : facteur d'atténuation de sécurité ($-0{,}45\ \text{dBFS}$) garantissant une marge avant saturation ;
- $x_{\text{norm}}[n]$ : signal normalisé final.

> **Note méthodologique :** la normalisation par crête homogénéise l'amplitude maximale à $0{,}95$ sur toutes les sources, sans égaliser artificiellement l'énergie moyenne (RMS).

---

### 3.2 Descripteurs physiques extraits par segment

Script concerné : `segmenter.py`.

Chaque segment vocal $s$, composé de $M$ échantillons ($s[0], s[1], \dots, s[M-1]$), est caractérisé par cinq mesures.

#### 1. Durée du segment ($D$)

$$
D = \frac{M}{f_s}
$$

**Signification :** $D$ est la durée en secondes, $M$ le nombre d'échantillons du segment et $f_s = 16\,000\ \text{Hz}$.

#### 2. Amplitude maximale ($A_{\max}$)

$$
A_{\max} = \max_{0 \le n < M} \left|s[n]\right|
$$

**Signification :** $s[n] \in [-1, 1]$ est l'amplitude normalisée à l'indice $n$, et $\left|s[n]\right|$ sa valeur absolue.

#### 3. Énergie quadratique moyenne (RMS — *Root Mean Square*)

$$
\text{RMS}(s) = \sqrt{\frac{1}{M}\sum_{n=0}^{M-1} s[n]^2}
$$

**Signification :** $s[n]^2$ est la puissance instantanée à l'échantillon $n$, et $\text{RMS}(s)$ mesure l'intensité énergétique moyenne perçue du segment.

#### 4. Ratio de silence interne relatif ($R_{\text{sil}}$)

$$
R_{\text{sil}}(s)
= \frac{1}{M}\sum_{n=0}^{M-1}
\mathbb{I}\left(\left|s[n]\right| < \alpha \cdot \text{RMS}(s)\right),
\qquad \text{avec } \alpha = 0{,}15
$$

**Signification :**

- $\alpha = 0{,}15$ : facteur d'échelle relatif ;
- $\mathbb{I}(\cdot)$ : fonction indicatrice valant $1$ si la condition est vraie et $0$ sinon.

> **Justification de la correction :** un seuil absolu fixe ($\tau = 0{,}01$) était fortement anticorrélé au RMS ($r_s = -0{,}975$), mesurant le volume global plutôt que les pauses internes. L'utilisation d'un seuil adaptatif proportionnel à $\text{RMS}(s)$ permet de quantifier réellement la proportion de respirations et de micro-pauses à l'intérieur de chaque segment, indépendamment du volume du locuteur.

#### 5. Taux de passage par zéro (ZCR — *Zero Crossing Rate*)

$$
\text{ZCR}(s)
= \frac{1}{2(M-1)}
\sum_{n=1}^{M-1}
\left|\text{sgn}(s[n]) - \text{sgn}(s[n-1])\right|
$$

**Signification :** $\text{sgn}(x) \in \{-1, 0, +1\}$ est la fonction signe ; $\text{ZCR}(s) \in [0, 1]$ mesure la fréquence moyenne des oscillations du signal. Il permet notamment de discriminer les voyelles voisées des consonnes fricatives ou des bruits impulsifs.

---

### 3.3 Segmentation par détection d'activité vocale (Silero VAD)

Nous avons retenu **Silero VAD** avec les paramètres suivants :

```python
threshold = 0.5
min_silence_duration_ms = 400
min_speech_duration_ms = 1000
speech_pad_ms = 150
```

Ces paramètres permettent de détecter les zones de parole active et de consigner les silences dans un registre dédié, sans générer de fichiers audio inutiles.

---

## 4. Résultats quantitatifs et analyse comparative (_v01 vs _v02)

### 4.1 Synthèse consolidée de l'entrepôt SQLite (`data/paraspeech.db`)

La base de données relationnelle `data/paraspeech.db` est structurée en quatre tables liées par clés étrangères, avec `PRAGMA foreign_keys = ON` :

- `sources`
- `audios`
- `segments`
- `silences`

Elle consolide les métriques suivantes pour la dernière version (`_v02`) :

| Source | Paire de langues | Durée totale (s) | Nb segments (_v02) | Nb silences (_v02) | Durée moy. segment (s) | Parole cumulée (s) | RMS moyen | ZCR moyen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V001 | fr → fon | 3 266,4 | 392 | 288 | 7,07 | 2 771,2 | 0,1386 | 0,1383 |
| V002 | fr → fon | 47,3 | 9 | 10 | 2,71 | 24,4 | 0,1364 | 0,0892 |
| V003 | fr → fon | 38,9 | 7 | 8 | 2,74 | 19,2 | 0,1473 | 0,1008 |
| **Total** | **fr → fon** | **3 352,6** | **408** | **306** | **6,89** | **2 814,8** | **0,1387** | **0,1366** |

### 4.2 Analyse comparative des deux versions de segmentation (_v01 vs _v02)

| Critère expérimental | Version 1 (_v01 : sans plafond) | Version 2 (_v02 : `max_speech_duration_s=15`) | Interprétation scientifique et auditive |
|---|---|---|---|
| Nombre total de segments (V001) | 264 | 392 | $+128$ découpes supplémentaires sur les tirades continues. |
| Durée maximale observée | $116{,}68\ \text{s}$ | $14{,}93\ \text{s}$ | Élimination des blocs géants incompatibles avec les modèles vocaux. |
| Segments $> 20\ \text{s}$ (part du temps) | 40 segments ($56\,\%$ du temps) | 0 segment ($0\,\%$) | Contrôle strict de la longueur maximale. |
| Fidélité prosodique à l'écoute | Supérieure (coupe uniquement aux pauses) | Moins naturelle (coupe parfois au milieu d'une phrase) | Un plafond dur à $15\ \text{s}$ introduit des coupures syntaxiques arbitraires lorsque le locuteur parle sans pause. |

### 4.3 Distribution acoustique et limites identifiées (auto-critique)

1. **Hétérogénéité temporelle de V001 :** l'analyse de la distribution du $\text{RMS}$ sur V001 montre une montée progressive de l'intensité sonore dans la seconde moitié de l'enregistrement. Entre $0\ \text{s}$ et $2\,050\ \text{s}$, $73\,\%$ des segments ont un $\text{RMS} < 0{,}07$ (parole posée), tandis qu'après $2\,400\ \text{s}$, la médiane du $\text{RMS}$ dépasse $0{,}32$ en raison des chants collectifs et des applaudissements.

2. **Déséquilibre du corpus pilote :** la source V001 représente $97{,}4\,\%$ de la durée totale du corpus pilote ($3\,266{,}4\ \text{s}$ sur $3\,352{,}6\ \text{s}$). L'ajout de nouvelles sources variées et la finalisation des autorisations de diffusion dans `videos.csv` sont indispensables pour garantir la capacité de généralisation des modèles.

3. **Biais de marge sur les silences :** l'ajout d'une marge de garde de $150\ \text{ms}$ de chaque côté des segments réduit artificiellement la durée apparente des pauses courtes (`silence_apres_s` descendant à $0{,}148\ \text{s}$ pour une pause détectée de $0{,}400\ \text{s}$), et les coupures forcées à $15\ \text{s}$ en `_v02` créent des intervalles nuls ($0{,}0\ \text{s}$). En Phase 2, le calcul de proximité temporelle utilisera les bornes brutes avant *padding*.

---

## 5. Références scientifiques, institutionnelles et outils logiciels

### 5.1 Cadre stratégique et linguistique

- Gouvernement du Bénin — *Stratégie Nationale d'Intelligence Artificielle et des Mégadonnées (SNIAM) 2023–2027* & Projet *JaimeMaLangue* (2025).
- Duquenne, P.-A., et al. (2023). *SpeechMatrix: A Large-Scale Mined Corpus of Multilingual Speech-to-Speech Translations*. Proceedings of ACL 2023.

### 5.2 Traitement du signal et détection d'activité vocale

- Silero Team (2021). *Silero VAD: pre-trained enterprise-grade Voice Activity Detector* — [github.com](https://github.com)
- McFee, B., et al. (2015). *librosa: Audio and Music Signal Analysis in Python*. Proceedings of the 14th Python in Science Conference — [librosa.org](https://librosa.org)
- Shannon, C. E. (1949). *Communication in the Presence of Noise*. Proceedings of the IRE.

### 5.3 Outils d'ingénierie et de stockage

- Python 3
- NumPy — [numpy.org](https://numpy.org)
- Pandas — [pandas.pydata.org](https://pandas.pydata.org)
- SoundFile — [python-soundfile.readthedocs.io](https://python-soundfile.readthedocs.io)
- FFmpeg — [ffmpeg.org](https://ffmpeg.org)
- SQLite — [sqlite.org](https://sqlite.org)

---

## 6. Perspectives immédiates : transition vers la Phase 2 (V2 — ML Alignment)

Sur la branche `Phase2`, les travaux s'articulent autour de quatre étapes :

1. **Génération des paires candidates** $(S_i, T_j)$ dans `src/alignment/`, à partir des segments de `data/paraspeech.db`, en privilégiant les frontières prosodiques naturelles `_v01` filtrées sur les zones de parole.

2. **Annotation manuelle pilote** ($Y \in \{0, 1\}$) d'un échantillon représentatif de paires candidates, afin de constituer la vérité terrain supervisée.

3. **Implémentation de la baseline mathématique explicable :**

   $$
   \text{Score}(S_i, T_j) = w_1 T + w_2 D + w_3 P + w_4 A
   $$

   **Signification des variables :**

   - $(S_i, T_j)$ : paire candidate composée du segment source $S_i$ et du segment cible $T_j$ ;
   - $T \in [0, 1]$ : score de proximité temporelle ;
   - $D \in [0, 1]$ : score de cohérence des durées ;
   - $P \in \{0, 1\}$ : score d'ordre séquentiel ;
   - $A \in [0, 1]$ : score de compatibilité acoustique (contraste RMS/ZCR) ;
   - $w_1, w_2, w_3, w_4$ : poids positifs normalisés, avec $\sum_{k=1}^{4} w_k = 1$.

4. **Comparaison de six algorithmes supervisés :**
   - Régression Logistique
   - KNN
   - SVM
   - Arbre de décision
   - Random Forest
   - Gradient Boosting

   Ces modèles seront évalués à l'aide de l'Accuracy, de la Précision, du Rappel, du F1-score et de la matrice de confusion.

### Décision scientifique pour la Phase 2

L'analyse auditive conduit à une décision claire pour la Phase 2 : **utiliser `_v01`, qui coupe aux vraies pauses prosodiques, en filtrant simplement les segments de chants/musique (`rms < 0.25`) et les tirades géantes (`duree_s <= 35`)**, plutôt que de couper aveuglément toutes les 15 secondes.

### Première brique de la Phase 2

Le script `src/alignment/generer_paires.py` générera les paires candidates $(S_i, T_j)$ avec toutes les variables demandées par la checklist :

- durées des segments ;
- ratio des durées ;
- distance temporelle ;
- RMS ;
- ratio de silence ;
- position relative ;
- changement de signature acoustique.

Il exportera ensuite le fichier prêt à annoter, avec la variable cible $Y \in \{0, 1\}$.

## Phase 2 — Machine Learning supervisé (Alignement V2)

### 2.1 Formulation du problème
L'alignement semi-automatique entre la parole source et son interprétation consécutive est formulé comme un problème de **classification binaire supervisée**. Pour chaque paire candidate de segments $(S_i, T_j)$ issue d'une même vidéo, la variable cible $Y$ est définie par :

$$Y = \begin{cases} 1 & \text{si } T_j \text{ est l'interprétation de } S_i, \\ 0 & \text{sinon.} \end{cases}$$

### 2.2 Affinage de la segmentation avant alignement (`v02` → `v03`)
Lors de l'inspection auditive des premières paires issues de la segmentation V1 (`v02` : 392 segments pour `V001`, 9 pour `V002`, 7 pour `V003`), il est apparu que l'interprète enchaînait souvent très rapidement après l'orateur (pause inférieure à 400 ms). Une segmentation plus fine (`src/preprocessing/segmenter_fin.py`) a donc été produite avec Silero VAD (`threshold=0.60`, `min_speech_duration_ms=500`, `min_silence_duration_ms=200`, `max_speech_duration_s=10`, `speech_pad_ms=50`), portant le corpus à **710 segments** (`V001` : 672, `V002` : 20, `V003` : 18) dans `data/annotations/V00*_segments_v03.csv`.

### 2.3 Paires candidates, features et baseline mathématique
Les paires candidates sont générées dans `src/alignment/candidate_pairs.py` (`max_lookahead=3`, `max_gap_sec=15.0` s) et décrites par 16 features dans `src/features/pair_features.py` (durées et ratios, écart temporel, différence d'indices, RMS, ratio de silence, position relative, ZCR et `speaker_change_proxy`).

La baseline mathématique (`src/alignment/baseline.py`) calcule :

$$\text{Score} = 0.35\,T + 0.30\,D + 0.20\,P + 0.15\,A$$

### 2.4 Annotation et protocole d'évaluation
Un jeu de **69 paires** (`V001` : 26 négatives / 4 positives ; `V002` : 16 / 5 ; `V003` : 14 / 4 ; soit **56 négatives et 13 positives**) a été annoté manuellement via `src/alignment/annotate_sample.py` (`data/annotations/pairs_labeled.csv`).

Les modèles sont comparés dans `src/models/train_alignment.py` par validation croisée **`GroupKFold` (3 folds sur `video_id`)** pour éviter toute fuite de données entre vidéos, avec standardisation (`StandardScaler`) et gestion du déséquilibre (`class_weight="balanced"`).

### 2.5 Résultats comparatifs (`models/phase2_metrics.json`)

| Modèle | Accuracy | Precision | Recall | F1-score | ROC-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Mathématique (seuil 0,5) | 0,5507 | 0,2857 | **0,9231** | 0,4364 | 0,7582 | 12 | 30 | 1 |
| Régression Logistique | 0,7826 | 0,4500 | 0,6923 | 0,5455 | 0,7940 | 9 | 11 | 4 |
| KNN ($k=5$, distance) | 0,7826 | 0,3333 | 0,1538 | 0,2105 | 0,8228 | 2 | 4 | 11 |
| SVM (RBF) | 0,7246 | 0,3636 | 0,6154 | 0,4571 | 0,7280 | 8 | 14 | 5 |
| Arbre de décision (`max_depth=4`) | 0,8551 | **0,7143** | 0,3846 | 0,5000 | 0,6745 | 5 | 2 | 8 |
| **Random Forest (`n=200`, `depth=5`)** | **0,8551** | 0,6000 | 0,6923 | **0,6429** | **0,8475** | **9** | **6** | **4** |
| Gradient Boosting | 0,8116 | 0,5000 | 0,3846 | 0,4348 | 0,8118 | 5 | 5 | 8 |

**Conclusion V2 :** Random Forest surpasse nettement la baseline mathématique (F1 : **0,6429** vs 0,4364 ; ROC-AUC : **0,8475** vs 0,7582) en divisant les faux positifs par 5 (6 contre 30). Le modèle est sauvegardé dans `models/alignment_classifier_v2.joblib` et appliqué à l'ensemble des paires via `src/models/predict_alignment.py` (`data/processed/pairs_scored_v2.csv`).

### 2.6 Matrice de confusion du modèle retenu (Random Forest)

Sur les 69 paires annotées évaluées en validation croisée `GroupKFold` (3 folds par vidéo) :

| Réel \ Prédit | Prédit `0` (Mauvaise paire) | Prédit `1` (Bonne paire) | Total |
| :--- | :---: | :---: | :---: |
| **Réel `0` (Mauvaise paire)** | **50** (TN) | **6** (FP) | 56 |
| **Réel `1` (Bonne paire)** | **4** (FN) | **9** (TP) | 13 |
| **Total** | 54 | 15 | **69** |

* **Graphique comparatif des modèles :** `reports/graphiques/phase2/comparaison_modeles_v2.png`
* **Matrices de confusion :** `reports/graphiques/phase2/matrice_confusion_v2.png`
