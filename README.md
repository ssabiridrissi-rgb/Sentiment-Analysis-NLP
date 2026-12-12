<div align="center">

# 🎬 From Movie Reviews to Sentiment Insights

**Analyse de sentiment d'avis de films IMDb : spaCy · NLTK · Excel · Naive Bayes · Streamlit**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.8-09A3D5?logo=spacy&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-3.10-154F5B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![tests](https://img.shields.io/badge/tests-19%20passed-2ea44f?logo=pytest&logoColor=white)

*Un programme lit des avis de films et dit tout seul s'ils sont **positifs** ou **négatifs**.*

[![Ouvrir l'application](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sentiment-imd.streamlit.app/)

🌐 **Application en ligne : [sentiment-imd.streamlit.app](https://sentiment-imd.streamlit.app/)**

📘 **[Guide complet du projet (PDF, 39 pages)](docs/Guide_Projet_Sentiment_NLP.pdf)** : chaque étape expliquée simplement, avec des captures du code commenté.

<br>

<img src="docs/images/app/live_analyzer.png" width="90%" alt="Analyseur : la copie corrigée, mots décisifs soulignés et verdict dans la marge">

<sub><i>L'application en action : le modèle souligne les mots décisifs (rouge = négatif, vert = positif), écrit son verdict dans la marge, et compare les 4 prétraitements sur le même avis.</i></sub>

</div>

---

## ✨ En bref

<table>
<tr>
<td align="center" width="25%"><h3>7 000</h3>avis IMDb analysés<br><sub>5 000 train · 2 000 test</sub></td>
<td align="center" width="25%"><h3>2</h3>bibliothèques NLP comparées<br><sub>spaCy · NLTK</sub></td>
<td align="center" width="25%"><h3>4</h3>modèles Naive Bayes<br><sub>4 prétraitements</sub></td>
<td align="center" width="25%"><h3>83,4 %</h3>d'accuracy<br><sub>meilleur modèle, sur le test</sub></td>
</tr>
</table>

---

## 📌 Sommaire

1. [Le problème](#-1-le-problème)
2. [La solution en un schéma](#-2-la-solution-en-un-schéma)
3. [Le dataset](#-3-le-dataset)
4. [Les 5 parties du TP](#-4-les-5-parties-du-tp)
5. [Les 4 expériences de classification](#-5-les-4-expériences-de-classification)
6. [Résultats](#-6-résultats)
7. [L'application Streamlit](#-7-lapplication-streamlit)
8. [Le guide PDF et le code commenté](#-8-le-guide-pdf-et-le-code-commenté)
9. [Architecture du code](#-9-architecture-du-code)
10. [Installation et exécution](#-10-installation-et-exécution)
11. [Choix techniques et pièges évités](#-11-choix-techniques-et-pièges-évités)
12. [Limites et pistes d'amélioration](#-12-limites-et-pistes-damélioration)

---

## 🎯 1. Le problème

Une plateforme de films reçoit **des milliers d'avis écrits**. Les lire un par un prend trop de temps.

On construit donc une chaîne de traitement qui :

| # | Objectif | Outil |
|---|---|---|
| 1 | Charger et explorer de vrais avis IMDb | `pandas` |
| 2 | Analyser leur langue (tokens, phrases, grammaire, lemmes, racines, entités, stopwords) et comparer deux bibliothèques | **spaCy** et **NLTK** |
| 3 | Ranger les résultats, une ligne par avis | **Excel** (`openpyxl`) |
| 4 | Prédire **POSITIVE / NEGATIVE** avec 4 prétraitements différents | **Multinomial Naive Bayes** |
| 5 | Présenter le tout de façon interactive | **Streamlit** |

---

## 🧭 2. La solution en un schéma

```mermaid
flowchart LR
    A["📂 <b>A · Explorer</b><br/>7 000 avis IMDb<br/>contrôle qualité"]:::a
    B["🧠 <b>B · spaCy</b><br/>tokens · phrases · POS<br/>lemmes · entités"]:::b
    C["🔤 <b>C · NLTK</b><br/>même analyse<br/>+ stemming"]:::c
    D["📊 <b>D · Excel</b><br/>1 ligne par avis<br/>19 colonnes"]:::d
    E["🤖 <b>E · Modèles</b><br/>4 × Naive Bayes<br/>comparés"]:::e
    F["🖥️ <b>Streamlit</b><br/>application web"]:::f

    A --> B --> D
    A --> C --> D
    D --> E --> F

    classDef a fill:#2f6fed,stroke:#1d4fb8,color:#fff
    classDef b fill:#0b7f5f,stroke:#075c45,color:#fff
    classDef c fill:#c2410c,stroke:#8f300a,color:#fff
    classDef d fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef e fill:#d42f35,stroke:#9f1f24,color:#fff
    classDef f fill:#0e7a8a,stroke:#095561,color:#fff
```

**Ce qui arrive à un avis, de l'entrée à la prédiction :**

```mermaid
flowchart LR
    T["✍️ « The acting was <b>not good</b> and the story was boring.<br/>I would <b>never</b> watch it again. »"]:::in
    P["🧹 Préparation<br/>minuscules · &lt;br /&gt; retirés<br/>négations gardées"]:::step
    V["🔢 CountVectorizer<br/>not:1 · good:1 · not good:1 …"]:::step
    N["⚖️ Naive Bayes<br/>additionne les indices<br/>de chaque mot"]:::step
    O["🔴 <b>NEGATIVE</b><br/>P(pos) ≈ 0,002"]:::out
    T --> P --> V --> N --> O

    classDef in fill:#eef1f7,stroke:#9aa3b5,color:#1d2433
    classDef step fill:#fdecec,stroke:#d42f35,color:#1d2433
    classDef out fill:#d42f35,stroke:#9f1f24,color:#fff
```

> 💡 **Analogie** : un correcteur qui n'a jamais vu de film mais a lu 5 000 avis déjà notés. Il a remarqué que « masterpiece » ou « well done » vont avec les avis positifs, et « waste » ou « not good » avec les négatifs. Face à un nouvel avis, il additionne ces indices. C'est le principe de Naive Bayes.

---

## 🗃️ 3. Le dataset

**IMDb Large Movie Review Dataset (aclImdb)**, Stanford : <https://ai.stanford.edu/~amaas/data/sentiment/> (archive de 84 Mo).

```mermaid
flowchart TB
    R[("🗄️ aclImdb<br/>4 × 12 500 avis")]:::db
    R -->|"tirage, graine 42"| TR["🟦 <b>TRAIN · 5 000 avis</b><br/>2 500 positifs + 2 500 négatifs<br/><i>pour apprendre</i>"]:::train
    R -->|"tirage, graine 42"| TE["🟥 <b>TEST · 2 000 avis</b><br/>1 000 positifs + 1 000 négatifs<br/><i>pour évaluer, jamais vu à l'entraînement</i>"]:::test

    classDef db fill:#1d2433,stroke:#1d2433,color:#fff
    classDef train fill:#2f6fed,stroke:#1d4fb8,color:#fff
    classDef test fill:#d42f35,stroke:#9f1f24,color:#fff
```

- Seuls `train/pos`, `train/neg`, `test/pos` et `test/neg` sont utilisés (les 50 000 avis non étiquetés ne sont pas extraits).
- Labels : `neg = 0`, `pos = 1`. Colonne lisible `sentiment` = `NEGATIVE` / `POSITIVE`.
- La graine `RANDOM_SEED = 42` ([src/config.py](src/config.py)) garantit le même tirage à chaque exécution.
- Le texte original est conservé tel quel dans `review_text`.
- Le dataset brut n'est pas versionné (trop lourd) : `run_project.ps1` le télécharge automatiquement.

---

## 🧩 4. Les 5 parties du TP

| Partie | Notebook | Questions | Ce qu'on fait | Résultat clé |
|---|---|---|---|---|
| 🟦 **A** · Exploration | [01_data_exploration](notebooks/01_data_exploration.ipynb) | Q1 à Q3 | charger, mesurer, contrôler | 0 avis vide, 0 label manquant, doublons négligeables (≈ 0,25 % du test) |
| 🟩 **B** · spaCy | [02_spacy_pipeline](notebooks/02_spacy_pipeline.ipynb) | Q4 à Q11 | tokens, phrases, POS, lemmes, entités, stopwords, displaCy | en moyenne 304 tokens, 14 phrases et 14 entités par avis ; 48 % de stopwords |
| 🟧 **C** · NLTK | [03_nltk_pipeline](notebooks/03_nltk_pipeline.ipynb) | Q12 à Q17 | même analyse, stemming Porter, lemmes WordNet | accord POS spaCy/NLTK : **94 %** ; lemmes : **95 %** avec POS |
| 🟪 **D** · Excel | [04_excel_data_analysis](notebooks/04_excel_data_analysis.ipynb) | Q18 à Q21 | 7 000 lignes × 19 colonnes, validation, analyse | la longueur ne distingue pas les sentiments |
| 🟥 **E** · Classification | [05_sentiment_classification](notebooks/05_sentiment_classification.ipynb) | Q22 à Q27 | 4 modèles, métriques, McNemar, analyse d'erreurs | meilleure accuracy **83,35 %** |

### spaCy contre NLTK en bref

| | spaCy | NLTK |
|---|---|---|
| Découpage en phrases | s'appuie sur la syntaxe | s'appuie sur la ponctuation |
| Grammaire (POS) | 2 niveaux (`pos_` + `tag_` Penn) | étiquettes Penn |
| Lemmes | intégrés, contextuels | WordNet, a besoin du POS |
| Stemming | ❌ | ✅ Porter |
| Entités nommées | ✅ | ❌ (dans ce projet) |
| Stopwords | 326 mots | 198 mots |

<p align="center">
  <img src="reports/screenshots/displacy_dependency.png" width="85%" alt="Arbre de dépendances displaCy"><br>
  <i>displaCy : arbre de dépendances d'une phrase analysée par spaCy</i>
</p>

---

## 🧪 5. Les 4 expériences de classification

Le **même modèle** est entraîné 4 fois, mais avec un texte préparé différemment :

```mermaid
flowchart LR
    X["📝 Avis brut<br/><i>The movies were not good</i>"]:::in
    X --> O["Original Text<br/><code>The movies were not good</code>"]:::o
    X --> L["spaCy Lemmatization<br/><code>the movie be not good</code>"]:::l
    X --> S["NLTK Stemming<br/><code>the movi were not good</code>"]:::s
    X --> F["Stopword Filtering<br/><code>movies not good</code>"]:::f
    O & L & S & F --> M["🔢 CountVectorizer<br/>+ ⚖️ MultinomialNB"]:::m

    classDef in fill:#eef1f7,stroke:#9aa3b5,color:#1d2433
    classDef o fill:#0b7f5f,stroke:#075c45,color:#fff
    classDef l fill:#2f6fed,stroke:#1d4fb8,color:#fff
    classDef s fill:#c2410c,stroke:#8f300a,color:#fff
    classDef f fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef m fill:#1d2433,stroke:#1d2433,color:#fff
```

Réglages identiques pour les 4, pour une comparaison équitable :

```python
CountVectorizer(lowercase=True, min_df=2, max_df=0.95, ngram_range=(1, 2))  # mots seuls + paires de mots
MultinomialNB()
```

> ⚠️ **Pas de fuite de données** : le vectorizer apprend son vocabulaire (`fit`) **sur le train uniquement**. Le test passe seulement par `transform()`.

<p align="center">
  <img src="docs/images/code/train_model.png" width="85%" alt="Code de train_model"><br>
  <i>Le cœur de l'entraînement (<a href="src/model_training.py">src/model_training.py</a>)</i>
</p>

---

## 🏆 6. Résultats

Sur les **2 000 avis de test** :

| Prétraitement | Vocabulaire | Accuracy | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| 🥇 **Original Text** | 123 816 | **0,8335** | **0,8685** | 0,786 | **0,8252** |
| 🥈 spaCy Lemmatization | 110 794 | 0,8305 | 0,8620 | **0,787** | 0,8228 |
| 🥉 NLTK Stemming | 111 198 | 0,8265 | 0,8592 | 0,781 | 0,8182 |
| Stopword Filtering | 65 350 | 0,8165 | 0,8474 | 0,772 | 0,8080 |

```mermaid
xychart-beta
    title "F1-score par prétraitement (test, 2 000 avis)"
    x-axis ["Original", "spaCy lemmes", "NLTK stems", "Sans stopwords"]
    y-axis "F1" 0.79 --> 0.83
    bar [0.8252, 0.8228, 0.8182, 0.8080]
```

**Comment lire ces résultats :**

- 🟰 **Égalité statistique en tête** : le test de McNemar entre les deux meilleurs donne **p ≈ 0,61** (50 avis où seul le texte original a raison, 44 où seule la version spaCy a raison). L'écart peut venir du hasard.
- ✂️ **Retirer les stopwords fait moins bien** : même en gardant les négations, on perd *very*, *too*, *but*… et des paires utiles comme « too long » ou « very good ».
- 🔁 **Les négations sont essentielles** : sans elles, « not good » deviendrait « good ».
- 🎯 **Précision > rappel** : le meilleur modèle rate surtout des avis positifs (214 faux négatifs contre 119 faux positifs).
- 🙃 **Erreurs typiques** : sarcasme, résumé d'intrigue, comparaisons avec d'autres films, avis mitigés. Un « sac de mots » ne comprend pas le contexte.

<p align="center">
  <img src="reports/figures/model_comparison.png" width="48%" alt="Comparaison des modèles">
  <img src="reports/figures/confusion_matrices.png" width="48%" alt="Matrices de confusion">
</p>

Détails : [reports/final_report.md](reports/final_report.md).

---

## 🖥️ 7. L'application Streamlit

Une application web en 5 pages, qui utilise les vrais modèles entraînés (aucun résultat inventé). **À tester en ligne : [sentiment-imd.streamlit.app](https://sentiment-imd.streamlit.app/)**

| Page | Rôle |
|---|---|
| 📊 **Dashboard** | chiffres clés du dataset, répartition des sentiments, statistiques linguistiques |
| 🔮 **Sentiment Analyzer** | on tape un avis, on choisit un des 4 modèles, il prédit le sentiment avec ses probabilités |
| 🔍 **NLP Explorer** | tokens, POS, lemmes, stems, stopwords, entités et arbre displaCy d'un texte |
| 🏆 **Model Performance** | comparaison des 4 modèles, métriques et matrices de confusion |
| 🗂️ **Dataset Explorer** | filtres sur les 7 000 avis + téléchargement de l'Excel |

<table>
<tr>
<td width="50%"><img src="docs/images/app/live_dashboard.png" alt="Dashboard"><p align="center"><b>Tableau de bord</b></p></td>
<td width="50%"><img src="docs/images/app/live_analyzer.png" alt="Sentiment Analyzer"><p align="center"><b>Analyseur de sentiment</b></p></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/app/live_nlp_explorer.png" alt="NLP Explorer"><p align="center"><b>Explorateur NLP</b></p></td>
<td width="50%"><img src="docs/images/app/live_performance.png" alt="Model Performance"><p align="center"><b>Performances des modèles</b></p></td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/app/live_dataset.png" alt="Dataset Explorer"><p align="center"><b>Explorateur de données</b></p></td>
</tr>
</table>

Si les modèles ou le fichier Excel n'existent pas encore, l'application l'indique clairement au lieu d'afficher de faux résultats.

---

## 📘 8. Le guide PDF et le code commenté

Le dossier [docs/](docs/) contient un **guide de 39 pages** qui explique tout le projet à un débutant : la problématique, chaque partie avec des **captures du vrai code commenté**, les résultats, un lexique avec analogies et les questions probables d'un oral.

<table>
<tr>
<td width="25%"><img src="docs/images/guide/cover.png" alt="Couverture du guide"></td>
<td width="25%"><img src="docs/images/guide/problematique.png" alt="La problématique"></td>
<td width="25%"><img src="docs/images/guide/spacy.png" alt="Partie spaCy"></td>
<td width="25%"><img src="docs/images/guide/bilan.png" alt="Bilan des résultats"></td>
</tr>
<tr>
<td align="center"><sub>Couverture</sub></td>
<td align="center"><sub>La problématique</sub></td>
<td align="center"><sub>Partie B : spaCy</sub></td>
<td align="center"><sub>Bilan</sub></td>
</tr>
</table>

Tout le code (`src/`, `app/`, `tests/` et les cellules des notebooks) est **commenté en français, pas à pas** : chaque fichier a un en-tête qui dit à quelle partie du TP il sert, chaque fonction explique ce qu'elle reçoit, ce qu'elle renvoie et **pourquoi** elle fait les choses ainsi.

<details open>
<summary>🧑‍💻 Aperçu du code commenté</summary>

| Lire les avis (Partie A) | Garder les négations (Partie B) |
|---|---|
| ![load_reviews](docs/images/code/load_reviews.png) | ![remove_stopwords](docs/images/code/remove_stopwords.png) |
| **Stemming NLTK (Partie C)** | **Mesurer la qualité (Partie E)** |
| ![get_stems](docs/images/code/get_stems.png) | ![evaluate](docs/images/code/evaluate.png) |

</details>

Pour régénérer le guide après une modification du code : `python scripts/build_guide.py` (captures et PDF sont recréés automatiquement).

---

## 🏗️ 9. Architecture du code

```mermaid
flowchart TB
    subgraph NB["📓 notebooks/ : racontent et montrent les résultats"]
        N1[01 exploration] ~~~ N2[02 spaCy] ~~~ N3[03 NLTK] ~~~ N4[04 Excel] ~~~ N5[05 classification]
    end
    subgraph SRC["🧱 src/ : le vrai travail, réutilisé partout"]
        CFG[config.py<br/>réglages]:::core
        DL[data_loader.py]:::a
        DV[data_validation.py]:::a
        PP[preprocessing.py]:::core
        SP[spacy_processor.py]:::b
        NP[nltk_processor.py]:::c
        FE[feature_engineering.py]:::d
        MT[model_training.py]:::e
        ME[model_evaluation.py]:::e
        VZ[visualization.py]:::core
    end
    APP["🖥️ app/streamlit_app.py"]:::f
    TST["✅ tests/ (pytest)"]:::core
    NB --> SRC
    APP --> SRC
    TST --> SRC

    classDef core fill:#eef1f7,stroke:#9aa3b5,color:#1d2433
    classDef a fill:#2f6fed,color:#fff
    classDef b fill:#0b7f5f,color:#fff
    classDef c fill:#c2410c,color:#fff
    classDef d fill:#7c3aed,color:#fff
    classDef e fill:#d42f35,color:#fff
    classDef f fill:#0e7a8a,color:#fff
```

```
Sentiment-Analysis-NLP/
├── data/raw/aclImdb/                        dataset IMDb extrait (non versionné)
├── data/processed/imdb_nlp_analysis.xlsx    résultat Excel (feuilles train et test)
├── notebooks/                               les 5 notebooks du rendu (Q1 → Q27)
├── src/                                     code Python réutilisable, commenté pas à pas
├── models/<expérience>/model.joblib         vectorizer + modèle sauvegardés ensemble
├── app/streamlit_app.py                     application graphique
├── tests/                                   tests pytest
├── reports/  outputs/                       figures, captures, rapport final, métriques, prédictions
├── docs/                                    guide PDF + captures du code
├── scripts/build_guide.py                   régénère le guide PDF
├── requirements.txt               dépendances de l'application (utilisé en ligne)
├── requirements-dev.txt           + notebooks, tests, guide PDF
├── run_project.ps1
```

Tout le code de `src/`, `app/`, `tests/` et des notebooks est **commenté en français, pas à pas**, pour être lisible par un débutant.

---

## ⚙️ 10. Installation et exécution

```powershell
# 1. Environnement et bibliothèques (installe aussi le modèle spaCy en_core_web_sm)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt          # tout le projet (requirements.txt seul suffit pour l'application)

# 2. Tout exécuter d'un coup : dataset, 5 notebooks, tests
.\run_project.ps1

# 3. Lancer l'application  →  http://localhost:8501
python -m streamlit run app/streamlit_app.py

# 4. Lancer les tests
python -m pytest tests -v
```

- Les ressources NLTK se téléchargent automatiquement au premier import si elles manquent.
- Le notebook 04 analyse 7 000 avis avec spaCy : compter **environ 20 minutes**. Le premier affichage de l'application lit l'Excel (quelques secondes), ensuite il est en cache.
- Les 4 modèles `.joblib` (~20 Mo) sont inclus pour que l'application fonctionne directement, aussi en ligne ; le notebook 05 les recrée.

<details>
<summary>🪟 Windows 11 : « Une stratégie de contrôle d'application a bloqué ce fichier »</summary>

**Smart App Control** peut bloquer des fichiers natifs : il a bloqué une DLL de `pandas 3.1.2` (d'où `pandas==3.1.1`), `streamlit.exe`, et parfois le `python.exe` du `.venv` lui-même. Dans ce cas, lancez le Python de base en lui indiquant les bibliothèques du projet :

```powershell
$env:PYTHONPATH = ".venv\Lib\site-packages"
& "$env:APPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe" -m streamlit run app\streamlit_app.py
```
</details>

---

## 🛡️ 11. Choix techniques et pièges évités

| Choix | Pourquoi |
|---|---|
| 🎲 Graine `42` + fichiers triés avant le tirage | résultats reproductibles (vérifié par un test) |
| 🚧 `fit` sur le train uniquement | pas de fuite de données : le test ne passe que par `transform()` (vérifié par un test) |
| 🔁 Négations jamais supprimées | « not good » ≠ « good » |
| ✏️ `n't` réécrit `not` | `CountVectorizer` ignore les morceaux d'un seul caractère : `n't` disparaîtrait |
| 🧷 Vectorizer + modèle dans un seul `.joblib` | impossible de les mélanger à la prédiction |
| 🪞 Même fonction `prepare_text` à l'entraînement et dans l'appli | un nouvel avis est préparé exactement comme les avis d'entraînement |
| 🧾 `review_text` jamais modifié | `<br />` nettoyé seulement dans une copie ; caractères invisibles retirés seulement dans l'Excel |
| 📏 Mêmes réglages pour les 4 expériences | comparaison équitable |
| 📐 McNemar | les deux modèles sont évalués sur les mêmes avis : il faut un test apparié |

---

## 🔭 12. Limites et pistes d'amélioration

- **Sac de mots** : le modèle ne comprend ni l'ordre des mots, ni le sarcasme, ni le contexte.
- **Probabilités extrêmes** : Naive Bayes est souvent trop sûr de lui (0 ou 1). Lire ses probabilités comme un score.
- **Balises dans le texte original** : l'expérience « Original Text » voit encore les `<br />`, donc probablement un mot « br » dans son vocabulaire.
- **Pistes** : TF-IDF + régression logistique, validation croisée, ou un modèle transformer (DistilBERT) qui tient compte du contexte.

---

<div align="center">

**Technologies** : Python 3.12 · spaCy 3.8 (`en_core_web_sm`) · NLTK 3.10 · pandas · openpyxl · scikit-learn · matplotlib / seaborn · Streamlit · Jupyter · joblib · pytest

Versions exactes : [requirements.txt](requirements.txt) (application) et [requirements-dev.txt](requirements-dev.txt) (tout le projet)

</div>
