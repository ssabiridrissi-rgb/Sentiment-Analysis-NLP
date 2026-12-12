# =============================================================
# streamlit_app.py : interface graphique du projet
# Lancement (depuis le dossier du projet) :
#     streamlit run app/streamlit_app.py
#
# Toute la logique NLP / ML vient du dossier src/ :
# ce fichier ne fait QUE de l'affichage.
# =============================================================
#
# À QUOI SERT CE FICHIER ?
# ------------------------
# C'est la "vitrine" du projet : une petite application web qui s'ouvre
# dans le navigateur (par défaut http://localhost:8501). Elle montre les
# résultats du TP (Excel, modèles, graphiques) et permet de tester un
# modèle Naive Bayes sur un avis que l'on écrit soi-même.
#
# Si "streamlit.exe" est bloqué par Windows (Smart App Control), on peut
# lancer l'application autrement :
#     python -m streamlit run app/streamlit_app.py
#
# COMMENT STREAMLIT FONCTIONNE (très important pour comprendre le code)
# ---------------------------------------------------------------------
# 1. Il n'y a PAS de HTML à écrire : chaque appel "st.quelquechose(...)"
#    ajoute un élément à la page (titre, tableau, bouton, graphique...),
#    dans l'ordre où le code est lu.
#
# 2. À CHAQUE interaction (clic sur un bouton, choix dans une liste,
#    texte tapé...), Streamlit RÉEXÉCUTE TOUT CE SCRIPT de la première à
#    la dernière ligne. Analogie : c'est comme si on rechargeait la page
#    en relisant toute la recette depuis le début. La valeur choisie par
#    l'utilisateur est simplement renvoyée par le widget
#    (ex : page = st.sidebar.radio(...) contient la page cliquée).
#
# 3. Comme tout est relu à chaque clic, une opération lente (lire un gros
#    Excel, charger spaCy) serait refaite à chaque fois. D'où le CACHE :
#    - @st.cache_data     : garde en mémoire le RÉSULTAT d'une fonction
#                           (des données : tableau pandas, liste...).
#                           Au 2e appel, Streamlit renvoie une copie du
#                           résultat sans relancer la fonction.
#                           Avec persist="disk", ce résultat est même
#                           sauvegardé sur le disque : il survit à un
#                           redémarrage de l'application.
#    - @st.cache_resource : garde en mémoire un OBJET partagé (un modèle,
#                           une connexion, une bibliothèque chargée...),
#                           créé une seule fois pour toute l'application,
#                           sans copie.
#    Analogie : le cache, c'est un post-it. La première fois on fait le
#    calcul et on note la réponse ; les fois suivantes on lit le post-it.
#
# 4. st.stop() arrête la lecture du script à cet endroit : tout ce qui
#    est en dessous n'est pas affiché pour cette exécution.
#
# LES 5 PAGES DE L'APPLICATION (choisies dans la barre latérale)
# --------------------------------------------------------------
# 1. 📊 Dashboard          : chiffres clés du dataset (nombre d'avis,
#                            positifs, négatifs, train, test), répartition
#                            des sentiments, moyennes linguistiques et
#                            graphiques produits par les notebooks.
# 2. 🔮 Sentiment Analyzer : on écrit un avis en anglais, on choisit un
#                            des modèles entraînés, et on obtient une
#                            VRAIE prédiction (POSITIVE / NEGATIVE) avec
#                            ses probabilités + quelques infos spaCy.
# 3. 🔍 NLP Explorer       : montre comment spaCy et NLTK "voient" un avis
#                            (tokens, POS, lemmes, stems, stopwords,
#                            entités, phrases, schémas displaCy).
# 4. 🏆 Model Performance  : compare les 4 modèles (accuracy, precision,
#                            recall, F1) et affiche leurs matrices de
#                            confusion.
# 5. 🗂️ Dataset Explorer   : parcourir les 7 000 avis du fichier Excel avec
#                            des filtres, voir des statistiques et
#                            télécharger le fichier Excel.
#
# Si un fichier nécessaire (Excel, modèles, métriques) n'existe pas encore,
# l'application affiche un message clair au lieu d'inventer des résultats.
# =============================================================

# --- Imports de la bibliothèque standard de Python ---
import json                  # pour lire le fichier metrics.json (page 4)
import sys                   # pour modifier la liste des dossiers où Python cherche les modules
from pathlib import Path     # pour manipuler les chemins de fichiers proprement

# --- Imports de bibliothèques installées avec pip ---
import pandas as pd          # tableaux de données (DataFrame)
import streamlit as st       # l'outil qui fabrique la page web

# Permet d'importer "src" et "app.components" depuis ce fichier
# Pourquoi ? Streamlit lance ce fichier depuis le dossier "app/". Python ne
# saurait donc pas où trouver le dossier "src/" qui est un niveau au-dessus.
# __file__            = chemin de ce fichier (app/streamlit_app.py)
# .resolve()          = chemin complet et absolu
# .parent.parent      = on remonte de 2 niveaux : app/ puis la racine du projet
ROOT = Path(__file__).resolve().parent.parent
# On ajoute la racine du projet EN PREMIER (position 0) dans la liste des
# dossiers fouillés par "import" : ainsi "from src..." fonctionne.
sys.path.insert(0, str(ROOT))

# Ces imports doivent venir APRÈS sys.path.insert, sinon Python ne trouverait
# pas les dossiers "app" et "src".
# - apply_style, page_header, sentiment_badge : petits outils d'affichage (app/components/ui.py)
# - les chemins et la liste des expériences viennent de src/config.py
#   (un seul endroit pour tous les réglages = pas de chemins copiés-collés partout)
from app.components.ui import apply_style, page_header, sentiment_badge
from src.config import EXCEL_PATH, EXPERIMENTS, FIGURES_DIR, METRICS_DIR

# Réglages généraux de la page : titre de l'onglet du navigateur, icône,
# et layout="wide" pour utiliser toute la largeur de l'écran.
# Remarque : st.set_page_config doit être le premier appel Streamlit du script.
st.set_page_config(page_title="Sentiment AI", page_icon="🎬", layout="wide")
# On ajoute notre petit CSS (couleurs des badges, cartes des métriques...).
apply_style()


# -------------------------------------------------------------
# Chargement des données (mis en cache : lu une seule fois)
# -------------------------------------------------------------
# Le décorateur @st.cache_data "enveloppe" la fonction juste en dessous :
# - le 1er appel lit vraiment l'Excel (lent, ~1 min) ;
# - les appels suivants renvoient directement le résultat mémorisé.
# show_spinner affiche un message d'attente pendant la toute première lecture.
@st.cache_data(persist="disk", show_spinner="Lecture du fichier Excel (seulement la première fois, ~1 min)...")
def load_dataset(excel_date):
    """Lit le fichier Excel (feuilles train + test) et renvoie un seul tableau.

    excel_date : la date de dernière modification du fichier Excel (ou None).
        Streamlit garde un résultat en cache POUR CHAQUE valeur des paramètres.
        Si on régénère l'Excel, sa date change : Streamlit relit donc le
        nouveau fichier au lieu de montrer l'ancienne version.

    persist="disk" : le résultat est gardé sur le disque, la lecture lente
    de l'Excel (7 000 lignes) n'est faite qu'une seule fois.

    Renvoie :
        - un DataFrame pandas avec les 7 000 avis (5 000 train puis 2 000 test),
          la colonne "split" permettant toujours de savoir d'où vient chaque avis ;
        - None si le fichier Excel n'a pas encore été créé (notebook 04 pas lancé).

    """
    # Si le fichier n'existe pas, on renvoie None au lieu de planter :
    # chaque page testera "dataset is None" et affichera un message clair.
    if not EXCEL_PATH.exists():
        return None
    # sheet_name=None : on lit TOUTES les feuilles d'un coup.
    # Résultat = un dictionnaire {"train": DataFrame, "test": DataFrame}.
    # keep_default_na=False : une cellule vide reste une chaîne vide "" et ne
    # devient pas NaN (ex : "entity_texts" vide quand un avis n'a aucune entité).
    sheets = pd.read_excel(EXCEL_PATH, sheet_name=None, keep_default_na=False)
    # On colle les deux feuilles l'une sous l'autre pour n'avoir qu'un tableau.
    # ignore_index=True : on renumérote les lignes 0, 1, 2... sans doublons.
    return pd.concat([sheets["train"], sheets["test"]], ignore_index=True)


# @st.cache_resource : on garde les modules spaCy / NLTK chargés en mémoire,
# partagés par toute l'application. Charger le modèle spaCy prend plusieurs
# secondes : on ne veut le faire qu'une seule fois, pas à chaque clic.
@st.cache_resource
def load_nlp_tools():
    """Charge spaCy et NLTK une seule fois (c'est lent la première fois).

    Renvoie un couple (spacy_processor, nltk_processor) : ce sont les deux
    modules du dossier src/ qui contiennent le modèle spaCy chargé ("nlp"),
    le stemmer NLTK, et les fonctions d'analyse.
    """
    # Import placé DANS la fonction (et pas en haut du fichier) : importer
    # spacy_processor charge le modèle spaCy, ce qui est lent. Ainsi, ce
    # coût n'est payé que si une page en a vraiment besoin.
    from src import nltk_processor, spacy_processor
    return spacy_processor, nltk_processor


def trained_models():
    """Liste des modèles dont le fichier existe vraiment dans models/.

    Exemple de résultat : ["original", "spacy_lemma", "nltk_stemming", "stopword_filtered"]
    (seulement ceux dont le fichier models/<nom>/model.joblib est présent).
    Cela évite de proposer à l'utilisateur un modèle qui n'a jamais été entraîné.
    """
    # Liste vide que l'on va remplir au fur et à mesure
    found = []
    # EXPERIMENTS est un dictionnaire : parcourir un dictionnaire avec "for"
    # donne ses clés ("original", "spacy_lemma", ...).
    for model_name in EXPERIMENTS:
        # On construit le chemin du fichier sauvegardé et on vérifie qu'il existe
        if (ROOT / "models" / model_name / "model.joblib").exists():
            found.append(model_name)
    return found


def show_image(path, caption=""):
    """Affiche une image si elle existe, sinon un message clair.

    path    : chemin (objet Path) de l'image PNG à afficher
    caption : petite légende facultative sous l'image
    Les images sont créées par les notebooks : si on ne les a pas encore
    lancés, on prévient l'utilisateur au lieu de faire planter la page.
    """
    if path.exists():
        # width="stretch" : l'image prend toute la largeur de sa colonne
        st.image(str(path), caption=caption, width="stretch")
    else:
        # st.info = encadré bleu d'information (pas une erreur bloquante)
        st.info(f"Image non disponible : {path.name} (exécutez les notebooks).")


# -------------------------------------------------------------
# Barre latérale : navigation
# -------------------------------------------------------------
# Tout ce qui commence par "st.sidebar." s'affiche dans la colonne de gauche.
st.sidebar.markdown("## 🎬 Sentiment AI")
st.sidebar.caption("Movie Review Intelligence")
# st.sidebar.radio affiche une liste de boutons ronds (un seul choix possible).
# Il RENVOIE le texte de l'option cochée : c'est ce texte, stocké dans "page",
# qui décide plus bas quelle page afficher (les grands if / elif).
# Comme le script est relu à chaque clic, changer d'option = relire le script
# avec une nouvelle valeur de "page".
page = st.sidebar.radio("Navigation", [
    "📊 Dashboard",
    "🔮 Sentiment Analyzer",
    "🔍 NLP Explorer",
    "🏆 Model Performance",
    "🗂️ Dataset Explorer",
])
# Trait de séparation horizontal
st.sidebar.divider()
st.sidebar.caption("IMDb Large Movie Review Dataset · spaCy · NLTK · Multinomial Naive Bayes")

# On charge le dataset UNE fois ici, avant les pages, car plusieurs pages
# l'utilisent. Grâce au cache, cette ligne est presque instantanée après
# la première exécution. dataset vaut None si l'Excel n'existe pas encore.
# On passe la date du fichier Excel : si le fichier change, le cache est relu.
excel_date = EXCEL_PATH.stat().st_mtime if EXCEL_PATH.exists() else None
dataset = load_dataset(excel_date)


# =============================================================
# PAGE 1 : DASHBOARD
# =============================================================
# Vue d'ensemble : combien d'avis, quelle répartition, quelles moyennes.
if page == "📊 Dashboard":
    page_header("Sentiment AI — Movie Review Intelligence", "Analyze. Understand. Predict.")

    # Sans Excel, cette page n'a rien à montrer : message rouge puis arrêt
    # du script (st.stop) pour ne pas exécuter le code qui suit et planterait.
    if dataset is None:
        st.error("Le fichier Excel n'existe pas encore. Exécutez notebooks/04_excel_data_analysis.ipynb.")
        st.stop()

    # Chiffres clés
    # st.columns(5) découpe la largeur en 5 colonnes côte à côte.
    col1, col2, col3, col4, col5 = st.columns(5)
    # f"{nombre:,}" ajoute un séparateur de milliers : 7000 -> "7,000".
    col1.metric("Total reviews", f"{len(dataset):,}")
    # (dataset['label'] == 1) donne une colonne de True/False ;
    # .sum() compte les True (True vaut 1, False vaut 0).
    col2.metric("Positive", f"{(dataset['label'] == 1).sum():,}")
    col3.metric("Negative", f"{(dataset['label'] == 0).sum():,}")
    # Même astuce pour compter les avis d'entraînement et de test.
    col4.metric("Train", f"{(dataset['split'] == 'train').sum():,}")
    col5.metric("Test", f"{(dataset['split'] == 'test').sum():,}")

    # Ligne vide : petit espace visuel
    st.write("")
    # Deux colonnes : graphique à gauche, tableau à droite
    left, right = st.columns(2)
    # "with left:" = tout ce qui est indenté dessous s'affiche dans la colonne de gauche
    with left:
        st.subheader("Sentiment distribution")
        # pd.crosstab compte les avis pour chaque couple (split, sentiment) :
        # un petit tableau 2 x 2 (train/test en lignes, NEGATIVE/POSITIVE en colonnes).
        distribution = pd.crosstab(dataset["split"], dataset["sentiment"])
        # Diagramme en barres : rouge pour NEGATIVE, bleu pour POSITIVE
        # (les colonnes sont dans l'ordre alphabétique). stack=False = barres côte à côte.
        st.bar_chart(distribution, color=["#C8414B", "#2E6FBF"], stack=False)
    with right:
        st.subheader("Linguistic statistics (mean per review)")
        # Les colonnes numériques calculées par spaCy dans le notebook 04
        columns = ["char_count", "token_count", "sentence_count", "noun_count",
                   "verb_count", "adjective_count", "adverb_count"]
        # groupby("sentiment") : on sépare les avis positifs et négatifs,
        # .mean() : moyenne de chaque colonne, .round(1) : 1 chiffre après la virgule,
        # .T : on "tourne" le tableau (les mesures en lignes) pour qu'il soit plus lisible.
        st.dataframe(dataset.groupby("sentiment")[columns].mean().round(1).T, width="stretch")

    # Graphiques déjà enregistrés en PNG par les notebooks (on ne les recalcule pas ici)
    st.subheader("Exploratory charts (training data)")
    c1, c2 = st.columns(2)
    with c1:
        show_image(FIGURES_DIR / "mean_features_by_sentiment.png")
    with c2:
        show_image(FIGURES_DIR / "token_count_boxplot.png")


# =============================================================
# PAGE 2 : SENTIMENT ANALYZER
# =============================================================
# L'utilisateur écrit un avis, un vrai modèle entraîné le classe.
elif page == "🔮 Sentiment Analyzer":
    page_header("Sentiment Analyzer", "Write an English movie review and let a trained model classify it.")

    # On cherche les modèles réellement présents sur le disque
    available = trained_models()
    # Liste vide = aucun modèle entraîné : on prévient et on s'arrête
    # (pas de fausse prédiction).
    if not available:
        st.error("Aucun modèle entraîné n'est disponible. Exécutez notebooks/05_sentiment_classification.ipynb.")
        st.stop()

    # Le sélecteur ne propose que les modèles réellement entraînés
    # format_func change seulement le texte AFFICHÉ : l'utilisateur voit
    # "spaCy Lemmatization", mais model_name reçoit la clé "spacy_lemma".
    # EXPERIMENTS[name] est un couple (nom lisible, colonne Excel) : [0] = nom lisible.
    model_name = st.selectbox("Model", available, format_func=lambda name: EXPERIMENTS[name][0])
    # Grande zone de texte ; "placeholder" est un exemple grisé qui disparaît quand on tape.
    text = st.text_area("Your review (English)", height=160,
                        placeholder="The story was predictable, but the acting was brilliant...")

    # st.button renvoie True uniquement lors de l'exécution qui suit le clic.
    # Le reste du temps il vaut False : le résultat ne s'affiche donc qu'après un clic.
    if st.button("Analyze sentiment", type="primary"):
        # .strip() enlève les espaces au début et à la fin :
        # un texte fait seulement d'espaces est considéré comme vide.
        if text.strip() == "":
            st.warning("Écrivez d'abord un commentaire.")
            st.stop()

        # st.spinner affiche une petite roue qui tourne pendant le calcul
        with st.spinner("Analyse en cours (le premier chargement de spaCy prend quelques secondes)..."):
            # Import ici (et pas en haut du fichier) : spaCy n'est chargé que si on en a besoin
            from src.model_training import predict_review
            # predict_review recharge le modèle choisi (vectorizer + Naive Bayes),
            # prépare le texte EXACTEMENT comme à l'entraînement, puis prédit.
            # Il renvoie 3 valeurs : le label (0 ou 1), P(NEGATIVE), P(POSITIVE).
            label, proba_neg, proba_pos = predict_review(text, model_name)   # vraie prédiction du modèle
            # On récupère spaCy (en cache) ; "_" = on ignore NLTK, inutile ici.
            spacy_tools, _ = load_nlp_tools()
            # Analyse linguistique de l'avis (tokens, phrases, POS, entités...) :
            # analysis est un dictionnaire.
            analysis = spacy_tools.analyze_review(text)

        st.markdown("#### Result")
        # sentiment_badge renvoie du HTML (un <span> coloré) :
        # unsafe_allow_html=True est nécessaire pour que Streamlit l'interprète
        # au lieu de l'afficher comme du texte brut.
        st.markdown(sentiment_badge(label), unsafe_allow_html=True)
        st.caption(f"Model used: {EXPERIMENTS[model_name][0]} (CountVectorizer + MultinomialNB)")

        # Les deux probabilités côte à côte ; ":.1%" = format pourcentage
        # avec 1 décimale (0.873 -> "87.3%").
        col1, col2 = st.columns(2)
        col1.metric("P(POSITIVE)", f"{proba_pos:.1%}")
        col2.metric("P(NEGATIVE)", f"{proba_neg:.1%}")
        # Barre de progression remplie selon P(POSITIVE) (valeur entre 0 et 1)
        st.progress(proba_pos, text="Probability of POSITIVE")
        # Avertissement honnête : les probabilités de Naive Bayes sont souvent
        # exagérées, il ne faut pas les lire comme une certitude.
        st.caption("Naive Bayes donne souvent des probabilités extrêmes (proches de 0 % ou 100 %) : "
                   "il additionne les indices de chaque mot comme s'ils étaient indépendants. "
                   "Lisez-les comme un score, pas comme une certitude.")

        st.markdown("#### Linguistic information (spaCy)")
        col1, col2, col3, col4 = st.columns(4)
        # "Words" = découpage naïf sur les espaces ; "Tokens" = découpage spaCy
        # (la ponctuation et "n't" comptent comme des tokens séparés) :
        # comparer les deux montre l'intérêt d'un vrai tokenizer.
        col1.metric("Words", len(text.split()))
        col2.metric("Tokens", analysis["token_count"])
        col3.metric("Sentences", analysis["sentence_count"])
        col4.metric("Entities", len(analysis["entities"]))

        # analysis["pos_tags"] est une liste de couples (mot, catégorie).
        # On garde seulement les mots étiquetés ADJ (adjectifs) : ce sont
        # souvent eux qui portent l'opinion ("brilliant", "boring"...).
        adjectives = [word for word, pos in analysis["pos_tags"] if pos == "ADJ"]
        # ", ".join(...) colle les mots avec une virgule ; "—" si la liste est vide.
        st.write("**Adjectives:**", ", ".join(adjectives) if adjectives else "—")
        # Chaque entité est un couple (texte, type), affiché "Tom Hanks (PERSON)".
        # Si la chaîne obtenue est vide, "or" la remplace par "—".
        st.write("**Entities:**", ", ".join(f"{t} ({l})" for t, l in analysis["entities"]) or "—")
        # Zone repliable : on peut relire l'avis analysé en cliquant dessus.
        with st.expander("Analyzed review"):
            st.write(text)


# =============================================================
# PAGE 3 : NLP EXPLORER
# =============================================================
# Page "loupe" : on regarde un avis mot par mot, vu par spaCy et par NLTK.
elif page == "🔍 NLP Explorer":
    page_header("NLP Explorer", "Inspect how spaCy and NLTK see a review.")

    # Les deux boîtes à outils, chargées une seule fois grâce au cache
    spacy_tools, nltk_tools = load_nlp_tools()

    # Choix de l'avis : un avis du dataset ou un texte personnel
    # horizontal=True : les deux boutons ronds sont sur la même ligne.
    source = st.radio("Review source", ["From the dataset", "My own text"], horizontal=True)
    # On ne peut piocher dans le dataset que s'il existe (Excel créé).
    if source == "From the dataset" and dataset is not None:
        # Liste déroulante de tous les identifiants d'avis (ex : train_pos_00001)
        review_id = st.selectbox("review_id", dataset["review_id"])
        # On retrouve la ligne qui a cet identifiant et on prend son texte :
        # .loc[condition, "review_text"] filtre les lignes et garde une colonne,
        # .iloc[0] prend la première (et unique) valeur trouvée.
        text = dataset.loc[dataset["review_id"] == review_id, "review_text"].iloc[0]
    else:
        # Sinon : zone de texte libre, pré-remplie avec un exemple qui contient
        # une négation ("didn't") et des entités (Tom Hanks, New York).
        text = st.text_area("Review", "I didn't like the plot, but Tom Hanks was great in New York.")

    # Si la zone de texte est vide, il n'y a rien à analyser : on le dit et on
    # s'arrête là (sinon l'onglet displaCy planterait, faute de phrase à dessiner).
    if text.strip() == "":
        st.info("Écrivez un avis dans la zone de texte pour lancer l'analyse.")
        st.stop()

    # On réaffiche le texte original en lecture seule (disabled=True = non modifiable).
    st.text_area("Original text", text, height=120, disabled=True)

    # Analyse spaCy de l'avis
    # clean_text remplace les balises "<br />" par des espaces dans une COPIE :
    # le texte original n'est jamais modifié.
    # nlp(...) renvoie un objet "doc" : la suite des tokens avec toutes leurs infos.
    doc = spacy_tools.nlp(spacy_tools.clean_text(text))
    # Même texte nettoyé, mais découpé cette fois par NLTK, pour comparer.
    nltk_tokens = nltk_tools.nltk.word_tokenize(spacy_tools.clean_text(text))

    # 6 onglets ; tabs est une liste, tabs[0] = le premier onglet, etc.
    tabs = st.tabs(["Tokens & POS", "Lemmas & Stems", "Stopwords", "Entities", "Sentences", "displaCy"])

    # --- Onglet 1 : chaque token avec sa catégorie grammaticale ---
    with tabs[0]:
        # On construit une liste de dictionnaires : un dictionnaire = une ligne du tableau.
        rows = []
        for token in doc:
            # pos_ = catégorie simple (NOUN, VERB, ADJ...) ;
            # tag_ = étiquette détaillée (NN, VBD, JJ...) ;
            # is_alpha = que des lettres ? ; is_punct = ponctuation ?
            rows.append({"token": token.text, "pos_": token.pos_, "tag_": token.tag_,
                         "is_alpha": token.is_alpha, "is_punct": token.is_punct})
        # Liste de dictionnaires -> DataFrame -> tableau affiché
        st.dataframe(pd.DataFrame(rows), width="stretch", height=400)

    # --- Onglet 2 : lemme spaCy contre racine NLTK, mot par mot ---
    with tabs[1]:
        rows = []
        for token in doc:
            # On ne garde que les vrais mots (pas la ponctuation ni les nombres)
            if token.is_alpha:
                # Lemme = forme du dictionnaire ("movies" -> "movie") ;
                # Stem  = on coupe la fin du mot ("movies" -> "movi").
                rows.append({"token": token.text, "spaCy lemma": token.lemma_,
                             "NLTK stem": nltk_tools.stemmer.stem(token.text)})
        st.dataframe(pd.DataFrame(rows), width="stretch", height=400)

    # --- Onglet 3 : mots outils (stopwords) ---
    with tabs[2]:
        # Les stopwords sont les petits mots très fréquents ("the", "is", "and"...)
        stopwords = [token.text for token in doc if token.is_stop]
        # remove_stopwords enlève stopwords et ponctuation MAIS garde les
        # négations : sans "not", "not good" deviendrait "good" et le sens s'inverserait !
        filtered = spacy_tools.remove_stopwords(doc)
        st.write(f"**spaCy stopwords found ({len(stopwords)}):**", ", ".join(stopwords))
        st.write("**Text after filtering (negations kept):**", " ".join(filtered))

    # --- Onglet 4 : entités nommées (personnes, lieux, dates...) ---
    with tabs[3]:
        # doc.ents = liste des entités trouvées par spaCy
        if len(doc.ents) == 0:
            st.info("No named entity detected in this review.")
        else:
            rows = []
            for ent in doc.ents:
                # label_ = type d'entité (PERSON, GPE pour un lieu, DATE...) ;
                # start_char / end_char = position de l'entité dans le texte.
                rows.append({"text": ent.text, "label": ent.label_,
                             "start_char": ent.start_char, "end_char": ent.end_char})
            st.dataframe(pd.DataFrame(rows), width="stretch")

    # --- Onglet 5 : découpage en phrases ---
    with tabs[4]:
        # enumerate(..., start=1) numérote les phrases à partir de 1 (et pas 0)
        for number, sentence in enumerate(doc.sents, start=1):
            st.write(f"**{number}.** {sentence.text}")
        # Comparaison avec NLTK : nombre de phrases et de tokens trouvés par NLTK.
        # Les deux bibliothèques ne découpent pas toujours de la même façon.
        st.caption(f"NLTK sent_tokenize finds {len(nltk_tools.nltk.sent_tokenize(spacy_tools.clean_text(text)))} sentence(s); "
                   f"NLTK word_tokenize finds {len(nltk_tokens)} tokens.")

    # --- Onglet 6 : visualisations displaCy (outil de dessin de spaCy) ---
    with tabs[5]:
        # Import local : displacy n'est utile que dans cet onglet
        from spacy import displacy
        st.markdown("**Named entities**")
        # displacy.render(..., jupyter=False) renvoie du HTML (le texte avec les
        # entités surlignées) ; st.html l'affiche tel quel dans la page.
        st.html(displacy.render(doc, style="ent", jupyter=False))
        st.markdown("**Dependency parse (first sentence)**")
        # On ne dessine que la 1re phrase : l'arbre d'un avis entier serait
        # beaucoup trop large. .as_doc() en fait un petit doc indépendant.
        first_sentence = list(doc.sents)[0].as_doc()
        # style="dep" = arbre des dépendances (qui dépend de qui dans la phrase),
        # renvoyé sous forme d'image SVG ; "distance" = espace entre les mots.
        svg = displacy.render(first_sentence, style="dep", jupyter=False, options={"distance": 100})
        # On place le SVG dans un cadre blanc qui défile horizontalement (overflow-x:auto)
        # pour que l'arbre reste lisible même en thème sombre.
        st.html(f'<div style="overflow-x:auto;background:white;border-radius:8px">{svg}</div>')


# =============================================================
# PAGE 4 : MODEL PERFORMANCE
# =============================================================
# Comparaison des 4 modèles : même données, mêmes métriques, seul le
# prétraitement du texte change.
elif page == "🏆 Model Performance":
    page_header("Model Performance", "Four preprocessing strategies, same train/test data, same metrics.")

    # Le fichier CSV des résultats est créé par le notebook 05
    csv_path = METRICS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        st.error("Aucun résultat disponible. Exécutez notebooks/05_sentiment_classification.ipynb.")
        st.stop()

    # Une ligne par modèle : nom, taille du vocabulaire, accuracy, precision, recall, f1
    results = pd.read_csv(csv_path)
    # On trie du meilleur F1 au moins bon, puis on prend la 1re ligne = le meilleur modèle
    best = results.sort_values("f1", ascending=False).iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Best model (F1)", best["preprocessing_strategy"])
    # ":.4f" = 4 chiffres après la virgule
    col2.metric("Best F1-score", f"{best['f1']:.4f}")
    # Écart entre le meilleur et le moins bon F1 : montre que les modèles sont proches
    col3.metric("F1 spread between models", f"{results['f1'].max() - results['f1'].min():.4f}")
    st.caption("Les écarts entre modèles sont petits : ils ne prouvent pas qu'une méthode est meilleure en général.")

    st.subheader("Comparison table")
    # On n'affiche que les colonnes utiles ; hide_index=True cache les numéros de ligne
    st.dataframe(results[["preprocessing_strategy", "vocabulary_size", "accuracy", "precision", "recall", "f1"]],
                 width="stretch", hide_index=True)

    st.subheader("Metrics by model")
    # set_index : le nom du modèle devient l'étiquette de chaque ligne
    chart_data = results.set_index("preprocessing_strategy")[["accuracy", "precision", "recall", "f1"]]
    # .T inverse lignes et colonnes : les métriques sur l'axe horizontal,
    # une couleur par modèle (4 couleurs pour 4 modèles).
    st.bar_chart(chart_data.T, stack=False, color=["#2E6FBF", "#E69F00", "#009E73", "#8C5BB5"])

    st.subheader("Confusion matrices")
    # metrics.json contient, pour chaque modèle, sa matrice de confusion.
    # json.loads transforme le texte JSON en dictionnaire Python.
    metrics_path = METRICS_DIR / "metrics.json"
    # Comme pour le CSV : si le fichier manque, message clair au lieu d'un plantage.
    if not metrics_path.exists():
        st.warning("Matrices indisponibles : metrics.json manque. Exécutez le notebook 05.")
        st.stop()
    metrics = json.loads(metrics_path.read_text())
    # 4 colonnes : une par modèle
    columns = st.columns(4)
    # zip associe chaque colonne à une expérience :
    # (colonne 1, "original"), (colonne 2, "spacy_lemma"), ...
    # (display_name, _) déballe le couple (nom lisible, colonne Excel) ; "_" = ignoré.
    for column, (model_name, (display_name, _)) in zip(columns, EXPERIMENTS.items()):
        # Si un modèle n'a pas encore de résultats, on l'indique dans sa colonne.
        if model_name not in metrics:
            column.markdown(f"**{display_name}**")
            column.caption("Pas encore de résultats pour ce modèle.")
            continue
        # Matrice 2 x 2 : [[vrais NEG, faux POS], [faux NEG, vrais POS]]
        matrix = metrics[model_name]["confusion_matrix"]
        # On lui donne des noms de lignes / colonnes lisibles
        table = pd.DataFrame(matrix, index=["True NEG", "True POS"], columns=["Pred NEG", "Pred POS"])
        column.markdown(f"**{display_name}**")
        column.dataframe(table, width="stretch")


# =============================================================
# PAGE 5 : DATASET EXPLORER
# =============================================================
# Parcourir le fichier Excel comme un tableur, avec des filtres.
elif page == "🗂️ Dataset Explorer":
    page_header("Dataset Explorer", "Browse the 7,000 processed reviews of imdb_nlp_analysis.xlsx.")

    # Pas d'Excel = rien à explorer
    if dataset is None:
        st.error("Le fichier Excel n'existe pas encore. Exécutez notebooks/04_excel_data_analysis.ipynb.")
        st.stop()

    # Filtres
    # st.multiselect = liste où l'on peut cocher plusieurs choix ;
    # "default" = ce qui est coché au départ (tout).
    col1, col2 = st.columns(2)
    chosen_sentiments = col1.multiselect("Sentiment", ["POSITIVE", "NEGATIVE"], default=["POSITIVE", "NEGATIVE"])
    chosen_splits = col2.multiselect("Split", ["train", "test"], default=["train", "test"])
    # .isin(liste) = True si la valeur fait partie des choix cochés ;
    # "&" = les DEUX conditions doivent être vraies (sentiment ET split).
    filtered = dataset[dataset["sentiment"].isin(chosen_sentiments) & dataset["split"].isin(chosen_splits)]
    # Nombre d'avis restants après filtrage
    st.write(f"**{len(filtered):,} reviews**")

    # Colonnes à afficher
    # Par défaut on montre une sélection lisible ; l'utilisateur peut en ajouter
    # d'autres parmi toutes les colonnes de l'Excel.
    default_columns = ["review_id", "split", "sentiment", "token_count", "sentence_count",
                       "adjective_count", "entity_labels", "review_text"]
    shown_columns = st.multiselect("Columns", list(dataset.columns), default=default_columns)
    st.dataframe(filtered[shown_columns], width="stretch", height=420, hide_index=True)

    # Caractéristiques linguistiques
    st.subheader("Linguistic features")
    # L'utilisateur choisit UNE mesure à étudier
    feature = st.selectbox("Feature", ["token_count", "sentence_count", "noun_count", "verb_count",
                                       "adjective_count", "adverb_count", "char_count"])
    # .describe() donne d'un coup : nombre, moyenne, écart-type, min, quartiles, max,
    # séparément pour les avis POSITIVE et NEGATIVE (grâce à groupby).
    st.dataframe(filtered.groupby("sentiment")[feature].describe().round(1), width="stretch")

    # Téléchargement du fichier Excel
    # read_bytes() lit le fichier brut (octets) ; "mime" indique au navigateur
    # qu'il s'agit d'un fichier Excel (.xlsx). On télécharge le fichier complet,
    # pas seulement les lignes filtrées.
    st.download_button("⬇️ Download imdb_nlp_analysis.xlsx", data=EXCEL_PATH.read_bytes(),
                       file_name="imdb_nlp_analysis.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
