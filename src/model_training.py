# =============================================================
# model_training.py : entraîner, sauvegarder et recharger un modèle
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# C'est le "cerveau" de la classification. Ici on :
#   1. transforme des textes en nombres (CountVectorizer) ;
#   2. entraîne un classifieur Multinomial Naive Bayes ;
#   3. sauvegarde le tout sur le disque (models/<nom>/model.joblib) ;
#   4. le recharge plus tard pour prédire le sentiment d'un NOUVEL avis.
#
# À QUELLE PARTIE DU TP IL SERT
# -----------------------------
# - Partie E (classification, Q22 à Q27) : on entraîne 4 modèles, un par
#   prétraitement (texte original, lemmes spaCy, racines NLTK, texte sans
#   stopwords). Le code est le même pour les 4 : seul le texte d'entrée change.
#
# QUI L'UTILISE ?
# ---------------
# - le notebook 05_sentiment_classification (entraînement + sauvegarde) ;
# - l'application app/streamlit_app.py (predict_review pour un avis tapé
#   par l'utilisateur) ;
# - les tests tests/test_models.py.
#
# L'IDÉE GÉNÉRALE EN UNE IMAGE
# ----------------------------
#   avis (texte) --CountVectorizer--> compteurs de mots --Naive Bayes--> 0 ou 1
#                                                                 (NEGATIVE / POSITIVE)
# Un modèle de machine learning ne sait pas lire : il ne comprend que des
# nombres. Le CountVectorizer sert de "traducteur" texte -> nombres.
# =============================================================
# joblib : sert à enregistrer des objets Python dans un fichier, puis à
# les recharger plus tard exactement comme ils étaient.
import joblib
# CountVectorizer : transforme chaque texte en tableau de compteurs de mots.
from sklearn.feature_extraction.text import CountVectorizer
# MultinomialNB : le classifieur Naive Bayes adapté aux compteurs de mots.
from sklearn.naive_bayes import MultinomialNB

# Réglages communs, définis une seule fois dans src/config.py :
# - EXPERIMENTS         : les 4 expériences (nom -> nom lisible, colonne Excel) ;
# - MODELS_DIR          : le dossier "models/" où on range les fichiers ;
# - VECTORIZER_SETTINGS : les réglages du CountVectorizer (identiques pour les 4).
from src.config import EXPERIMENTS, MODELS_DIR, VECTORIZER_SETTINGS
# prepare_text applique à un nouvel avis le même prétraitement qu'à l'entraînement.
from src.feature_engineering import prepare_text


def train_model(train_texts, train_labels):
    """Entraîne un CountVectorizer + un MultinomialNB.

    IMPORTANT : fit_transform uniquement sur les textes d'entraînement.
    Les textes de test passeront seulement par transform() (pas de fuite de données).

    Ce qu'elle reçoit :
        train_texts  : liste (ou colonne pandas) des textes d'entraînement,
                       déjà prétraités selon l'expérience choisie ;
        train_labels : les bonnes réponses, 0 (NEGATIVE) ou 1 (POSITIVE),
                       dans le même ordre que les textes.

    Ce qu'elle renvoie :
        Un couple (vectorizer, model) : le traducteur texte -> nombres
        déjà réglé, et le classifieur déjà entraîné. Les deux vont ensemble.

    Petit exemple :
        vectorizer, model = train_model(["great movie", "bad movie"], [1, 0])

    Pourquoi "fit" seulement sur le train (la fuite de données) ?
        "fit" veut dire "apprendre". Ici, le vectorizer apprend la liste
        des mots connus (le vocabulaire). Si on l'ajustait aussi sur les
        avis de test, le modèle aurait "jeté un œil" aux questions de
        l'examen avant l'examen : ses notes seraient trop belles et ne
        refléteraient pas sa vraie performance sur des avis jamais vus.
        Donc : fit sur le train, puis seulement transform sur le test.
    """
    # 1. On crée le traducteur texte -> nombres avec les réglages de config.py.
    #    Les "**" déroulent le dictionnaire comme des paramètres nommés.
    #    C'est comme écrire :
    #    CountVectorizer(lowercase=True, min_df=2, max_df=0.95, ngram_range=(1, 2))
    #    - lowercase=True   : "Great" et "great" comptent comme le même mot ;
    #    - min_df=2         : on ignore un mot vu dans un seul avis (souvent une
    #                         faute de frappe ou un nom rare : il n'aide pas) ;
    #    - max_df=0.95      : on ignore un mot présent dans plus de 95 % des avis
    #                         (il est partout, donc il ne distingue rien) ;
    #    - ngram_range=(1,2): on compte les mots seuls ("good") ET les paires de
    #                         mots qui se suivent ("not good"). Les paires
    #                         permettent de capter les négations.
    vectorizer = CountVectorizer(**VECTORIZER_SETTINGS)
    # 2. fit_transform fait deux choses d'un coup :
    #    - fit       : apprend le vocabulaire à partir des textes d'entraînement ;
    #    - transform : transforme chaque texte en ligne de compteurs.
    #    X_train est une grande matrice : une ligne par avis, une colonne par
    #    mot du vocabulaire, et dans chaque case "combien de fois ce mot
    #    apparaît dans cet avis". La plupart des cases valent 0, donc
    #    scikit-learn la stocke de façon compacte (matrice "creuse").
    X_train = vectorizer.fit_transform(train_texts)   # apprend le vocabulaire
    # 3. On crée le classifieur Naive Bayes (réglages par défaut).
    #    Comment il décide ? Pendant l'entraînement, il compte à quelle
    #    fréquence chaque mot apparaît dans les avis positifs et dans les
    #    avis négatifs. Pour un nouvel avis, il multiplie les "indices" de
    #    chaque mot : "excellent" pousse vers POSITIVE, "boring" vers
    #    NEGATIVE. La classe qui obtient le score le plus élevé gagne.
    #    "Naive" (naïf) : il suppose que les mots sont indépendants les uns
    #    des autres. C'est faux en réalité, mais ça marche très bien pour le texte.
    #    Par défaut, alpha=1.0 (lissage de Laplace) : on ajoute 1 à chaque
    #    compteur pour qu'un mot jamais vu dans une classe n'annule pas tout
    #    le calcul (une probabilité de 0 rendrait le produit égal à 0).
    model = MultinomialNB()
    # 4. Entraînement : le modèle apprend le lien entre compteurs de mots
    #    et bonnes réponses (0 ou 1).
    model.fit(X_train, train_labels)
    # 5. On renvoie les deux objets : le vectorizer sera indispensable plus
    #    tard pour transformer les nouveaux avis de la même façon.
    return vectorizer, model


def save_model(model_name, vectorizer, model, metrics):
    """Sauvegarde le vectorizer ET le modèle ensemble dans un seul fichier.

    Pourquoi les deux ensemble ?
        Le modèle a appris que "la colonne 1532 = le mot 'excellent'".
        Cette correspondance mot <-> colonne est connue UNIQUEMENT du
        vectorizer qui a servi à l'entraînement. Avec un autre vectorizer,
        les colonnes ne voudraient plus rien dire. C'est comme une serrure
        et sa clé : on les range dans la même boîte pour ne jamais les séparer.

    Ce qu'elle reçoit :
        model_name : le nom court de l'expérience, ex. "spacy_lemma"
                     (une des clés de EXPERIMENTS dans config.py) ;
        vectorizer : le CountVectorizer entraîné ;
        model      : le MultinomialNB entraîné ;
        metrics    : le dictionnaire de scores (voir model_evaluation.evaluate).

    Ce qu'elle renvoie :
        Le chemin du fichier créé, ex. models/spacy_lemma/model.joblib.
    """
    # 1. On range tout dans un seul dictionnaire (le "paquet", bundle en anglais).
    bundle = {
        "name": model_name,
        # Nom lisible pour l'affichage, ex. "spaCy Lemmatization".
        # EXPERIMENTS[model_name] est un couple (nom lisible, colonne) : [0] = nom lisible.
        "display_name": EXPERIMENTS[model_name][0],
        "vectorizer": vectorizer,
        "model": model,
        # On garde aussi les scores, pour pouvoir les afficher dans l'appli
        # sans avoir à réévaluer le modèle.
        "metrics": metrics,
    }
    # 2. On construit le chemin : models/<nom du modèle>/model.joblib
    #    (avec pathlib, l'opérateur "/" assemble les morceaux de chemin).
    path = MODELS_DIR / model_name / "model.joblib"
    # 3. On crée le dossier s'il n'existe pas encore.
    #    parents=True : crée aussi les dossiers parents si besoin ;
    #    exist_ok=True : pas d'erreur si le dossier existe déjà.
    path.parent.mkdir(parents=True, exist_ok=True)
    # 4. On écrit le paquet sur le disque.
    joblib.dump(bundle, path)
    return path


def load_model(model_name):
    """Recharge un modèle sauvegardé (erreur claire s'il n'existe pas).

    Ce qu'elle reçoit :
        model_name : le nom court de l'expérience, ex. "original".

    Ce qu'elle renvoie :
        Le dictionnaire sauvegardé par save_model, avec les clés
        "name", "display_name", "vectorizer", "model" et "metrics".

    Erreur possible :
        FileNotFoundError si le modèle n'a pas encore été entraîné
        (il faut d'abord exécuter le notebook 05).
    """
    # Même chemin que dans save_model.
    path = MODELS_DIR / model_name / "model.joblib"
    # Si le fichier n'existe pas, on arrête avec un message compréhensible
    # (plutôt qu'une erreur obscure venant de joblib).
    if not path.exists():
        raise FileNotFoundError(f"Modèle non entraîné : {path}")
    # On relit le fichier : on récupère le dictionnaire tel qu'il a été sauvegardé.
    return joblib.load(path)


# Mémoire des modèles déjà chargés : nom du modèle -> (date du fichier, paquet).
# Relire un fichier .joblib de plusieurs Mo prend du temps : dans l'application,
# on le ferait à chaque clic. On le garde donc en mémoire après la 1re lecture.
_loaded_models = {}


def get_cached_model(model_name):
    """Comme load_model, mais garde le modèle en mémoire après la 1re lecture.

    Si le fichier du modèle a changé depuis (modèle ré-entraîné), on le relit :
    on compare pour cela la date de dernière modification du fichier.
    """
    path = MODELS_DIR / model_name / "model.joblib"
    if not path.exists():
        # load_model affichera le message d'erreur clair habituel.
        return load_model(model_name)
    # st_mtime = date de dernière modification du fichier (en secondes).
    file_date = path.stat().st_mtime
    if model_name in _loaded_models:
        saved_date, bundle = _loaded_models[model_name]
        if saved_date == file_date:
            return bundle            # déjà en mémoire et toujours à jour
    # Pas encore en mémoire (ou fichier modifié) : on le lit et on le garde.
    bundle = load_model(model_name)
    _loaded_models[model_name] = (file_date, bundle)
    return bundle


def count_known_words(text, model_name):
    """Compte combien de mots (ou paires de mots) de l'avis le modèle connaît.

    Si la réponse est 0 (avis en espagnol, emojis seulement...), le vectorizer
    ne produit que des zéros : Naive Bayes répond alors 50 / 50, ce qui n'a
    aucun sens. L'application s'en sert pour prévenir l'utilisateur.

    Exemple : count_known_words("😀😀😀", "original") -> 0
    """
    bundle = get_cached_model(model_name)
    # Même préparation qu'à l'entraînement, puis traduction en compteurs.
    prepared = prepare_text(text, model_name)
    X = bundle["vectorizer"].transform([prepared])
    # X.nnz = nombre de cases non nulles = nombre de termes reconnus.
    return int(X.nnz)


def predict_review(text, model_name):
    """Prédit le sentiment d'un nouvel avis brut.

    Renvoie (label, probabilité NEGATIVE, probabilité POSITIVE).

    Ce qu'elle reçoit :
        text       : un avis brut, écrit par exemple par l'utilisateur
                     dans l'application Streamlit ;
        model_name : quel modèle utiliser ("original", "spacy_lemma",
                     "nltk_stemming" ou "stopword_filtered").

    Ce qu'elle renvoie :
        Un triplet (label, proba_neg, proba_pos) :
        - label     : 0 = NEGATIVE, 1 = POSITIVE ;
        - proba_neg : probabilité que l'avis soit négatif (entre 0 et 1) ;
        - proba_pos : probabilité que l'avis soit positif (entre 0 et 1).
        proba_neg + proba_pos = 1.

    Petit exemple :
        predict_review("A wonderful, moving film.", "original")
        -> (1, 0.03, 0.97)   (valeurs indicatives)
    """
    # 1. On récupère le paquet (vectorizer + modèle), sans relire le disque
    #    à chaque appel (voir get_cached_model juste au-dessus).
    bundle = get_cached_model(model_name)
    # 2. On prépare le texte EXACTEMENT comme les textes d'entraînement de ce
    #    modèle (lemmes, racines, sans stopwords...). Sinon le modèle
    #    verrait des mots sous une forme qu'il n'a jamais apprise.
    prepared = prepare_text(text, model_name)            # même prétraitement qu'à l'entraînement
    # 3. On traduit le texte en compteurs avec le vectorizer SAUVEGARDÉ.
    #    transform (et pas fit) : on garde le vocabulaire appris sur le train.
    #    Un mot nouveau, jamais vu à l'entraînement, est simplement ignoré.
    #    [prepared] : on met le texte dans une liste, car transform attend
    #    une liste de textes (ici une liste d'un seul élément).
    X = bundle["vectorizer"].transform([prepared])        # transform, jamais fit
    # 4. predict renvoie un tableau de prédictions (une par texte) : on prend
    #    la première ([0]) et on la convertit en int Python simple (0 ou 1).
    label = int(bundle["model"].predict(X)[0])
    # 5. predict_proba renvoie, pour chaque texte, [proba classe 0, proba classe 1].
    #    On "déballe" les deux valeurs dans deux variables.
    proba_neg, proba_pos = bundle["model"].predict_proba(X)[0]
    # 6. float(...) convertit les nombres numpy en nombres Python simples
    #    (plus faciles à afficher et à manipuler).
    return label, float(proba_neg), float(proba_pos)


def explain_review(text, model_name):
    """Explique la décision : quel poids le modèle donne à chaque mot de l'avis.

    Ce qu'elle reçoit :
        text       : l'avis brut ;
        model_name : le modèle à utiliser (comme pour predict_review).

    Ce qu'elle renvoie :
        Un couple (prepared, scores) :
        - prepared : le texte tel que le modèle le lit (après prétraitement) ;
        - scores   : un dictionnaire {terme: score} pour chaque terme connu
                     présent dans l'avis (mots seuls et paires de mots).

    Comment lire un score :
        Naive Bayes apprend, pour chaque terme, une probabilité dans les avis
        positifs et une dans les avis négatifs (en logarithme :
        feature_log_prob_). La différence des deux donne le "penchant" du mot :
        - score > 0 : le mot pousse vers POSITIF ("brilliant") ;
        - score < 0 : le mot pousse vers NÉGATIF ("boring") ;
        - score proche de 0 : le mot ne compte presque pas ("movie").

    Petit exemple :
        explain_review("A boring film.", "original")
        -> ("a boring film.", {"boring": -2.1, "film": 0.1, "boring film": -1.4})
           (valeurs indicatives)
    """
    bundle = get_cached_model(model_name)
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    # 1. Même préparation qu'à l'entraînement, puis traduction en compteurs.
    prepared = prepare_text(text, model_name)
    X = vectorizer.transform([prepared])
    # 2. La liste de tous les termes du vocabulaire (même ordre que les colonnes).
    vocabulary = vectorizer.get_feature_names_out()
    # 3. Le penchant de chaque terme : log P(terme | positif) - log P(terme | négatif).
    #    Ligne 1 = classe POSITIVE, ligne 0 = classe NEGATIVE.
    penchants = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    # 4. On ne garde que les termes présents dans cet avis.
    #    X.indices = les numéros des colonnes non nulles (les termes reconnus).
    scores = {}
    for column in X.indices:
        scores[str(vocabulary[column])] = float(penchants[column])
    return prepared, scores
