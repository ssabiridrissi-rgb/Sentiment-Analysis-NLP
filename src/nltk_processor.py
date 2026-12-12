# =============================================================
# nltk_processor.py : analyse des avis avec NLTK (Partie C)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Ce fichier regroupe tout ce qui utilise la bibliothèque NLTK
# (Natural Language ToolKit). NLTK est plus ancienne que spaCy et
# fonctionne "en pièces détachées" : un outil pour découper, un outil
# pour étiqueter, un outil pour raciniser... C'est à nous de les
# assembler, alors que spaCy fait tout d'un coup avec nlp(texte).
#
# À QUELLE PARTIE DU TP IL SERT
# -----------------------------
# - Partie C (NLTK, Q12 à Q17) : stopwords, stemming (racines Porter),
#   lemmatisation WordNet, et comparaison avec spaCy.
# - Partie D (Excel, Q18 à Q21) : nltk_columns() calcule les colonnes
#   "nltk_stems" et "nltk_lemmas" du fichier Excel.
# - Partie E (classification, Q22 à Q27) : stem_text() fabrique le texte
#   du modèle "NLTK Stemming" (un des 4 modèles).
#
# QUI L'UTILISE ?
# ---------------
# - src/feature_engineering.py (Excel + préparation avant prédiction) ;
# - le notebook 03_nltk_pipeline ;
# - l'application app/streamlit_app.py ;
# - les tests tests/test_preprocessing.py.
#
# PETIT LEXIQUE
# -------------
# - Stem (racine) : on COUPE la fin du mot avec des règles fixes, sans
#   dictionnaire. Rapide, mais le résultat n'est pas toujours un vrai mot.
#   "movies" -> "movi", "loving" -> "love", "happily" -> "happili".
# - Lemme : on cherche la VRAIE forme de dictionnaire du mot.
#   "movies" -> "movie", "was" -> "be". Plus lent mais plus propre.
#   Analogie : le stemmer est un coiffeur qui coupe toujours à la même
#   longueur ; le lemmatiseur regarde chaque tête avant de couper.
# - POS tag : catégorie grammaticale. NLTK utilise les tags "Penn Treebank"
#   (NN = nom, NNS = nom pluriel, VBD = verbe au passé, JJ = adjectif...),
#   plus détaillés que ceux de spaCy (NOUN, VERB, ADJ...).
# =============================================================
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Petites fonctions partagées avec spaCy (voir src/preprocessing.py) :
# clean_text enlève les <br />, fix_negation change "n't" en "not",
# is_negation reconnaît les mots de négation.
from src.preprocessing import clean_text, fix_negation, is_negation

# Ressources NLTK nécessaires : on télécharge seulement celles qui manquent
# Contrairement à spaCy, NLTK ne contient pas ses données à l'installation.
# Il faut télécharger à part : le découpeur de phrases/mots (punkt),
# l'étiqueteur grammatical (averaged_perceptron_tagger), la liste de
# stopwords, et le dictionnaire WordNet (pour les lemmes).
# Dictionnaire : nom de la ressource -> chemin où NLTK la range sur le disque.
# (Les versions récentes de NLTK utilisent les noms en "_tab" / "_eng",
# les anciennes les noms courts : on demande les deux pour être tranquille.)
NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}
# Pour chaque ressource, on regarde si elle est déjà sur le disque.
for name, path in NLTK_RESOURCES.items():
    try:
        # nltk.data.find lève une erreur LookupError si la ressource manque.
        nltk.data.find(path)
    except LookupError:
        # Elle manque : on la télécharge (quiet=True = sans affichage).
        # Ainsi, le téléchargement n'a lieu qu'à la toute première exécution.
        nltk.download(name, quiet=True)

# On crée les outils une seule fois ici, puis on les réutilise partout.
stemmer = PorterStemmer()            # coupe la fin des mots : "movies" -> "movi"
lemmatizer = WordNetLemmatizer()     # forme du dictionnaire : "movies" -> "movie"
# On range les stopwords dans un "set" (ensemble) plutôt qu'une liste :
# vérifier "mot in ensemble" est quasi instantané, même avec beaucoup de mots.
NLTK_STOPWORDS = set(stopwords.words("english"))   # 198 mots outils anglais


def to_wordnet_pos(penn_tag):
    """Convertit un tag Penn Treebank (JJ, VBD, NNS...) en catégorie WordNet.

    Pourquoi cette fonction ?
        Le lemmatiseur WordNet a besoin de savoir si le mot est un nom,
        un verbe, un adjectif ou un adverbe. Sans cette info, il suppose
        que tout est un nom, et "was" resterait "was" au lieu de "be".
        Or nltk.pos_tag donne des tags Penn Treebank (VBD, NNS...), que
        WordNet ne comprend pas. Cette fonction fait la traduction.

    Ce qu'elle reçoit :
        penn_tag (str) : un tag Penn Treebank, ex. "VBD", "JJ", "NNS".

    Ce qu'elle renvoie :
        Une catégorie WordNet : wordnet.ADJ, wordnet.VERB, wordnet.ADV
        ou wordnet.NOUN (par défaut).

    Petit exemple :
        to_wordnet_pos("VBD") -> wordnet.VERB   (VBD = verbe au passé)
        to_wordnet_pos("JJ")  -> wordnet.ADJ
        to_wordnet_pos("DT")  -> wordnet.NOUN   (cas par défaut)
    """
    # On regarde seulement la PREMIÈRE lettre du tag : tous les adjectifs
    # commencent par J (JJ, JJR, JJS), tous les verbes par V (VB, VBD, VBG...),
    # tous les adverbes par R (RB, RBR, RBS).
    if penn_tag.startswith("J"):
        return wordnet.ADJ     # adjectif
    if penn_tag.startswith("V"):
        return wordnet.VERB    # verbe
    if penn_tag.startswith("R"):
        return wordnet.ADV     # adverbe
    # Tout le reste (noms, déterminants, pronoms...) : on dit "nom".
    return wordnet.NOUN        # nom (valeur par défaut)


def get_stems(tokens):
    """Racines Porter des mots alphabétiques, négations gardées.

    Ce que fait la fonction :
        Elle coupe la fin de chaque mot avec l'algorithme de Porter
        (règles fixes : enlever "-ing", "-ed", "-s", "-ly"...).

    Ce qu'elle reçoit :
        tokens (list[str]) : une liste de tokens, par exemple le résultat
        de nltk.word_tokenize(texte).

    Ce qu'elle renvoie :
        Une liste de racines en minuscules. La ponctuation et les nombres
        sont retirés, les négations sont gardées (et "n't" devient "not").

    Petit exemple :
        get_stems(["I", "did", "n't", "love", "these", "movies", "!"])
        -> ["i", "did", "not", "love", "these", "movi"]
    """
    stems = []
    for word in tokens:
        # Cas 1 : une négation. On la garde telle quelle (ne pas la
        # raciniser), car elle inverse le sens de la phrase.
        if is_negation(word):
            stems.append(fix_negation(word))
        # Cas 2 : un vrai mot (lettres uniquement) -> on calcule sa racine.
        # On le met d'abord en minuscules pour que "Movie" et "movie"
        # donnent la même racine.
        elif word.isalpha():
            stems.append(stemmer.stem(word.lower()))
        # Cas 3 (implicite) : ponctuation, nombres... -> on ne garde rien.
    return stems


def get_lemmas(tokens):
    """Lemmes WordNet en utilisant le POS donné par nltk.pos_tag.

    Ce que fait la fonction :
        Elle donne la forme de dictionnaire de chaque mot. Pour bien le
        faire, elle demande d'abord la catégorie grammaticale de chaque
        mot (pos_tag), puis la traduit pour WordNet (to_wordnet_pos).

    Ce qu'elle reçoit :
        tokens (list[str]) : une liste de tokens (résultat de word_tokenize).
        L'ordre des mots compte : pos_tag regarde les voisins pour deviner
        la catégorie (ex. "watch" nom ou verbe ?).

    Ce qu'elle renvoie :
        Une liste de lemmes en minuscules, négations gardées.

    Petit exemple :
        get_lemmas(["The", "movies", "were", "n't", "good"])
        -> ["the", "movie", "be", "not", "good"]
    """
    lemmas = []
    # nltk.pos_tag renvoie une liste de paires (mot, tag Penn Treebank).
    for word, tag in nltk.pos_tag(tokens):       # ex : ("movies", "NNS")
        # Les négations sont gardées sans les modifier (sauf "n't" -> "not").
        if is_negation(word):
            lemmas.append(fix_negation(word))
        # Pour un vrai mot : on donne au lemmatiseur le mot en minuscules
        # ET sa catégorie traduite, pour qu'il trouve le bon lemme.
        elif word.isalpha():
            lemmas.append(lemmatizer.lemmatize(word.lower(), to_wordnet_pos(tag)))
        # Ponctuation et nombres : ignorés.
    return lemmas


def stem_text(text):
    """Avis brut -> texte de racines (utilisé pour l'expérience NLTK Stemming).

    Ce que fait la fonction :
        Elle enchaîne les 3 étapes : nettoyer, découper en tokens,
        raciniser. Puis elle recolle les racines en un seul texte,
        séparées par des espaces, car le CountVectorizer attend du texte.

    Ce qu'elle reçoit :
        text (str) : un avis brut.

    Ce qu'elle renvoie :
        Une chaîne de caractères, ex. "the movi wa not good".

    Petit exemple :
        stem_text("The movies weren't good.") -> "the movi were not good"
    """
    # 1. clean_text enlève les <br /> ; 2. word_tokenize découpe en tokens
    #    ("weren't" devient "were" + "n't").
    tokens = nltk.word_tokenize(clean_text(text))
    # 3. On racinise puis on recolle avec des espaces.
    return " ".join(get_stems(tokens))


def nltk_columns(text):
    """Colonnes Excel calculées par NLTK pour un avis (Partie D).

    Ce qu'elle reçoit :
        text (str) : un avis brut.

    Ce qu'elle renvoie :
        Un dictionnaire avec 2 colonnes :
        - "nltk_stems"  : les racines Porter, séparées par des espaces ;
        - "nltk_lemmas" : les lemmes WordNet, séparés par des espaces.

    Petit exemple :
        nltk_columns("The movies weren't good.")
        -> {"nltk_stems": "the movi were not good",
            "nltk_lemmas": "the movie be not good"}
    """
    # On nettoie et on découpe une seule fois, puis on réutilise les tokens
    # pour les deux colonnes (pas besoin de refaire le travail deux fois).
    tokens = nltk.word_tokenize(clean_text(text))
    return {
        "nltk_stems": " ".join(get_stems(tokens)),
        "nltk_lemmas": " ".join(get_lemmas(tokens)),
    }
