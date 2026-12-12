# =============================================================
# config.py : tous les réglages du projet au même endroit
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# C'est le « tableau de bord » du projet. On y range tous les réglages
# (chemins des dossiers, graine aléatoire, tailles d'échantillon,
# réglages du modèle...). Il ne calcule rien : il ne fait que définir
# des constantes (des valeurs qui ne changent pas pendant le programme).
#
# POURQUOI UN FICHIER À PART ?
# Si un réglage était écrit à 10 endroits différents, il faudrait le
# modifier 10 fois (et on en oublierait un). Ici, on le change UNE fois
# et tout le projet suit. Analogie : le thermostat d'une maison, un seul
# bouton règle la température de toutes les pièces.
#
# CONVENTION : les noms écrits EN_MAJUSCULES sont des constantes.
# Python ne l'interdit pas, mais c'est une promesse entre développeurs :
# « on ne modifie pas cette valeur ailleurs dans le code ».
#
# PARTIES DU TP CONCERNÉES
#   A (Q1-Q3)   : IMDB_DIR, RANDOM_SEED, N_TRAIN_PER_CLASS, N_TEST_PER_CLASS
#   B / C       : NEGATIONS (négations gardées par spaCy et NLTK)
#   D (Q18-Q21) : EXCEL_PATH (où écrire le fichier Excel)
#   E (Q22-Q27) : VECTORIZER_SETTINGS, EXPERIMENTS, MODELS_DIR, METRICS_DIR...
#
# QUI L'UTILISE ?
#   src/data_loader.py, src/preprocessing.py, src/model_training.py,
#   src/visualization.py, l'application app/streamlit_app.py,
#   les notebooks 01, 02, 04, 05 et le test tests/test_models.py.
# =============================================================
from pathlib import Path   # Path : manipuler des chemins de fichiers proprement (Windows ou Linux)

# Dossier racine du projet (le dossier qui contient "src")
# __file__ = chemin de CE fichier (.../Sentiment-Analysis-NLP/src/config.py).
# .resolve() le transforme en chemin complet (absolu).
# .parent remonte d'un dossier -> .../src
# .parent encore une fois      -> .../Sentiment-Analysis-NLP  (la racine)
# Pourquoi ne pas écrire le chemin "C:\Users\..." en dur ? Parce que le
# projet doit marcher sur n'importe quel ordinateur, quel que soit
# l'endroit où on l'a copié.
ROOT = Path(__file__).resolve().parent.parent

# Dossiers des données
# L'opérateur "/" entre des Path colle les morceaux du chemin :
# ROOT / "data" / "raw"  ->  .../Sentiment-Analysis-NLP/data/raw
# (Python met tout seul le bon séparateur, "\" sous Windows, "/" ailleurs.)
IMDB_DIR = ROOT / "data" / "raw" / "aclImdb"          # dataset IMDb extrait
EXCEL_PATH = ROOT / "data" / "processed" / "imdb_nlp_analysis.xlsx"   # résultat de la Partie D

# Dossiers des résultats
MODELS_DIR = ROOT / "models"                          # modèles entraînés (Partie E)
FIGURES_DIR = ROOT / "reports" / "figures"            # graphiques (PNG)
SCREENSHOTS_DIR = ROOT / "reports" / "screenshots"    # captures displaCy (Partie B)
METRICS_DIR = ROOT / "outputs" / "metrics"            # scores des modèles (accuracy, F1...)
PREDICTIONS_DIR = ROOT / "outputs" / "predictions"    # prédictions sur le test

# Graine aléatoire fixe : on obtient toujours le même échantillon
# Un ordinateur ne tire pas vraiment au hasard : il suit une recette de
# calcul qui part d'un nombre de départ, la « graine ».
# Même graine = même suite de tirages = même échantillon à chaque exécution.
# C'est ce qu'on appelle la REPRODUCTIBILITÉ : le professeur (ou vous dans
# un mois) obtient exactement les mêmes avis et les mêmes résultats.
# Pourquoi 42 ? Aucune raison mathématique : c'est une valeur classique
# (clin d'œil au livre « Le Guide du voyageur galactique »). 7 ou 123
# marcheraient aussi ; l'important est de ne JAMAIS la changer en cours de route.
RANDOM_SEED = 42

# Taille de l'échantillon demandé par le professeur
# On prend autant d'avis positifs que négatifs : le jeu est ÉQUILIBRÉ.
# Pourquoi c'est important ? Si on avait 90 % d'avis positifs, un modèle
# « paresseux » qui répond toujours POSITIVE aurait déjà 90 % de bonnes
# réponses sans rien comprendre. Avec 50/50, il doit vraiment apprendre.
N_TRAIN_PER_CLASS = 2500   # 2500 positifs + 2500 négatifs = 5000
N_TEST_PER_CLASS = 1000    # 1000 positifs + 1000 négatifs = 2000

# Mots de négation à ne JAMAIS supprimer (important pour le sentiment)
# Pourquoi ? Comparez « this movie is good » et « this movie is NOT good ».
# Un seul petit mot inverse tout le sens de l'avis. Or beaucoup de listes
# de « mots vides » (stopwords) contiennent justement "not", "no", "never"...
# Si on les supprimait, les deux phrases deviendraient « movie good » :
# le modèle ne verrait plus la différence.
# "n't" est la forme découpée de "don't", "isn't", "wasn't"... : spaCy et
# NLTK coupent "isn't" en deux morceaux, "is" + "n't".
# C'est un ensemble (set, entre accolades) : vérifier « ce mot est-il
# dedans ? » est très rapide, et il n'y a pas de doublons.
NEGATIONS = {"not", "no", "never", "n't", "nor", "none", "nothing", "nobody", "cannot"}

# Réglages du CountVectorizer (identiques pour les 4 expériences)
# Le CountVectorizer transforme un texte en nombres : pour chaque mot du
# vocabulaire, il compte combien de fois il apparaît dans l'avis.
# Exemple : "good good bad" -> {good: 2, bad: 1}.
# Les réglages sont IDENTIQUES pour les 4 expériences : c'est une
# comparaison équitable. Seul le prétraitement du texte change ; si les
# scores diffèrent, on sait que c'est grâce (ou à cause) du prétraitement.
# Ce dictionnaire est « déballé » plus tard avec CountVectorizer(**VECTORIZER_SETTINGS).
VECTORIZER_SETTINGS = {
    "lowercase": True,       # "Great" et "great" = même mot
    # min_df = nombre minimum de documents (avis) où le mot doit apparaître.
    # Un mot vu dans un seul avis est souvent une faute de frappe ou un nom
    # très rare : il n'aide pas à généraliser et alourdit le vocabulaire.
    "min_df": 2,             # ignorer les mots vus dans 1 seul avis
    # max_df = proportion maximum. Un mot présent presque partout ("the",
    # "movie") ne permet pas de distinguer un avis positif d'un négatif.
    "max_df": 0.95,          # ignorer les mots présents dans plus de 95 % des avis
    # (1, 2) = on garde les mots seuls (unigrammes) ET les paires de mots
    # voisins (bigrammes). Le bigramme "not good" est un indice négatif très
    # fort, alors que "not" et "good" séparés sont ambigus.
    "ngram_range": (1, 2),   # mots seuls + paires de mots ("not good")
}

# Les 4 expériences : nom du modèle -> (nom lisible, colonne Excel utilisée)
# Chaque ligne = un modèle Naive Bayes entraîné sur un texte préparé
# différemment (Partie E) :
#   - la clé ("original"...) est le nom court utilisé dans le code et
#     comme nom de dossier dans models/ ;
#   - le 1er élément du tuple est le nom affiché (graphiques, application) ;
#   - le 2e élément est la colonne du tableau Excel qui contient le texte.
# Exemple : EXPERIMENTS["spacy_lemma"][1] vaut "spacy_lemmas".
EXPERIMENTS = {
    "original": ("Original Text", "review_text"),                       # texte brut, sans rien toucher (référence)
    "spacy_lemma": ("spaCy Lemmatization", "spacy_lemmas"),             # "movies" -> "movie", "was" -> "be"
    "nltk_stemming": ("NLTK Stemming", "nltk_stems"),                   # "boring" -> "bore" (racine coupée)
    "stopword_filtered": ("Stopword Filtering", "stopword_filtered_text"),  # mots vides retirés, négations gardées
}
