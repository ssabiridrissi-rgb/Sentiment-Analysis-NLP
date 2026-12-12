# Tests du prétraitement (spaCy, NLTK, négations)
# =============================================================
#
# QU'EST-CE QUE PYTEST ? (rappel)
# -------------------------------
# pytest exécute chaque fonction dont le nom commence par "test_".
# "assert condition" : si la condition est fausse, le test échoue (FAILED).
#
# COMMENT LANCER CES TESTS ?
# --------------------------
# Depuis le dossier du projet :
#     python -m pytest tests/test_preprocessing.py -v
# (le premier lancement est un peu lent : spaCy charge son modèle anglais
#  "en_core_web_sm" et NLTK peut télécharger ses ressources)
#
# CE QUE GARANTIT CHAQUE TEST DE CE FICHIER
# -----------------------------------------
# 1. test_clean_text_removes_html_breaks :
#    les balises "<br />" des avis IMDb sont remplacées par un espace.
#    -> Sinon spaCy / NLTK verraient "br" comme un mot.
# 2. test_negation_helpers :
#    on reconnaît bien les négations ("n't", "Never") et "n't" devient "not".
#    -> CountVectorizer ignore les mots d'un seul caractère alphanumérique :
#       "n't" serait perdu, alors que "not" est conservé.
# 3. test_stopword_filter_keeps_negations :
#    le filtre de stopwords enlève les mots outils ("this", "is") MAIS
#    garde "not" et "never".
#    -> Important : "not good" sans "not" devient "good" : le sens s'inverse !
# 4. test_spacy_lemmas_keep_negation et 5. test_nltk_stems_keep_negation :
#    la lemmatisation spaCy et le stemming NLTK conservent la négation.
# 6. test_analyze_review_returns_all_fields :
#    la fonction d'analyse (Q11) renvoie toutes les informations attendues
#    (tokens, phrases, lemmes, POS, entités, stopwords) avec des valeurs justes.
# 7. test_build_dataset_columns_and_original_text :
#    la construction du tableau Excel ne modifie JAMAIS le texte original.
#    -> Important : on doit toujours pouvoir revenir à l'avis brut.
# 8. test_training_and_inference_preprocessing_are_identical :
#    le texte préparé pour l'entraînement (colonnes Excel) et celui préparé
#    pour une prédiction dans l'application sont strictement identiques.
#    -> Important : si on préparait le texte différemment au moment de
#       prédire, le modèle recevrait des mots qu'il ne connaît pas
#       (comme apprendre une langue et passer l'examen dans une autre).
#
# Remarque : certains résultats attendus (lemmes, entités, nombre de
# phrases) dépendent de la version du modèle spaCy. Avec une autre
# version, quelques tests pourraient changer de résultat.
# =============================================================
import sys
from pathlib import Path

# On ajoute la racine du projet aux dossiers de recherche de Python,
# pour pouvoir importer le dossier "src".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Les fonctions du projet que l'on teste :
# - build_dataset : ajoute toutes les colonnes NLP (celles de l'Excel)
# - prepare_text  : prépare un avis brut pour l'un des 4 modèles
# - stem_text     : avis brut -> texte de racines NLTK
# - clean_text, fix_negation, is_negation : petites fonctions de nettoyage
# - analyze_review, nlp, remove_stopwords : outils spaCy
#   (importer spacy_processor charge le modèle spaCy : c'est lent)
from src.feature_engineering import build_dataset, prepare_text
from src.nltk_processor import stem_text
from src.preprocessing import clean_text, fix_negation, is_negation
from src.spacy_processor import analyze_review, nlp, remove_stopwords

# pandas sert à fabriquer de petits tableaux d'avis pour les tests
import pandas as pd


def test_clean_text_removes_html_breaks():
    """Vérifie que les balises <br /> deviennent un simple espace.

    "<br /><br />" donne d'abord deux espaces, que clean_text réduit à un seul.
    """
    assert clean_text("Good.<br /><br />Bad.") == "Good. Bad."


def test_negation_helpers():
    """Vérifie la détection des négations et la réécriture de "n't" en "not".

    is_negation ne tient pas compte des majuscules ("Never" est reconnu),
    et un mot ordinaire comme "movie" n'est pas une négation.
    """
    # Trois vérifications en une ligne grâce à "and" : toutes doivent être vraies
    assert is_negation("n't") and is_negation("Never") and not is_negation("movie")
    # "n't" serait ignoré par CountVectorizer (trop court) : on le remplace par "not"
    assert fix_negation("n't") == "not"


def test_stopword_filter_keeps_negations():
    """Vérifie que le filtre de stopwords garde les négations.

    "not" et "never" sont des stopwords pour spaCy, mais ils portent le
    sens de la phrase : ils doivent rester. "this" et "is" doivent partir.
    """
    # nlp(...) analyse la phrase ; remove_stopwords renvoie la liste des mots gardés
    words = remove_stopwords(nlp("This movie is not good and I never laughed."))
    # Les négations sont conservées...
    assert "not" in words and "never" in words
    # ...alors que les mots outils sans importance sont supprimés
    assert "this" not in words and "is" not in words


def test_spacy_lemmas_keep_negation():
    """Vérifie la préparation "spaCy Lemmatization" sur une phrase avec négation.

    "didn't" est découpé par spaCy en "did" + "n't" : "did" devient le lemme
    "do", "n't" devient "not", et "movies" devient "movie". Tout est en minuscules.
    """
    text = prepare_text("I didn't like these movies", "spacy_lemma")
    # Résultat exact attendu : la négation "not" est bien présente
    assert text == "i do not like these movie"


def test_nltk_stems_keep_negation():
    """Vérifie le stemming NLTK sur la même phrase.

    Le stemmer de Porter coupe la fin des mots ("movies" -> "movi") sans
    chercher un vrai mot du dictionnaire, contrairement au lemme ;
    "n't" est quand même transformé en "not".
    """
    assert stem_text("I didn't like these movies") == "i did not like these movi"


def test_analyze_review_returns_all_fields():
    """Vérifie le dictionnaire renvoyé par analyze_review (question Q11).

    Toutes les clés doivent être présentes, la phrase d'exemple contient
    2 phrases, et "Tom Hanks" doit être reconnu comme une personne.
    """
    result = analyze_review("Tom Hanks was great. I loved it!")
    # Boucle sur les clés attendues : chacune doit exister dans le dictionnaire
    for key in ["token_count", "sentence_count", "lemmas", "pos_tags", "entities", "stopwords"]:
        assert key in result
    # Deux phrases : "Tom Hanks was great." et "I loved it!"
    assert result["sentence_count"] == 2
    # Les entités sont des couples (texte, type) : on cherche ("Tom Hanks", "PERSON")
    assert ("Tom Hanks", "PERSON") in result["entities"]


def test_build_dataset_columns_and_original_text():
    """Vérifie que build_dataset garde le texte original intact.

    On construit un tableau d'UN seul avis contenant une balise <br />.
    Après traitement : review_text est inchangé (balise comprise),
    char_count compte les caractères du texte original, et entity_texts
    vaut "" (chaîne vide) quand aucune entité n'est trouvée.
    """
    # Un tableau d'une ligne, avec les mêmes colonnes que load_reviews
    df = pd.DataFrame([{"review_id": "train_pos_00001", "split": "train", "file_name": "1_10.txt",
                        "review_text": "Great film!<br />Loved it.", "label": 1, "sentiment": "POSITIVE"}])
    result = build_dataset(df)
    # result.loc[0, "colonne"] = valeur de la ligne 0 dans cette colonne.
    # Le nettoyage des <br /> se fait sur une COPIE : l'original ne bouge pas.
    assert result.loc[0, "review_text"] == "Great film!<br />Loved it."   # texte original intact
    # Le nombre de caractères est calculé sur le texte original (balise comprise)
    assert result.loc[0, "char_count"] == len("Great film!<br />Loved it.")
    # Pas d'entité -> chaîne vide (et pas une valeur manquante) : plus propre dans Excel
    assert result.loc[0, "entity_texts"] == ""                             # vide si aucune entité


def test_training_and_inference_preprocessing_are_identical():
    """Vérifie que l'entraînement et la prédiction préparent le texte pareil.

    Les colonnes Excel (utilisées pour entraîner les modèles) doivent être
    exactement égales au texte que prepare_text fabrique dans l'application
    pour un nouvel avis, pour chacun des 3 prétraitements transformés.
    La phrase choisie contient deux négations ("wasn't", "didn't").
    """
    # La colonne Excel et le texte préparé pour l'application doivent être identiques
    df = pd.DataFrame([{"review_id": "x", "split": "train", "file_name": "x.txt",
                        "review_text": "It wasn't bad, but I didn't love the actors.",
                        "label": 1, "sentiment": "POSITIVE"}])
    # .iloc[0] = première (et unique) ligne du tableau construit
    row = build_dataset(df).iloc[0]
    text = row["review_text"]
    # Côté entraînement (row[...]) == côté application (prepare_text), pour chaque modèle :
    assert row["spacy_lemmas"] == prepare_text(text, "spacy_lemma")
    assert row["nltk_stems"] == prepare_text(text, "nltk_stemming")
    assert row["stopword_filtered_text"] == prepare_text(text, "stopword_filtered")
