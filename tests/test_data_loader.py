# Tests du chargement des données (Partie A)
# Lancer : python -m pytest tests -v
# =============================================================
#
# QU'EST-CE QUE PYTEST ?
# ----------------------
# pytest est un outil qui lance automatiquement des "tests" : de petites
# fonctions qui vérifient que notre code fait bien ce qu'on attend.
# Règles simples :
#   - pytest cherche les fichiers dont le nom commence par "test_" ;
#   - dans ces fichiers, il exécute chaque fonction qui commence par "test_" ;
#   - dans un test, on écrit "assert condition" : si la condition est
#     fausse, le test ÉCHOUE (affiché en rouge, FAILED) ; si tous les
#     assert passent, le test RÉUSSIT (vert, PASSED).
# Analogie : c'est un contrôle technique automatique. On peut modifier le
# code en toute confiance : si on casse quelque chose, un test le signale.
#
# COMMENT LANCER LES TESTS ?
# --------------------------
# Depuis le dossier du projet (celui qui contient "src" et "tests") :
#     python -m pytest tests -v                       (tous les tests)
#     python -m pytest tests/test_data_loader.py -v   (seulement ce fichier)
# L'option -v ("verbose") affiche le nom et le résultat de chaque test.
#
# ATTENTION : ces tests lisent les VRAIS fichiers IMDb. Le dataset doit
# avoir été téléchargé et extrait dans data/raw/aclImdb (voir README),
# sinon load_reviews lève une erreur FileNotFoundError et les tests échouent.
#
# CE QUE GARANTIT CHAQUE TEST DE CE FICHIER
# -----------------------------------------
# 1. test_load_reviews_has_expected_columns :
#    le tableau d'avis a exactement les 6 colonnes prévues, dans le bon
#    ordre, et un dossier "pos" donne bien label = 1 / "POSITIVE".
#    -> Important : toute la suite (Excel, modèles) se base sur ces colonnes.
# 2. test_sampling_is_reproducible :
#    avec la même graine (RANDOM_SEED = 42), on tire toujours les MÊMES avis.
#    -> Important : un autre étudiant ou le professeur obtient exactement
#       les mêmes données et donc les mêmes résultats (reproductibilité).
# 3. test_full_sample_sizes_and_separation :
#    on a bien 5 000 avis train (2 500 + 2 500) et 2 000 avis test
#    (1 000 + 1 000), les classes sont équilibrées, et train / test ne sont
#    jamais mélangés.
#    -> Important : si des avis de test se glissaient dans le train
#       ("fuite de données"), le modèle serait évalué sur des avis déjà vus
#       et ses scores seraient trop optimistes (comme réviser avec le
#       corrigé de l'examen).
# 4. test_quality_report_counts :
#    le contrôle qualité ne trouve ni avis vide ni label manquant.
#    -> Important : un avis vide ou sans label fausserait l'entraînement.
# =============================================================
import sys
from pathlib import Path

# On ajoute la racine du projet (le dossier au-dessus de "tests") à la liste
# des dossiers où Python cherche les modules. Sans cette ligne,
# "from src..." échouerait selon l'endroit d'où pytest est lancé.
# __file__ = ce fichier ; .parent = tests/ ; .parent.parent = racine du projet.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

# Les fonctions du projet que l'on veut tester
from src.config import IMDB_DIR
from src.data_loader import load_data, load_reviews
from src.data_validation import check_quality

# Ces tests lisent les vrais avis IMDb. Si le dataset n'est pas encore
# téléchargé (data/raw/aclImdb absent), on les SAUTE avec un message clair
# au lieu de les faire échouer : pytestmark s'applique à tous les tests du fichier.
pytestmark = pytest.mark.skipif(
    not (IMDB_DIR / "train" / "pos").exists(),
    reason="Dataset IMDb absent : lancez run_project.ps1 pour le télécharger.",
)


def test_load_reviews_has_expected_columns():
    """Vérifie la forme du tableau renvoyé par load_reviews.

    On lit 10 avis positifs du train et on contrôle : les noms et l'ordre
    des colonnes, le nombre de lignes, et que le label vient bien du nom
    du dossier ("pos" -> 1 -> "POSITIVE").
    """
    # On lit seulement 10 avis : suffisant pour vérifier et beaucoup plus rapide
    df = load_reviews("train", "pos", 10)
    # list(df.columns) donne les noms de colonnes dans l'ordre :
    # on exige exactement ces 6 colonnes, dans cet ordre précis.
    assert list(df.columns) == ["review_id", "split", "file_name", "review_text", "label", "sentiment"]
    # On a bien demandé 10 avis : on doit en recevoir 10, ni plus ni moins
    assert len(df) == 10
    # .all() = True seulement si TOUTES les lignes vérifient la condition.
    # Un dossier "pos" ne doit contenir que des avis positifs (label 1).
    assert (df["label"] == 1).all()
    # La colonne lisible doit être cohérente avec le label
    assert (df["sentiment"] == "POSITIVE").all()


def test_sampling_is_reproducible():
    """Vérifie que le tirage aléatoire donne toujours les mêmes avis.

    load_reviews utilise une graine fixe (RANDOM_SEED = 42) : deux appels
    identiques doivent choisir exactement les mêmes fichiers.
    Sans cela, chaque exécution donnerait des résultats différents et
    personne ne pourrait reproduire nos chiffres.
    """
    # Même graine -> mêmes fichiers
    # On fait deux fois exactement le même tirage...
    first = load_reviews("test", "neg", 20)
    second = load_reviews("test", "neg", 20)
    # ...et on compare la liste des noms de fichiers choisis : elle doit être identique.
    assert list(first["file_name"]) == list(second["file_name"])


def test_full_sample_sizes_and_separation():
    """Vérifie les tailles de l'échantillon complet et la séparation train / test.

    - 5 000 avis train et 2 000 avis test ;
    - autant de positifs que de négatifs dans chaque partie (classes équilibrées) ;
    - aucun avis de test dans le train et inversement (pas de fuite de données) ;
    - des identifiants uniques (chaque avis est reconnaissable sans ambiguïté).
    """
    # load_data renvoie DEUX tableaux séparés : train et test
    train_df, test_df = load_data()
    # Tailles demandées par l'énoncé
    assert len(train_df) == 5000 and len(test_df) == 2000
    # value_counts() compte combien de fois chaque label apparaît ;
    # .to_dict() transforme ce comptage en dictionnaire {label: nombre}.
    # Équilibre parfait : 2 500 négatifs (0) et 2 500 positifs (1) dans le train.
    assert train_df["label"].value_counts().to_dict() == {0: 2500, 1: 2500}
    # Même chose pour le test : 1 000 de chaque
    assert test_df["label"].value_counts().to_dict() == {0: 1000, 1: 1000}
    # set(...) garde les valeurs distinctes : le tableau train ne doit contenir
    # QUE des lignes "train", et le tableau test QUE des lignes "test".
    # Chaque tableau ne vient donc que de son propre dossier (train/ ou test/),
    # et les deux dossiers IMDb ne contiennent pas les mêmes avis.
    assert set(train_df["split"]) == {"train"}
    assert set(test_df["split"]) == {"test"}
    # On compare aussi les TEXTES : combien d'avis du test ont un texte identique
    # à un avis du train ? Le dataset officiel contient quelques doublons
    # (5 dans notre échantillon, voir Partie A). On accepte ce petit nombre
    # connu, mais une vraie fuite (des centaines d'avis) ferait échouer le test.
    train_texts = set(train_df["review_text"])
    shared = 0
    for text in test_df["review_text"]:
        if text in train_texts:
            shared += 1
    assert shared <= 5
    # is_unique = True si aucune valeur n'apparaît deux fois :
    # chaque review_id désigne un seul avis.
    assert train_df["review_id"].is_unique and test_df["review_id"].is_unique


def test_quality_report_counts():
    """Vérifie le rapport de qualité (Q3) sur les avis d'entraînement.

    check_quality compte (sans rien supprimer) les avis vides et les
    labels manquants : on s'attend à zéro pour les deux.
    """
    # "_" = on ignore le tableau de test, inutile pour ce test
    train_df, _ = load_data()
    # report est un dictionnaire de compteurs (nombre d'avis, avis vides, ...)
    report = check_quality(train_df)
    # Aucun avis ne doit être vide (ou fait uniquement d'espaces)
    assert report["avis_vides"] == 0
    # Chaque avis doit avoir un label (0 ou 1)
    assert report["labels_manquants"] == 0
