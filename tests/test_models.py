# Tests des modèles (entraînement, sauvegarde, rechargement)
# =============================================================
#
# QU'EST-CE QUE PYTEST ? (rappel)
# -------------------------------
# pytest exécute chaque fonction dont le nom commence par "test_".
# Dans un test, "assert condition" vérifie une condition : si elle est
# fausse, le test échoue (FAILED) ; sinon il réussit (PASSED).
# Un test peut aussi être "sauté" (SKIPPED) quand il ne peut pas encore
# s'exécuter, par exemple si un modèle n'a pas encore été entraîné.
#
# COMMENT LANCER CES TESTS ?
# --------------------------
# Depuis le dossier du projet :
#     python -m pytest tests/test_models.py -v
# (ou "python -m pytest tests -v" pour lancer tous les tests du projet)
#
# CE QUE GARANTIT CHAQUE TEST DE CE FICHIER
# -----------------------------------------
# 1. test_train_model_fits_vocabulary_on_train_only :
#    le vocabulaire du CountVectorizer est appris UNIQUEMENT sur les textes
#    d'entraînement (comparé à un vectorizer ajusté sur le train seul), passer
#    des textes de test dans transform() ne le modifie pas, et le modèle
#    prédit correctement un cas évident.
#    -> Important : apprendre le vocabulaire sur le test serait une
#       "fuite de données" (le modèle aurait déjà vu des indices de
#       l'examen) et gonflerait artificiellement les scores.
# 2. test_evaluate_metrics :
#    les métriques (accuracy, précision, rappel, F1, matrice de confusion) sont calculées
#    correctement sur un petit exemple vérifiable à la main.
#    -> Important : de mauvaises métriques = de mauvaises conclusions
#       sur le meilleur modèle.
# 3. test_saved_models_reload_and_predict (lancé 4 fois, une par modèle) :
#    chaque modèle sauvegardé se recharge, contient le vectorizer ET le
#    classifieur, renvoie des probabilités qui font 100 % au total, et
#    classe correctement un avis très positif et un avis très négatif.
#    -> Important : c'est exactement ce que fait l'application Streamlit ;
#       sans le vectorizer, impossible de transformer un nouveau texte.
# 4. test_missing_model_raises_clear_error :
#    demander un modèle qui n'existe pas donne une erreur claire
#    (FileNotFoundError) plutôt qu'un plantage incompréhensible.
# =============================================================
import sys
from pathlib import Path

# pytest fournit pytest.mark.parametrize, pytest.skip et pytest.raises
import pytest

# On ajoute la racine du projet aux dossiers de recherche de Python,
# pour pouvoir écrire "from src..." quel que soit le dossier de lancement.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# EXPERIMENTS : les 4 modèles du projet ; MODELS_DIR : dossier models/
from src.config import EXPERIMENTS, MODELS_DIR, VECTORIZER_SETTINGS
from sklearn.feature_extraction.text import CountVectorizer
from src.model_evaluation import evaluate
from src.model_training import load_model, predict_review, train_model


def test_train_model_fits_vocabulary_on_train_only():
    """Vérifie que le vocabulaire vient seulement des textes d'entraînement.

    On entraîne un mini-modèle sur 4 phrases (2 positives, 2 négatives), puis
    on lui montre des phrases de « test » qui contiennent un mot nouveau
    ("excellent"). Le test vérifie trois choses :
    1. le vocabulaire est EXACTEMENT celui qu'on obtient avec les seuls
       textes d'entraînement ;
    2. passer les textes de test dans transform() ne change pas ce
       vocabulaire (aucun mot du test n'est ajouté) ;
    3. le mot "great" (vu seulement dans des avis positifs) est classé POSITIVE.
    """
    # Mini jeu d'entraînement : très petit pour que le test soit instantané
    # et que l'on puisse prévoir le résultat à la main. Chaque mot apparaît
    # dans au moins 2 phrases, sinon min_df=2 l'écarterait du vocabulaire.
    train_texts = ["great movie great", "great acting movie", "awful movie plot", "awful boring plot boring"]
    test_texts = ["excellent excellent movie", "an excellent great plot"]
    # Labels dans le même ordre que les textes : 1 = positif, 0 = négatif
    vectorizer, model = train_model(train_texts, [1, 1, 0, 0])
    # 1. Vocabulaire de référence : un vectorizer avec les MÊMES réglages,
    #    ajusté sur le train seul. vocabulary_ = dictionnaire {mot: colonne}.
    reference = CountVectorizer(**VECTORIZER_SETTINGS).fit(train_texts)
    assert vectorizer.vocabulary_ == reference.vocabulary_
    # 2. On copie le vocabulaire, on passe les textes de test dans transform
    #    (comme pour les vrais avis de test), puis on compare : rien n'a bougé.
    before = dict(vectorizer.vocabulary_)
    vectorizer.transform(test_texts)
    assert vectorizer.vocabulary_ == before
    # Le mot nouveau du test n'est donc jamais entré dans le vocabulaire.
    assert "excellent" not in vectorizer.vocabulary_
    # 3. transform (et surtout PAS fit_transform) : on réutilise le vocabulaire
    #    appris, exactement comme on le fait pour les avis de test.
    X = vectorizer.transform(["great"])
    # predict renvoie un tableau de prédictions ; [0] = celle de notre unique texte.
    # "great" n'apparaît que dans des avis positifs -> on attend 1 (POSITIVE).
    assert model.predict(X)[0] == 1


def test_evaluate_metrics():
    """Vérifie le calcul des métriques sur un exemple fait à la main.

    Vrais labels  : [0, 0, 1, 1]
    Prédictions   : [0, 1, 1, 1]
    -> 3 bonnes réponses sur 4 : accuracy = 0.75
    -> les 2 vrais positifs sont trouvés : recall = 2 / 2 = 1.0
    -> 3 « positif » annoncés dont 2 justes : precision = 2 / 3
    -> F1 = 2 x (2/3 x 1) / (2/3 + 1) = 0.8
    -> matrice de confusion [[VN, FP], [FN, VP]] = [[1, 1], [0, 2]]
    """
    # 1er argument = vraies réponses, 2e argument = réponses du modèle
    metrics = evaluate([0, 0, 1, 1], [0, 1, 1, 1])
    # Accuracy = proportion de bonnes réponses = 3 / 4
    assert metrics["accuracy"] == 0.75
    # Recall (classe POSITIVE) = positifs trouvés / positifs réels = 2 / 2
    assert metrics["recall"] == 1.0
    # Precision = positifs justes / positifs annoncés = 2 / 3.
    # pytest.approx : comparaison « à un tout petit arrondi près »,
    # car 2/3 = 0.6666... ne s'écrit pas exactement en binaire.
    assert metrics["precision"] == pytest.approx(2 / 3)
    # F1 = moyenne harmonique de la précision (2/3) et du rappel (1) = 0.8
    assert metrics["f1"] == pytest.approx(0.8)
    # Ligne 1 (vrais NEG) : 1 bien classé, 1 classé POS à tort ;
    # ligne 2 (vrais POS) : 0 raté, 2 bien classés.
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]


# @pytest.mark.parametrize lance CE test plusieurs fois, une fois par valeur
# de la liste : ici une fois pour chacun des 4 modèles ("original",
# "spacy_lemma", ...). Chaque valeur est reçue dans le paramètre model_name.
# Cela évite d'écrire 4 tests presque identiques.
@pytest.mark.parametrize("model_name", list(EXPERIMENTS))
def test_saved_models_reload_and_predict(model_name):
    """Vérifie qu'un modèle sauvegardé se recharge et prédit correctement.

    model_name : nom du modèle testé (fourni par parametrize).
    Si le modèle n'a pas encore été entraîné (notebook 05 pas lancé),
    le test est sauté (SKIPPED) au lieu d'échouer.
    """
    # Pas de fichier = pas encore entraîné : on saute proprement ce test
    if not (MODELS_DIR / model_name / "model.joblib").exists():
        pytest.skip("Modèle pas encore entraîné (exécuter le notebook 05)")
    # Le fichier sauvegardé est un dictionnaire ("bundle" = paquet)
    bundle = load_model(model_name)
    # Le paquet doit contenir le vectorizer ET le modèle : sans le vectorizer
    # (et son vocabulaire), on ne pourrait pas transformer un nouvel avis en nombres.
    assert "vectorizer" in bundle and "model" in bundle      # pas seulement le classifieur
    # Avis clairement positif -> on attend label = 1
    label, p_neg, p_pos = predict_review("An excellent, moving film with brilliant acting.", model_name)
    assert label == 1
    # Les deux probabilités doivent faire 1 (100 %).
    # On ne teste pas "== 1" mais "très proche de 1" (écart < 0.000001), car
    # les nombres à virgule ont de minuscules erreurs d'arrondi en informatique.
    assert abs(p_neg + p_pos - 1) < 1e-6
    # Avis clairement négatif -> on attend label = 0 ; les probabilités sont ignorées ("_")
    label, _, _ = predict_review("Terrible, boring and a waste of time. The worst movie ever.", model_name)
    assert label == 0


def test_missing_model_raises_clear_error():
    """Vérifie qu'un modèle inexistant provoque une FileNotFoundError.

    Mieux vaut une erreur claire ("Modèle non entraîné : ...") qu'un
    plantage obscur plus loin dans le code.
    """
    # "with pytest.raises(Erreur):" signifie : le code à l'intérieur DOIT lever
    # cette erreur. S'il ne la lève pas, le test échoue.
    with pytest.raises(FileNotFoundError):
        load_model("does_not_exist")
