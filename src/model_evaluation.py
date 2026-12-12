# =============================================================
# model_evaluation.py : mesurer la qualité d'un modèle (Q23-Q27)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Une fois un modèle entraîné, il faut savoir s'il est bon. Pour cela,
# on lui fait prédire les 2 000 avis de TEST (qu'il n'a jamais vus),
# puis on compare ses réponses aux vraies réponses. Ce fichier calcule
# les scores de cette comparaison.
#
# À QUELLE PARTIE DU TP IL SERT
# -----------------------------
# - Partie E (classification, Q22 à Q27) : calcul de accuracy, précision,
#   rappel, F1 et matrice de confusion pour chacun des 4 modèles, puis
#   affichage d'extraits d'avis (bien ou mal classés) pour l'analyse d'erreurs.
#
# QUI L'UTILISE ?
# ---------------
# - le notebook 05_sentiment_classification ;
# - les tests tests/test_models.py.
#
# LES 4 RÉSULTATS POSSIBLES D'UNE PRÉDICTION
# ------------------------------------------
# On regarde la classe POSITIVE (label 1) comme "la classe qu'on cherche".
# - Vrai positif (VP)  : avis positif, prédit positif.   (bonne réponse)
# - Vrai négatif (VN)  : avis négatif, prédit négatif.   (bonne réponse)
# - Faux positif (FP)  : avis négatif, prédit positif.   (erreur)
# - Faux négatif (FN)  : avis positif, prédit négatif.   (erreur)
# Toutes les métriques ci-dessous sont calculées à partir de ces 4 nombres.
# =============================================================
# On importe directement les fonctions de calcul de scikit-learn :
# inutile de réécrire les formules à la main.
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

# clean_text : le même nettoyage des balises <br /> que dans tout le projet.
from src.preprocessing import clean_text


def evaluate(true_labels, predicted_labels):
    """Calcule les 4 métriques + la matrice de confusion.

    precision / recall / f1 sont calculés pour la classe POSITIVE (label 1).

    Ce qu'elle reçoit :
        true_labels      : les vraies réponses (0 ou 1) des avis de test ;
        predicted_labels : les réponses du modèle, dans le même ordre.

    Ce qu'elle renvoie :
        Un dictionnaire :
        - "accuracy"         : part de bonnes réponses (entre 0 et 1) ;
        - "precision"        : fiabilité des "POSITIVE" annoncés ;
        - "recall"           : part des vrais positifs retrouvés ;
        - "f1"               : compromis entre précision et rappel ;
        - "confusion_matrix" : tableau 2x2 [[VN, FP], [FN, VP]].

    Petit exemple :
        evaluate([1, 1, 0, 0], [1, 0, 0, 0])
        -> accuracy = 0.75 (3 bonnes réponses sur 4)
           precision = 1.0  (le seul "positif" annoncé était juste)
           recall = 0.5     (un seul des 2 vrais positifs a été trouvé)
           f1 ≈ 0.667
           confusion_matrix = [[2, 0], [1, 1]]
    """
    return {
        # ACCURACY (exactitude) = bonnes réponses / total = (VP + VN) / total.
        # Simple et parlante ici, car nos classes sont équilibrées
        # (1 000 positifs et 1 000 négatifs dans le test).
        "accuracy": accuracy_score(true_labels, predicted_labels),
        # PRÉCISION = VP / (VP + FP).
        # Question : "quand le modèle dit POSITIVE, a-t-il raison ?"
        # Analogie : un détecteur de fumée précis ne sonne pas pour rien.
        "precision": precision_score(true_labels, predicted_labels),
        # RAPPEL (recall) = VP / (VP + FN).
        # Question : "parmi tous les vrais avis positifs, combien a-t-il trouvés ?"
        # Analogie : un détecteur de fumée avec un bon rappel ne rate aucun feu.
        "recall": recall_score(true_labels, predicted_labels),
        # F1 = 2 x (précision x rappel) / (précision + rappel).
        # C'est une moyenne (dite "harmonique") des deux : elle n'est élevée
        # que si précision ET rappel sont élevés tous les deux.
        "f1": f1_score(true_labels, predicted_labels),
        # MATRICE DE CONFUSION : le détail des 4 cas, ligne = vraie classe,
        # colonne = classe prédite.
        # .tolist() transforme le tableau numpy en simple liste Python
        # (plus facile à afficher et à enregistrer en JSON).
        # [[vrais négatifs, faux positifs], [faux négatifs, vrais positifs]]
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels).tolist(),
    }


def short_excerpt(text, max_chars=300):
    """Renvoie le début d'un avis, sans les balises <br />.

    Pourquoi ?
        Certains avis font plusieurs milliers de caractères. Pour l'analyse
        d'erreurs (Partie E), on veut juste en afficher le début, lisible.

    Ce qu'elle reçoit :
        text      : l'avis complet ;
        max_chars : nombre maximum de caractères gardés (300 par défaut).

    Ce qu'elle renvoie :
        Le texte entier s'il est court, sinon ses max_chars premiers
        caractères suivis de "...".

    Petit exemple :
        short_excerpt("Great film.<br /><br />Loved it.", max_chars=10)
        -> "Great film..."
    """
    # 1. On réutilise clean_text (src/preprocessing.py) : elle remplace TOUTES
    #    les formes de balise (<br />, <br/>, <br>) par un espace et retire les
    #    espaces en trop. Ainsi le nettoyage est le même partout dans le projet.
    text = clean_text(text)
    # 2. Si le texte est déjà assez court, on le renvoie en entier.
    if len(text) <= max_chars:
        return text
    # 3. Sinon on le coupe (text[:max_chars] = les max_chars premiers
    #    caractères) et on ajoute "..." pour montrer qu'il continue.
    return text[:max_chars] + "..."
