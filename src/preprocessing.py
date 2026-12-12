# =============================================================
# preprocessing.py : petites fonctions de nettoyage du texte
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Ce fichier contient 3 petits outils de nettoyage partagés par spaCy
# et par NLTK :
#   - clean_text   : enlever les balises <br /> et les espaces en trop ;
#   - is_negation  : dire si un mot est une négation ("not", "never"...) ;
#   - fix_negation : réécrire "n't" en "not" (et mettre en minuscules).
#
# POURQUOI UN FICHIER COMMUN ?
# spaCy (Partie B) et NLTK (Partie C) doivent nettoyer le texte de la
# MÊME façon. Sinon, quand on compare les deux bibliothèques, on ne
# saurait pas si une différence vient de la bibliothèque ou du nettoyage.
# Analogie : pour comparer deux cuisiniers, on leur donne les mêmes légumes
# déjà lavés.
#
# PARTIES DU TP
#   B (Q4-Q11)  : utilisé par src/spacy_processor.py
#   C (Q12-Q17) : utilisé par src/nltk_processor.py
#   D et E      : indirectement, via les colonnes Excel et prepare_text()
#
# QUI L'UTILISE ?
#   src/spacy_processor.py, src/nltk_processor.py, src/feature_engineering.py,
#   les notebooks 02 et 03, et le test tests/test_preprocessing.py.
# =============================================================
import re   # re = « regular expressions » (expressions régulières) : chercher/remplacer des motifs dans du texte

# La liste officielle des négations est définie une seule fois dans config.py.
from src.config import NEGATIONS


def clean_text(text):
    """Remplace les balises HTML <br /> par un espace.

    Le texte original reste intact dans review_text : on crée une copie
    propre uniquement pour spaCy et NLTK.

    text : un avis brut (chaîne de caractères)

    Renvoie : le texte nettoyé (nouvelle chaîne), sans <br />, sans
    espaces en double, sans espaces au début ni à la fin.

    Exemple :
        >>> clean_text("Great film.<br /><br />I loved it.  ")
        'Great film. I loved it.'

    Pourquoi ? Les avis IMDb ont été copiés depuis une page web : les
    retours à la ligne y sont écrits "<br />". Ce n'est pas du langage
    humain. Sans nettoyage, spaCy ou NLTK pourraient en faire des tokens
    bizarres ("<", "br", "/>") et fausser les comptages.
    Pourquoi remplacer par un ESPACE et pas par rien ? Pour ne pas coller
    deux mots : "end.<br />The" doit donner "end. The", pas "end.The".
    """
    # Motif r"<br\s*/?>" : "<br", puis 0 ou plusieurs espaces (\s*),
    # puis un "/" facultatif (/?), puis ">".
    # Il attrape donc les variantes "<br />", "<br/>" et "<br>".
    # (Le r devant la chaîne = « raw string » : les \ sont pris tels quels.)
    text = re.sub(r"<br\s*/?>", " ", text)   # <br /> -> espace
    # \s+ = « un ou plusieurs blancs » (espace, tabulation, retour à la ligne).
    # Le remplacement précédent a pu créer des espaces doubles ("film.  I") :
    # on les ramène à un seul espace.
    text = re.sub(r"\s+", " ", text)         # plusieurs espaces -> un seul
    # .strip() enlève les espaces restants au tout début et à la toute fin.
    return text.strip()


def is_negation(word):
    """True si le mot est une négation (not, no, never, n't...).

    word : un mot (ou token), par exemple "Never"

    Renvoie : True ou False.

    Exemples :
        >>> is_negation("Never")
        True
        >>> is_negation("n't")
        True
        >>> is_negation("good")
        False

    Pourquoi cette fonction ? Pour protéger les négations quand on retire
    les mots vides (stopwords) ou la ponctuation : "not good" et "good"
    ont des sens opposés, il ne faut surtout pas perdre le "not".
    """
    # .lower() met le mot en minuscules avant de comparer : ainsi "Not",
    # "NOT" et "not" sont tous reconnus (la liste NEGATIONS est en minuscules).
    return word.lower() in NEGATIONS


def fix_negation(word):
    """Transforme "n't" en "not".

    Pourquoi ? CountVectorizer ignore les mots de moins de 2 lettres,
    donc "n't" disparaîtrait. "not" est conservé.

    word : un mot (ou token)

    Renvoie : le mot en minuscules, avec "n't" remplacé par "not".
    Attention : TOUS les mots ressortent en minuscules, pas seulement "n't".

    Exemples :
        >>> fix_negation("n't")
        'not'
        >>> fix_negation("N'T")
        'not'
        >>> fix_negation("Good")
        'good'

    Explication détaillée : par défaut, CountVectorizer ne garde que les
    « mots » formés d'au moins 2 lettres ou chiffres collés. Dans "n't",
    l'apostrophe coupe le morceau en "n" et "t", deux bouts d'une seule
    lettre : les deux sont jetés. Résultat, la négation de "isn't good"
    serait perdue et le modèle ne verrait que "good" ! En écrivant "not",
    le mot survit, et le bigramme "not good" peut être appris.
    """
    # Minuscules d'abord : "N'T" et "n't" sont traités pareil.
    word = word.lower()
    # Seul "n't" est réécrit ; tous les autres mots repartent tels quels
    # (en minuscules).
    if word == "n't":
        return "not"
    return word
