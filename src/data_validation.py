# =============================================================
# data_validation.py : vérifier la qualité des données (Q3, Q19)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Ce fichier joue le rôle du « contrôle technique » des données.
# Avant de faire confiance à un tableau, on vérifie qu'il n'a pas de
# défaut : avis vides, doublons, labels manquants, colonnes oubliées...
# Il contient aussi une petite fonction de « dernier nettoyage » juste
# avant l'écriture du fichier Excel.
#
# PARTIES DU TP
#   A (Q3)  : check_quality -> compter les problèmes dans les avis bruts
#   D (Q19) : check_dataset -> vérifier le tableau final avant l'export Excel
#   D (Q18-Q20) : remove_excel_illegal_characters -> rendre l'export possible
#
# QUI L'UTILISE ?
#   notebook 01 (exploration, Q3), notebook 04 (Excel, Q19)
#   et le test tests/test_data_loader.py.
# =============================================================

# Colonnes obligatoires du fichier Excel (tableau de la question Q18)
# C'est la « liste de courses » imposée par le sujet : le tableau final
# DOIT contenir ces 18 colonnes. check_dataset() s'en sert pour vérifier
# qu'on n'en a oublié aucune.
REQUIRED_COLUMNS = [
    # Colonnes de base, créées par data_loader.py (Partie A)
    "review_id", "split", "file_name", "review_text", "label", "sentiment",
    # Comptages : nombre de caractères, puis colonnes calculées par spaCy (Partie B)
    "char_count", "token_count", "sentence_count", "noun_count", "verb_count",
    "adjective_count", "adverb_count", "entity_texts", "entity_labels",
    # Textes transformés : lemmes spaCy, racines et lemmes NLTK (Parties B et C)
    "spacy_lemmas", "nltk_stems", "nltk_lemmas",
]


def check_quality(df):
    """Compte les avis vides, les textes en double et les labels manquants.

    Rien n'est supprimé : on se contente de compter (Q3).

    df : un DataFrame d'avis (au minimum les colonnes review_text et label)

    Renvoie : un dictionnaire avec 4 nombres, par exemple
        {"nombre_avis": 5000, "avis_vides": 0,
         "textes_en_double": 2, "labels_manquants": 0}

    Pourquoi ne rien supprimer ? La question Q3 demande un CONSTAT.
    Décider de supprimer des données est un choix à justifier à part ;
    une fonction de contrôle ne doit pas modifier ce qu'elle contrôle
    (comme un contrôleur technique qui note les défauts sans démonter la voiture).
    """
    return {
        # len(df) = nombre de lignes du tableau = nombre d'avis
        "nombre_avis": len(df),
        # .str.strip() enlève les espaces au début et à la fin.
        # Un avis qui ne contient QUE des espaces devient alors "" : il est
        # donc compté comme vide (il n'a aucun contenu utile).
        # (... == "") donne une colonne de True/False ; .sum() compte les True
        # (True vaut 1, False vaut 0). int() donne un nombre Python simple,
        # plus lisible à l'affichage qu'un nombre de type numpy.
        "avis_vides": int((df["review_text"].str.strip() == "").sum()),
        # .duplicated() marque True chaque texte DÉJÀ vu plus haut.
        # La première apparition n'est pas comptée, seulement les copies.
        # Exemple : 3 avis identiques -> 2 doublons.
        "textes_en_double": int(df["review_text"].duplicated().sum()),
        # .isna() repère les cases vides (NaN = « Not a Number », valeur manquante).
        "labels_manquants": int(df["label"].isna().sum()),
    }


def check_dataset(df):
    """Vérifie le DataFrame final avant l'export Excel (Q19).

    df : le tableau final (une ligne par avis, toutes les colonnes NLP)

    Ne renvoie rien. Affiche "Toutes les vérifications sont OK" si tout
    va bien ; sinon, s'arrête avec une ValueError qui explique le problème.

    Pourquoi « if ... raise » et pas « assert » ? Python peut être lancé
    avec l'option -O, qui SAUTE tous les assert sans prévenir. Un if suivi
    de raise s'exécute toujours. C'est un garde-fou : mieux vaut planter
    maintenant qu'écrire un fichier Excel faux sans s'en rendre compte.
    """
    # On fabrique la liste des colonnes obligatoires ABSENTES du tableau.
    # Si tout va bien, cette liste reste vide : [].
    missing_columns = []
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            missing_columns.append(column)
    if missing_columns != []:
        raise ValueError(f"Colonnes manquantes : {missing_columns}")
    # Chaque avis doit avoir un identifiant unique, comme un numéro de
    # sécurité sociale. Sinon, impossible de retrouver un avis précis.
    if not df["review_id"].is_unique:
        raise ValueError("Des review_id sont en double")
    # .isin([0, 1]) vérifie chaque label ; .all() exige que TOUS soient OK.
    # Un label 2 ou vide casserait l'entraînement du modèle.
    if not df["label"].isin([0, 1]).all():
        raise ValueError("Un label n'est ni 0 ni 1")
    # Si on arrive ici, aucune vérification n'a échoué.
    print("Toutes les vérifications sont OK")


def remove_excel_illegal_characters(df):
    """Retire les caractères de contrôle invisibles qu'Excel refuse (ex. \x08).

    Utilisé UNIQUEMENT juste avant l'export Excel. Dans notre échantillon,
    un seul avis est concerné (train_pos_01757 commence par 4 caractères \x08).
    Le texte original reste intact dans le DataFrame et dans le fichier IMDb.

    df : le tableau final à écrire dans Excel

    Renvoie : une COPIE du tableau, nettoyée (le tableau reçu n'est pas modifié).

    C'est quoi un « caractère de contrôle » ? Un caractère invisible hérité
    des vieux terminaux, par exemple \x08 = « retour arrière » (la touche
    Backspace). Il ne s'affiche pas, mais le format Excel (.xlsx) l'interdit :
    openpyxl refuserait d'écrire le fichier et lèverait une erreur.

    Exemple : "\x08\x08Great film" devient "Great film".
    """
    # Import placé DANS la fonction : openpyxl n'est chargé que si on
    # appelle vraiment cette fonction (c'est-à-dire au moment de l'export).
    # ILLEGAL_CHARACTERS_RE est un motif (expression régulière) fourni par
    # openpyxl, qui décrit exactement les caractères interdits par Excel.
    # On réutilise leur liste officielle plutôt que d'en écrire une nous-mêmes.
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    # On travaille sur une copie : le DataFrame d'origine (et donc
    # review_text en mémoire) reste intact. Seule la version écrite dans
    # Excel est nettoyée.
    df = df.copy()
    # Petite fonction appliquée à CHAQUE case : on ne nettoie que les textes.
    # Un nombre, un booléen ou une case vide (NaN) est rendu tel quel :
    # ainsi une case vide ne devient pas le texte "nan" dans Excel, et un
    # nombre décimal reste un nombre.
    def clean_cell(value):
        if isinstance(value, str):
            # sub("", texte) remplace chaque caractère interdit par "" (rien),
            # c'est-à-dire le supprime.
            return ILLEGAL_CHARACTERS_RE.sub("", value)
        return value

    # On passe en revue chaque colonne du tableau, une par une.
    for column in df.columns:
        # map applique clean_cell à chaque case de la colonne.
        df[column] = df[column].map(clean_cell)
    # On renvoie la copie nettoyée, prête pour l'export Excel.
    return df
