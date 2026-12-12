# =============================================================
# feature_engineering.py : construire le tableau Excel (Partie D)
#                          et préparer le texte des 4 modèles
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# « Feature engineering » veut dire « fabrication de caractéristiques » :
# on transforme le texte brut en informations utiles (nombre de noms,
# lemmes, racines...). Ce fichier est le POINT DE RENCONTRE entre spaCy
# et NLTK : il appelle les deux et assemble leurs résultats.
#
# Il contient 2 fonctions :
#   - build_dataset : ajoute toutes les colonnes NLP au tableau des avis.
#     C'est ce tableau qui est écrit dans le fichier Excel (Partie D).
#   - prepare_text  : prépare UN avis exactement comme pendant
#     l'entraînement d'un des 4 modèles (Partie E), pour pouvoir prédire
#     le sentiment d'un nouvel avis tapé dans l'application.
#
# PARTIES DU TP
#   D (Q18-Q21) : build_dataset (une ligne par avis, colonnes Excel)
#   E (Q22-Q27) : prepare_text  (même prétraitement à l'entraînement et à la prédiction)
#   Il s'appuie sur les Parties B (spaCy) et C (NLTK).
#
# QUI L'UTILISE ?
#   notebook 04 (construction de l'Excel), src/model_training.py
#   (predict_review -> donc aussi l'application Streamlit) et le test
#   tests/test_preprocessing.py.
# =============================================================
import pandas as pd

# On importe le MODULE spacy_processor en entier (et pas seulement des
# fonctions) parce qu'on a besoin de plusieurs choses dedans : l'objet
# nlp (le modèle spaCy chargé), process_many, get_lemmas, remove_stopwords.
from src import spacy_processor
# Côté NLTK, deux fonctions suffisent.
from src.nltk_processor import nltk_columns, stem_text
# Le nettoyage <br /> commun (voir preprocessing.py).
from src.preprocessing import clean_text


def build_dataset(df):
    """Ajoute toutes les colonnes NLP à un DataFrame d'avis (une ligne par avis).

    df : un DataFrame renvoyé par load_data() (colonnes review_id, split,
         file_name, review_text, label, sentiment)

    Renvoie : un NOUVEAU DataFrame, avec les mêmes lignes dans le même
    ordre, et en plus :
        - char_count (nombre de caractères du texte original) ;
        - les colonnes spaCy : token_count, sentence_count, noun_count,
          verb_count, adjective_count, adverb_count, entity_texts,
          entity_labels, spacy_lemmas, stopword_filtered_text ;
        - les colonnes NLTK : nltk_stems, nltk_lemmas.

    Exemple (idée) :
        >>> full = build_dataset(train_df)   # 5000 lignes
        >>> full.loc[0, ["review_id", "noun_count", "nltk_stems"]]

    Attention : c'est lent (plusieurs minutes pour 7000 avis), car spaCy
    analyse chaque phrase en profondeur.
    """
    # On récupère tous les textes sous forme de liste Python simple.
    # On lit review_text mais on ne le modifie jamais : le nettoyage
    # (<br />) est fait sur des copies, à l'intérieur de spaCy/NLTK.
    texts = df["review_text"].tolist()

    # 1. Colonnes spaCy (nlp.pipe pour aller vite)
    # process_many renvoie une liste de dictionnaires (un par avis) ;
    # pd.DataFrame en fait un tableau : une ligne par avis, une colonne par clé.
    # nlp.pipe traite les avis par paquets au lieu d'un par un : c'est
    # beaucoup plus rapide (comme laver la vaisselle par pleines bassines
    # plutôt qu'assiette par assiette).
    spacy_df = pd.DataFrame(spacy_processor.process_many(texts))

    # 2. Colonnes NLTK
    # Même principe : un dictionnaire par avis -> un tableau.
    # Les deux tableaux (spaCy et NLTK) sont dans le même ordre que texts,
    # donc la ligne 0 de chacun correspond bien au même avis.
    nltk_df = pd.DataFrame([nltk_columns(t) for t in texts])

    # 3. On assemble : colonnes de base + nombre de caractères + spaCy + NLTK
    # reset_index(drop=True) renumérote les lignes 0, 1, 2... comme spacy_df
    # et nltk_df. C'est INDISPENSABLE : pd.concat(axis=1) colle les tableaux
    # côte à côte en alignant les numéros de ligne. Si les numéros ne
    # correspondaient pas, les colonnes d'un avis atterriraient sur la ligne
    # d'un autre avis.
    # .copy() : on travaille sur une copie pour ne pas modifier le df reçu.
    result = df.reset_index(drop=True).copy()
    # Nombre de caractères calculé sur le texte ORIGINAL (balises comprises).
    result["char_count"] = result["review_text"].str.len()
    # axis=1 = coller les tableaux côte à côte (des colonnes en plus),
    # et non l'un sous l'autre (axis=0).
    result = pd.concat([result, spacy_df, nltk_df], axis=1)
    return result


def prepare_text(text, model_name):
    """Transforme un avis brut comme pendant l'entraînement du modèle choisi.

    C'est ce qui permet à l'application de prédire un NOUVEL avis avec
    exactement le même prétraitement que celui utilisé à l'entraînement.

    text       : un avis brut, par exemple "I didn't like this movie."
    model_name : une des 4 clés de EXPERIMENTS (voir config.py) :
                 "original", "spacy_lemma", "nltk_stemming", "stopword_filtered"

    Renvoie : le texte préparé (une chaîne de mots séparés par des espaces).

    Exemples (résultats approximatifs) :
        "original"          -> "I didn't like this movie."   (inchangé)
        "spacy_lemma"       -> "I do not like this movie"
        "nltk_stemming"     -> "i did not like thi movi"
        "stopword_filtered" -> "not like movie"

    Lève ValueError si model_name n'est pas un des 4 noms connus.

    Pourquoi c'est crucial ? Un modèle a appris un « vocabulaire » précis.
    Le modèle NLTK Stemming connaît "movi", pas "movies". Si on lui donnait
    le texte brut, il ne reconnaîtrait presque aucun mot. Analogie : une
    serrure n'accepte que la clé taillée de la même façon.
    """
    # Modèle "Original Text" : il a appris sur le texte brut (review_text),
    # donc on ne touche à rien.
    if model_name == "original":
        return text
    # Modèle "NLTK Stemming" : même fonction que celle qui a rempli la
    # colonne nltk_stems (nettoyage + découpage + racines Porter).
    if model_name == "nltk_stemming":
        return stem_text(text)

    # Les 2 modèles restants utilisent spaCy. On analyse le texte nettoyé
    # UNE seule fois ici, puis on choisit ce qu'on en extrait.
    # (Même nettoyage clean_text que pour la construction de l'Excel.)
    doc = spacy_processor.nlp(clean_text(text))
    # Modèle "spaCy Lemmatization" : on recolle les lemmes avec des espaces,
    # exactement comme la colonne spacy_lemmas.
    if model_name == "spacy_lemma":
        return " ".join(spacy_processor.get_lemmas(doc))
    # Modèle "Stopword Filtering" : mots vides retirés, négations gardées,
    # exactement comme la colonne stopword_filtered_text.
    if model_name == "stopword_filtered":
        return " ".join(spacy_processor.remove_stopwords(doc))

    # Si on arrive ici, le nom ne correspond à aucun modèle : on s'arrête
    # avec un message clair (plutôt que de renvoyer un texte faux en silence).
    raise ValueError(f"Modèle inconnu : {model_name}")
