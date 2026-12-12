# =============================================================
# spacy_processor.py : analyse des avis avec spaCy (Partie B)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Ce fichier regroupe tout ce qui utilise la bibliothèque spaCy.
# spaCy est un outil qui "lit" un texte anglais et nous dit, pour
# chaque mot : où il commence et finit, sa catégorie grammaticale,
# sa forme de dictionnaire, s'il fait partie d'un nom propre, etc.
#
# À QUELLE PARTIE DU TP IL SERT
# -----------------------------
# - Partie B (spaCy, Q4 à Q11) : tokens, phrases, POS, lemmes,
#   entités nommées, stopwords. La fonction analyze_review() est
#   la réponse directe à la question Q11.
# - Partie D (Excel, Q18 à Q21) : spacy_columns() et process_many()
#   calculent les colonnes spaCy du fichier Excel (une ligne par avis).
# - Partie E (classification, Q22 à Q27) : get_lemmas() et
#   remove_stopwords() fabriquent le texte de 2 des 4 modèles
#   ("spaCy Lemmatization" et "Stopword Filtering").
#
# QUI L'UTILISE ?
# ---------------
# - src/feature_engineering.py (construction de l'Excel + préparation
#   du texte avant une prédiction) ;
# - les notebooks 02_spacy_pipeline et 03_nltk_pipeline (comparaison) ;
# - l'application app/streamlit_app.py ;
# - les tests tests/test_preprocessing.py.
#
# PETIT LEXIQUE (pour bien lire la suite)
# ---------------------------------------
# - Token : un "morceau" de texte. Souvent un mot, mais aussi un signe
#   de ponctuation ou un bout de mot. "I don't like it." donne 6 tokens :
#   "I", "do", "n't", "like", "it", ".".
# - POS (Part Of Speech) : la catégorie grammaticale du token
#   (NOUN = nom, VERB = verbe, ADJ = adjectif, ADV = adverbe...).
# - Lemme : la forme "de dictionnaire" d'un mot.
#   "movies" -> "movie", "was" -> "be", "loved" -> "love".
# - Entité nommée : un nom propre reconnu et classé
#   ("Tom Hanks" = PERSON, "Paris" = GPE (lieu), "1999" = DATE).
# - Stopword (mot outil) : un mot très fréquent qui porte peu de sens
#   seul ("the", "a", "is", "of"...).
# - Négation : "not", "no", "never", "n't"... Ce sont des stopwords,
#   MAIS pour le sentiment elles sont essentielles ("good" vs "not good").
#   C'est pour ça qu'on les garde toujours dans ce projet.
# =============================================================
import spacy

# On réutilise les petites fonctions de nettoyage écrites dans preprocessing.py :
# - clean_text   : enlève les balises <br /> et les espaces en trop ;
# - fix_negation : met en minuscules et transforme "n't" en "not" ;
# - is_negation  : dit si un mot est une négation (not, no, never, n't...).
from src.preprocessing import clean_text, fix_negation, is_negation

# On charge le modèle anglais une seule fois (c'est l'étape la plus lente)
# "en_core_web_sm" = modèle anglais (en), généraliste (core), entraîné sur
# du texte du web (web), version petite (sm = small) donc rapide.
# Charger le modèle prend quelques secondes : on le fait ici, au niveau du
# module, pour que ce soit fait UNE fois quand on importe le fichier, et
# pas à chaque avis. Les autres fichiers réutilisent cet objet "nlp".
nlp = spacy.load("en_core_web_sm")


def analyze_review(text):
    """Q11 : analyse un avis et renvoie un dictionnaire de résultats.

    Ce que fait la fonction :
        Elle passe un avis dans spaCy et rassemble, dans un seul
        dictionnaire, tout ce que la Partie B demande d'observer.

    Ce qu'elle reçoit :
        text (str) : un avis brut, tel qu'il est dans le dataset
        (il peut contenir des balises <br />).

    Ce qu'elle renvoie :
        Un dictionnaire avec 6 clés :
        - "token_count"    : nombre de tokens (int) ;
        - "sentence_count" : nombre de phrases (int) ;
        - "lemmas"         : liste des lemmes ;
        - "pos_tags"       : liste de paires (mot, catégorie) ;
        - "entities"       : liste de paires (entité, type) ;
        - "stopwords"      : liste des stopwords trouvés (en minuscules).

    Petit exemple :
        analyze_review("Tom Hanks was great. I loved it!")
        -> token_count = 9, sentence_count = 2,
           entities = [("Tom Hanks", "PERSON")], ...
    """
    # 1. On nettoie le texte (<br /> -> espace), puis on le donne à spaCy.
    #    nlp(...) renvoie un objet "doc" : une liste de tokens déjà analysés
    #    (chaque token connaît son lemme, son POS, s'il est stopword, etc.).
    doc = nlp(clean_text(text))       # spaCy découpe et analyse le texte
    # 2. On construit le dictionnaire de résultats, une clé par notion du TP.
    return {
        # len(doc) = nombre de tokens dans le doc (ponctuation comprise).
        "token_count": len(doc),                                    # nombre de tokens
        # doc.sents est un "générateur" de phrases : on le transforme en
        # liste pour pouvoir compter combien il y en a.
        "sentence_count": len(list(doc.sents)),                      # nombre de phrases
        # Les lemmes sont calculés par la fonction get_lemmas() plus bas.
        "lemmas": get_lemmas(doc),                                  # formes de dictionnaire
        # token.pos_ = catégorie grammaticale universelle (NOUN, VERB, ADJ...).
        # Le "_" final signifie "la version texte" (sans "_" on aurait un numéro).
        "pos_tags": [(token.text, token.pos_) for token in doc],    # (mot, catégorie)
        # doc.ents = les entités nommées trouvées par spaCy.
        # ent.label_ = leur type : PERSON, ORG (organisation), GPE (pays/ville), DATE...
        "entities": [(ent.text, ent.label_) for ent in doc.ents],   # (entité, type)
        # token.is_stop vaut True si le mot est dans la liste de stopwords de spaCy.
        # On met en minuscules pour que "The" et "the" soient comptés pareil.
        "stopwords": [token.text.lower() for token in doc if token.is_stop],  # mots outils
    }


def get_lemmas(doc):
    """Lemmes des mots alphabétiques, en gardant les négations ("n't" -> "not").

    Ce que fait la fonction :
        Elle remplace chaque mot par sa forme de dictionnaire (son lemme).
        Avantage : "loved", "loves" et "loving" deviennent tous "love".
        Le modèle n'a alors qu'UN seul mot à apprendre au lieu de trois.

    Ce qu'elle reçoit :
        doc : un document déjà analysé par spaCy (résultat de nlp(texte)).

    Ce qu'elle renvoie :
        Une liste de lemmes en minuscules. La ponctuation et les nombres
        sont retirés, mais les négations sont conservées.

    Petit exemple :
        get_lemmas(nlp("I didn't like the movies!"))
        -> ["i", "do", "not", "like", "the", "movie"]
        ("did" -> "do", "n't" -> "not", "movies" -> "movie", et le "!" disparaît)
    """
    # Liste vide qu'on va remplir au fur et à mesure.
    lemmas = []
    # On parcourt chaque token du document, un par un.
    for token in doc:
        # on garde les mots (lettres seulement) + les négations comme "n't"
        # token.is_alpha est True seulement si le token ne contient que des
        # lettres. "n't" contient une apostrophe, donc is_alpha est False :
        # sans le "or is_negation(...)", la négation serait perdue !
        if token.is_alpha or is_negation(token.text):
            # token.lemma_ = forme de dictionnaire calculée par spaCy.
            # fix_negation la met en minuscules et change "n't" en "not".
            lemmas.append(fix_negation(token.lemma_))   # ex : "movies" -> "movie"
    return lemmas


def remove_stopwords(doc):
    """Supprime les stopwords et la ponctuation, mais garde les négations.

    Ce que fait la fonction :
        Elle enlève les mots outils ("the", "a", "is"...) et la ponctuation
        pour ne garder que les mots qui portent du sens. Idée : moins de
        "bruit" pour le modèle. MAIS on garde les négations, car
        "not good" et "good" ont des sens opposés.

    Ce qu'elle reçoit :
        doc : un document déjà analysé par spaCy (résultat de nlp(texte)).

    Ce qu'elle renvoie :
        Une liste de mots en minuscules (les mots ne sont PAS lemmatisés,
        on garde leur forme d'origine).

    Petit exemple :
        remove_stopwords(nlp("This movie is not good."))
        -> ["movie", "not", "good"]
    """
    # Liste des mots qu'on garde.
    words = []
    for token in doc:
        # Étape 1 : la ponctuation (".", "!", ",") et les espaces ne portent
        # pas de sentiment ici, on les saute.
        if token.is_punct or token.is_space:
            continue                          # on enlève la ponctuation
        # Étape 2 : on saute les stopwords... SAUF si c'est une négation.
        # "continue" veut dire : on passe directement au token suivant.
        if token.is_stop and not is_negation(token.text):
            continue                          # on enlève le stopword
        # Étape 3 : le mot a passé les deux filtres, on le garde
        # (en minuscules, et "n't" devient "not").
        words.append(fix_negation(token.text))
    return words


def spacy_columns(doc):
    """Colonnes Excel calculées par spaCy pour un avis (Partie D).

    Ce que fait la fonction :
        Elle résume un avis en quelques nombres et textes, qui deviendront
        les colonnes d'UNE ligne du fichier Excel.

    Ce qu'elle reçoit :
        doc : un document déjà analysé par spaCy.

    Ce qu'elle renvoie :
        Un dictionnaire {nom de colonne: valeur}. Exemple de clés :
        "noun_count" (nombre de noms), "entity_texts" (entités séparées
        par "|"), "spacy_lemmas" (lemmes séparés par des espaces)...

    Petit exemple :
        Pour "Tom Hanks was great.", on obtient notamment
        noun_count = 0, adjective_count = 1, entity_texts = "Tom Hanks",
        entity_labels = "PERSON".
    """
    # On récupère la catégorie grammaticale de chaque token dans une liste.
    # Ensuite, compter les noms revient à compter les "NOUN" dans cette liste.
    pos_list = [token.pos_ for token in doc]   # liste des catégories : ["DET", "NOUN", ...]
    return {
        # Taille de l'avis : nombre de tokens et nombre de phrases.
        "token_count": len(doc),
        "sentence_count": len(list(doc.sents)),
        # list.count("NOUN") compte combien de fois "NOUN" apparaît dans la liste.
        "noun_count": pos_list.count("NOUN"),
        "verb_count": pos_list.count("VERB"),
        # Les adjectifs ("great", "boring"...) sont souvent porteurs d'opinion :
        # c'est pour ça qu'on les étudie dans la Partie D.
        "adjective_count": pos_list.count("ADJ"),
        "adverb_count": pos_list.count("ADV"),
        # Une cellule Excel ne peut contenir qu'un texte, pas une liste :
        # on colle donc les entités les unes aux autres avec "|" entre elles.
        # Ex : "Tom Hanks|Paris" et, dans la colonne d'à côté, "PERSON|GPE".
        "entity_texts": "|".join(ent.text for ent in doc.ents),     # vide si aucune entité
        "entity_labels": "|".join(ent.label_ for ent in doc.ents),
        # Ces deux colonnes texte serviront d'entrée à deux des 4 modèles
        # de la Partie E (voir EXPERIMENTS dans src/config.py).
        "spacy_lemmas": " ".join(get_lemmas(doc)),
        "stopword_filtered_text": " ".join(remove_stopwords(doc)),
    }


def process_many(texts):
    """Analyse beaucoup d'avis avec nlp.pipe (bien plus rapide qu'une boucle nlp(text)).

    Ce que fait la fonction :
        Elle calcule les colonnes spaCy (spacy_columns) pour une liste
        entière d'avis, en une seule fois.

    Pourquoi nlp.pipe est plus rapide ?
        Avec une boucle "for t in texts: nlp(t)", spaCy traite les avis
        un par un. Avec nlp.pipe, il les traite par paquets (ici 64 avis
        à la fois). C'est comme laver la vaisselle : on remplit le
        lave-vaisselle et on le lance une fois, au lieu de le lancer
        pour chaque assiette. Sur 7 000 avis, le gain est très net.

    Ce qu'elle reçoit :
        texts (list[str]) : une liste d'avis bruts.

    Ce qu'elle renvoie :
        Une liste de dictionnaires (un par avis, dans le même ordre),
        prête à être transformée en tableau pandas.
    """
    # 1. On nettoie tous les avis d'abord (<br /> -> espace).
    cleaned = [clean_text(t) for t in texts]
    # 2. nlp.pipe(...) renvoie les docs analysés un par un, mais les calcule
    #    par paquets de 64 (batch_size) : c'est ce qui le rend rapide.
    # 3. Pour chaque doc, on calcule ses colonnes Excel.
    return [spacy_columns(doc) for doc in nlp.pipe(cleaned, batch_size=64)]
