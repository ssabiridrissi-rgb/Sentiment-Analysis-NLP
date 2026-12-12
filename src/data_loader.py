# =============================================================
# data_loader.py : lire les avis IMDb (Partie A - Q1)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# C'est la PORTE D'ENTRÉE des données. Il va chercher les fichiers texte
# du dataset IMDb sur le disque et les range dans un tableau pandas
# (un DataFrame : un tableau avec des lignes et des colonnes, comme une
# feuille Excel). Une ligne = un avis.
#
# Rappel de l'organisation du dataset sur le disque :
#   data/raw/aclImdb/train/pos/  -> 12 500 avis positifs (un fichier .txt par avis)
#   data/raw/aclImdb/train/neg/  -> 12 500 avis négatifs
#   data/raw/aclImdb/test/pos/   et  test/neg/  -> même chose pour le test
# Le label (positif / négatif) n'est PAS écrit dans le fichier :
# c'est le NOM DU DOSSIER qui le donne.
#
# PARTIE DU TP : surtout A (Q1 : chargement). La fonction inspection_sample
# fournit aussi les quelques avis étudiés en détail dans les Parties B et C.
#
# QUI L'UTILISE ?
#   notebooks 01 (exploration), 02 (spaCy), 03 (NLTK), 04 (Excel)
#   et le test tests/test_data_loader.py.
# =============================================================
import random   # module standard de Python pour les tirages au hasard

import pandas as pd   # pandas : la bibliothèque des tableaux de données

# On importe les réglages depuis config.py au lieu de les réécrire ici :
# ainsi, une seule source de vérité pour le dossier, les tailles et la graine.
from src.config import IMDB_DIR, N_TEST_PER_CLASS, N_TRAIN_PER_CLASS, RANDOM_SEED


def load_reviews(split, sentiment, n_reviews, seed=RANDOM_SEED):
    """Lit n_reviews avis d'un dossier, par exemple train/pos.

    split     : "train" ou "test"
    sentiment : "pos" ou "neg"
    n_reviews : combien d'avis tirer au hasard dans ce dossier (ex. 2500)
    seed      : graine du tirage (par défaut RANDOM_SEED = 42, voir config.py)

    Renvoie : un DataFrame pandas avec une ligne par avis et 6 colonnes :
        review_id, split, file_name, review_text, label, sentiment

    Exemple :
        >>> df = load_reviews("train", "pos", 3)
        >>> df["review_id"].tolist()
        ['train_pos_00001', 'train_pos_00002', 'train_pos_00003']
        >>> df["label"].tolist()
        [1, 1, 1]

    Lève FileNotFoundError si le dataset n'a pas été téléchargé.
    """
    # On construit le chemin du dossier, ex. .../aclImdb/train/pos
    folder = IMDB_DIR / split / sentiment
    # Si le dossier n'existe pas, on s'arrête tout de suite avec un message
    # CLAIR qui dit quoi faire. C'est mieux qu'une erreur obscure plus loin.
    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}. Téléchargez d'abord le dataset.")

    # 1. Liste triée des fichiers (le tri rend le tirage reproductible)
    # Pourquoi trier ? glob() renvoie les fichiers dans l'ordre où le
    # système les donne, et cet ordre peut changer d'un ordinateur à
    # l'autre. Si la liste de départ change, le tirage change aussi, même
    # avec la même graine. En triant, on part toujours de la même liste.
    # Analogie : pour tirer les mêmes cartes, il faut d'abord ranger le
    # paquet dans le même ordre.
    files = sorted(folder.glob("*.txt"))

    # 2. Tirage aléatoire avec une graine fixe
    # random.Random(seed) crée NOTRE PROPRE générateur de hasard, réglé sur
    # la graine 42 : avec la même graine, on tire toujours les mêmes fichiers.
    # Pourquoi un générateur à nous plutôt que random.seed(seed) ?
    # random.seed() règle le hasard de TOUT le programme : un autre code qui
    # utilise random serait modifié sans le savoir. Ici, le réglage reste
    # local à cette fonction. Le tirage obtenu est exactement le même.
    # Remarque : comme la même graine sert pour pos et pour neg (deux
    # dossiers de même taille), on tire les mêmes positions dans les deux
    # listes. C'est sans gravité (les fichiers sont différents) ; on le garde
    # pour ne pas changer l'échantillon du TP.
    tirage = random.Random(seed)
    # sample tire n_reviews fichiers DIFFÉRENTS (sans remise :
    # le même avis ne peut pas être pris deux fois).
    files = tirage.sample(files, n_reviews)
    # On retrie les fichiers choisis : l'ordre des lignes du tableau est
    # ainsi stable et facile à relire (les review_id suivent l'ordre des noms).
    files = sorted(files)

    # 3. Le nom du dossier donne le label : neg = 0, pos = 1
    # Pourquoi des nombres ? Les modèles de machine learning travaillent
    # avec des nombres, pas avec des mots. On garde aussi plus bas une
    # colonne lisible "sentiment" pour les humains.
    label = 1 if sentiment == "pos" else 0

    # 4. Une ligne par avis
    # On remplit une liste de dictionnaires (un dictionnaire = une ligne),
    # puis on la transforme d'un coup en DataFrame à la fin.
    rows = []
    # enumerate(..., start=1) donne à la fois un numéro (1, 2, 3...) et le
    # fichier. Le numéro sert à fabriquer un identifiant unique.
    for i, path in enumerate(files, start=1):
        rows.append({
            # {i:05d} écrit le numéro sur 5 chiffres avec des zéros devant
            # (1 -> 00001). Ainsi les identifiants se trient bien.
            "review_id": f"{split}_{sentiment}_{i:05d}",   # ex : train_pos_00001
            "split": split,                                 # "train" ou "test"
            "file_name": path.name,                         # nom du fichier d'origine, ex. "1234_9.txt" (traçabilité)
            # On lit le fichier en UTF-8 (pour les accents et caractères
            # spéciaux) et on garde le texte EXACTEMENT tel quel.
            # Pourquoi ne jamais modifier review_text ? C'est la « pièce à
            # conviction » d'origine : on peut toujours revenir à la source,
            # vérifier un résultat, et c'est le texte de l'expérience
            # "Original Text". Les nettoyages se font sur des COPIES.
            "review_text": path.read_text(encoding="utf-8"),  # texte original, non modifié
            "label": label,                                 # 0 ou 1 (pour le modèle)
            "sentiment": "POSITIVE" if label == 1 else "NEGATIVE",   # version lisible (pour les humains)
        })
    # Transformation de la liste de lignes en tableau pandas
    return pd.DataFrame(rows)


def inspection_sample(train_df, n_per_class=3, seed=RANDOM_SEED):
    """Choisit quelques avis courts (300 à 700 caractères) pour l'inspection détaillée.

    Le même échantillon est utilisé avec spaCy (Partie B) et NLTK (Partie C).

    train_df    : le DataFrame d'entraînement renvoyé par load_data()
    n_per_class : nombre d'avis à prendre par sentiment (par défaut 3)
    seed        : graine du tirage, pour retrouver toujours les mêmes avis

    Renvoie : un petit DataFrame de 2 * n_per_class lignes
    (par défaut 3 NEGATIVE + 3 POSITIVE = 6 avis), numérotées 0, 1, 2...

    Pourquoi des avis courts ? Pour pouvoir afficher et lire à l'œil
    chaque token, chaque lemme, chaque entité. Un avis de 3 000
    caractères serait illisible à l'écran.
    Pourquoi le même échantillon pour spaCy et NLTK ? Pour comparer les
    deux bibliothèques sur les mêmes phrases, sinon la comparaison ne
    voudrait rien dire.
    """
    # On garde seulement les avis dont la longueur (en caractères) est
    # comprise entre 300 et 700 (bornes incluses).
    short = train_df[train_df["review_text"].str.len().between(300, 700)]
    # groupby("sentiment") sépare les avis en deux groupes (NEGATIVE / POSITIVE),
    # puis .sample tire n_per_class avis dans CHAQUE groupe.
    # Résultat : autant de positifs que de négatifs.
    # random_state=seed : même rôle que la graine, le tirage est reproductible.
    sample = short.groupby("sentiment").sample(n=n_per_class, random_state=seed)
    # reset_index(drop=True) renumérote les lignes 0, 1, 2... et jette
    # l'ancienne numérotation (qui serait du genre 42, 1873, 3021...).
    return sample.reset_index(drop=True)


def load_data():
    """Charge 5000 avis train et 2000 avis test, dans deux tableaux séparés.

    Ne reçoit rien : les tailles viennent de config.py
    (N_TRAIN_PER_CLASS = 2500, N_TEST_PER_CLASS = 1000).

    Renvoie : un tuple (train_df, test_df)
        train_df : 5000 lignes (2500 NEGATIVE puis 2500 POSITIVE)
        test_df  : 2000 lignes (1000 NEGATIVE puis 1000 POSITIVE)

    Exemple :
        >>> train_df, test_df = load_data()
        >>> len(train_df), len(test_df)
        (5000, 2000)

    Pourquoi garder train et test SÉPARÉS ? Le modèle apprend sur le train
    et il est noté sur le test. S'il voyait les avis du test pendant
    l'apprentissage, ce serait comme donner les réponses de l'examen
    avant l'examen : la note serait trop belle et fausse.
    """
    # pd.concat colle plusieurs tableaux l'un sous l'autre.
    # ignore_index=True renumérote les lignes de 0 à 4999 (sinon on aurait
    # deux fois les numéros 0 à 2499, un numéro de ligne en double).
    train_df = pd.concat([
        load_reviews("train", "neg", N_TRAIN_PER_CLASS),   # 2500 avis négatifs
        load_reviews("train", "pos", N_TRAIN_PER_CLASS),   # 2500 avis positifs
    ], ignore_index=True)

    # Même chose pour le test, avec des avis pris dans les dossiers test/
    # (jamais dans train/) : aucun avis n'est partagé entre les deux.
    test_df = pd.concat([
        load_reviews("test", "neg", N_TEST_PER_CLASS),     # 1000 avis négatifs
        load_reviews("test", "pos", N_TEST_PER_CLASS),     # 1000 avis positifs
    ], ignore_index=True)

    # On renvoie les deux tableaux en même temps (un tuple).
    return train_df, test_df
