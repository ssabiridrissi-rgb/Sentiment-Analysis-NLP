# =============================================================
# visualization.py : graphiques simples avec matplotlib
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Toutes les fonctions qui dessinent des graphiques du projet sont ici,
# pour que les notebooks restent courts et que tous les graphiques aient
# le même style (mêmes couleurs, même ordre NEGATIVE puis POSITIVE).
# Chaque graphique est aussi enregistré en image PNG dans reports/figures/
# pour pouvoir le mettre dans le rapport.
#
# On utilise deux bibliothèques :
# - matplotlib : la bibliothèque de base pour dessiner en Python ;
# - seaborn    : une surcouche de matplotlib qui fait de beaux graphiques
#                statistiques en une ligne à partir d'un tableau pandas.
#
# À QUELLE PARTIE DU TP IL SERT
# -----------------------------
# - Partie B (spaCy, Q4 à Q11) : save_displacy() enregistre les images
#   displaCy (arbre de dépendances, entités surlignées).
# - Partie D (Excel, Q18 à Q21) : plot_mean_features(),
#   plot_token_distribution() et plot_adjective_ratio() comparent les
#   avis positifs et négatifs.
# - Partie E (classification, Q22 à Q27) : plot_confusion_matrix() et
#   plot_model_comparison() montrent les résultats des 4 modèles.
#
# QUI L'UTILISE ?
# ---------------
# - les notebooks 02_spacy_pipeline, 04_excel_data_analysis et
#   05_sentiment_classification.
# =============================================================
# plt : le module de matplotlib qui crée les figures et les axes.
import matplotlib.pyplot as plt
# sns : seaborn, pour les boîtes à moustaches, histogrammes, cartes de chaleur...
import seaborn as sns

# FIGURES_DIR = le dossier reports/figures/ (défini dans src/config.py).
from src.config import FIGURES_DIR

# Une couleur fixe par sentiment, utilisée dans tous les graphiques
# (rouge pour NEGATIVE, bleu pour POSITIVE). Le lecteur retrouve ainsi
# les mêmes repères d'un graphique à l'autre.
COLORS = {"NEGATIVE": "#C8414B", "POSITIVE": "#2E6FBF"}
# Ordre d'affichage fixe : toujours NEGATIVE à gauche, POSITIVE à droite.
ORDER = ["NEGATIVE", "POSITIVE"]


def save(fig, file_name):
    """Enregistre une figure dans reports/figures/.

    Ce qu'elle reçoit :
        fig       : la figure matplotlib à enregistrer ;
        file_name : le nom du fichier, ex. "model_comparison.png".

    Ce qu'elle renvoie :
        Le chemin complet du fichier créé.
    """
    # 1. On crée le dossier s'il n'existe pas encore (pas d'erreur s'il existe).
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # 2. Chemin complet du fichier : reports/figures/<file_name>.
    path = FIGURES_DIR / file_name
    # 3. On enregistre l'image :
    #    - dpi=150 : bonne résolution (image nette dans un rapport) ;
    #    - bbox_inches="tight" : on coupe les marges blanches inutiles,
    #      sans couper les titres ni les légendes.
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_mean_features(train_df):
    """Barres : moyenne de token_count, sentence_count et adjective_count par sentiment.

    Question à laquelle répond ce graphique (Partie D) :
        Les avis positifs et négatifs ont-ils la même longueur ?
        Utilisent-ils autant d'adjectifs ?

    Ce qu'elle reçoit :
        train_df : le tableau des avis d'entraînement (feuille "train" de
                   l'Excel), avec les colonnes "sentiment", "token_count",
                   "sentence_count" et "adjective_count".

    Ce qu'elle renvoie :
        La figure matplotlib (3 petits graphiques côte à côte).
        Elle est aussi enregistrée dans mean_features_by_sentiment.png.
    """
    # Les 3 colonnes qu'on veut comparer.
    columns = ["token_count", "sentence_count", "adjective_count"]
    # groupby("sentiment") : on sépare les avis en deux groupes (NEGATIVE, POSITIVE).
    # [columns].mean()     : on calcule la moyenne de chaque colonne dans chaque groupe.
    # .loc[ORDER]          : on range les lignes dans l'ordre NEGATIVE puis POSITIVE.
    # Résultat : un petit tableau de 2 lignes x 3 colonnes.
    means = train_df.groupby("sentiment")[columns].mean().loc[ORDER]

    # On crée une figure avec 1 ligne et 3 cases (axes), une par colonne.
    # figsize = taille de la figure en pouces (largeur, hauteur).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    # zip associe chaque case à sa colonne : (case 1, token_count), (case 2, ...)...
    for ax, column in zip(axes, columns):
        # Deux barres : une pour NEGATIVE, une pour POSITIVE, avec leur couleur.
        ax.bar(means.index, means[column], color=[COLORS[s] for s in means.index], width=0.6)
        ax.set_title(f"Mean {column}")
        # On écrit la valeur au-dessus de chaque barre (1 chiffre après la virgule).
        # enumerate donne la position i (0, 1) et la valeur de chaque barre.
        for i, value in enumerate(means[column]):
            ax.text(i, value, f"{value:.1f}", ha="center", va="bottom")
        # On cache les bordures du haut et de droite : graphique plus épuré.
        ax.spines[["top", "right"]].set_visible(False)
    # Titre général au-dessus des 3 graphiques.
    fig.suptitle("Training reviews: average linguistic features by sentiment")
    # tight_layout ajuste les espacements pour que rien ne se chevauche.
    fig.tight_layout()
    save(fig, "mean_features_by_sentiment.png")
    return fig


def plot_token_distribution(train_df):
    """Boîtes à moustaches : distribution du nombre de tokens par sentiment.

    Qu'est-ce qu'une boîte à moustaches ?
        La boîte contient la moitié "du milieu" des avis (du 25e au 75e
        pourcentage), le trait dans la boîte est la médiane (la valeur du
        milieu), et les moustaches montrent l'étendue des valeurs habituelles.
        Elle montre mieux qu'une simple moyenne si les longueurs varient beaucoup.

    Ce qu'elle reçoit :
        train_df : le tableau des avis d'entraînement (colonnes
                   "sentiment" et "token_count").

    Ce qu'elle renvoie :
        La figure matplotlib, aussi enregistrée dans token_count_boxplot.png.
    """
    # Une seule case (ax) pour ce graphique.
    fig, ax = plt.subplots(figsize=(7, 4))
    # x = groupe (NEGATIVE / POSITIVE), y = valeur étudiée (nombre de tokens).
    # hue="sentiment" + palette=COLORS : chaque boîte prend la couleur de son sentiment.
    # showfliers=False : on cache les valeurs extrêmes (quelques avis très
    # longs écraseraient le graphique et on ne verrait plus les boîtes).
    sns.boxplot(data=train_df, x="sentiment", y="token_count", order=ORDER,
                hue="sentiment", palette=COLORS, showfliers=False, ax=ax)
    ax.set_title("Token count per review (train, outliers hidden)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "token_count_boxplot.png")
    return fig


def plot_adjective_ratio(train_df):
    """Histogramme : part des adjectifs dans chaque avis (adjectifs / tokens).

    Pourquoi une part (ratio) et pas un simple nombre ?
        Un avis long a forcément plus d'adjectifs qu'un avis court.
        En divisant par le nombre de tokens, on compare des avis de
        longueurs différentes de façon juste.
        Ex : 10 adjectifs sur 200 tokens -> ratio = 0.05 (5 %).

    Ce qu'elle reçoit :
        train_df : le tableau des avis d'entraînement (colonnes
                   "sentiment", "adjective_count" et "token_count").

    Ce qu'elle renvoie :
        La figure matplotlib, aussi enregistrée dans adjective_ratio_hist.png.
    """
    # assign crée une COPIE du tableau avec une nouvelle colonne
    # "adjective_ratio" (le tableau d'origine n'est pas modifié).
    data = train_df.assign(adjective_ratio=train_df["adjective_count"] / train_df["token_count"])
    fig, ax = plt.subplots(figsize=(7, 4))
    # Histogramme : on range les ratios dans 40 intervalles (bins=40) et on
    # dessine la quantité d'avis dans chaque intervalle.
    # - hue="sentiment"   : une courbe par sentiment, superposées ;
    # - element="step"    : contour en escalier (les deux courbes restent lisibles) ;
    # - stat="density"    : on affiche une densité plutôt qu'un nombre d'avis ;
    # - common_norm=False : chaque sentiment est normalisé séparément, pour
    #                       comparer les FORMES des deux distributions.
    sns.histplot(data=data, x="adjective_ratio", hue="sentiment", hue_order=ORDER,
                 palette=COLORS, bins=40, element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title("Share of adjectives per review (train)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "adjective_ratio_hist.png")
    return fig


def plot_confusion_matrix(matrix, title, ax):
    """Dessine une matrice de confusion 2x2 sur un axe donné.

    Ce qu'elle reçoit :
        matrix : la matrice [[VN, FP], [FN, VP]] renvoyée par
                 model_evaluation.evaluate (ligne = vraie classe,
                 colonne = classe prédite) ;
        title  : le titre de la case, ex. le nom du modèle ;
        ax     : la case (axe matplotlib) où dessiner. On la reçoit en
                 paramètre pour pouvoir placer les 4 matrices des 4
                 modèles côte à côte dans une même figure.

    Ce qu'elle renvoie :
        Rien : elle dessine directement dans ax (et n'enregistre rien,
        c'est le notebook qui appelle save() sur la figure complète).

    Comment la lire ?
        La diagonale (haut-gauche et bas-droite) = bonnes réponses.
        Les deux autres cases = erreurs. Plus la diagonale est foncée, mieux c'est.
    """
    # heatmap = carte de chaleur : chaque case est colorée selon sa valeur.
    # - annot=True   : on écrit le nombre dans chaque case ;
    # - fmt="d"      : format nombre entier ("d" = decimal integer) ;
    # - cmap="Blues" : palette de bleus (plus c'est grand, plus c'est foncé) ;
    # - cbar=False   : pas de barre de couleurs à côté (inutile ici) ;
    # - xticklabels / yticklabels : on remplace 0/1 par NEGATIVE/POSITIVE.
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=ORDER, yticklabels=ORDER)
    # Axe horizontal = ce que le modèle a prédit ; axe vertical = la vérité.
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)


def plot_model_comparison(results_df):
    """Barres groupées : accuracy, precision, recall, F1 pour chaque modèle.

    Ce qu'elle reçoit :
        results_df : un tableau avec une ligne par modèle, une colonne
                     "preprocessing_strategy" (nom du modèle) et les
                     colonnes "accuracy", "precision", "recall", "f1".

    Ce qu'elle renvoie :
        La figure matplotlib, aussi enregistrée dans model_comparison.png.
    """
    # Les 4 métriques à afficher.
    metrics = ["accuracy", "precision", "recall", "f1"]
    # melt transforme le tableau "large" en tableau "long", le format
    # qu'attend seaborn pour faire des barres groupées.
    # Avant : 1 ligne par modèle, 4 colonnes de scores.
    #   preprocessing_strategy | accuracy | precision | recall | f1
    # Après : 1 ligne par (modèle, métrique), soit 4 x 4 = 16 lignes.
    #   preprocessing_strategy | metric   | score
    data = results_df.melt(id_vars="preprocessing_strategy", value_vars=metrics,
                           var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    # x = la métrique, y = le score, hue = le modèle : pour chaque métrique,
    # on obtient 4 barres côte à côte (une par modèle), une couleur par modèle.
    sns.barplot(data=data, x="metric", y="score", hue="preprocessing_strategy",
                palette=["#2E6FBF", "#E69F00", "#009E73", "#8C5BB5"], ax=ax)
    ax.set_ylim(0, 1)   # axe complet : on ne grossit pas artificiellement les écarts
    # ax.containers = les groupes de barres (un par modèle).
    # bar_label écrit le score au-dessus de chaque barre, avec 3 décimales.
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_title("Model comparison on the 2,000 test reviews")
    # Légende placée SOUS le graphique, sur 4 colonnes, sans cadre,
    # pour qu'elle ne cache aucune barre.
    ax.legend(title="", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "model_comparison.png")
    return fig


def save_displacy(html, file_name):
    """Enregistre une visualisation displaCy en HTML puis en image PNG.

    La capture PNG utilise Playwright avec le navigateur Edge installé sur Windows.
    Si la capture échoue, le fichier HTML reste disponible (on peut l'ouvrir dans un navigateur).

    C'est quoi displaCy ?
        L'outil de dessin de spaCy (Partie B). Il montre les entités
        surlignées en couleur ou l'arbre des liens entre les mots.
        Il produit du HTML (une page web), pas une image. Pour mettre le
        résultat dans un rapport, on "photographie" cette page avec
        Playwright (un outil qui pilote un navigateur automatiquement).

    Ce qu'elle reçoit :
        html      : le code HTML produit par spacy.displacy.render(..., page=True) ;
        file_name : le nom des fichiers SANS extension, ex. "displacy_entities".

    Ce qu'elle renvoie :
        Le chemin de l'image PNG dans reports/screenshots/ si la capture a
        réussi, ou None si elle a échoué (le HTML reste alors disponible).
    """
    # Imports placés DANS la fonction : on n'en a besoin qu'ici, et ça évite
    # de les charger quand on utilise seulement les autres graphiques.
    # subprocess : lancer un autre programme depuis Python.
    # sys        : sys.executable = le chemin du Python en cours d'utilisation.
    import subprocess
    import sys

    from src.config import SCREENSHOTS_DIR

    # 1. On crée le dossier reports/screenshots/ si besoin.
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    # 2. On prépare les deux chemins : la page HTML et l'image PNG.
    html_path = SCREENSHOTS_DIR / f"{file_name}.html"
    png_path = SCREENSHOTS_DIR / f"{file_name}.png"
    # 3. On écrit la page HTML sur le disque (utf-8 pour garder les accents).
    html_path.write_text(html, encoding="utf-8")

    # 4. On prépare la commande de capture, sous forme de liste de morceaux.
    #    Elle revient à taper dans un terminal :
    #    python -m playwright screenshot --channel msedge --full-page <page> <image>
    #    - --channel msedge : utiliser le navigateur Edge déjà installé sur Windows ;
    #    - --full-page      : capturer toute la page, pas seulement le haut ;
    #    - as_uri()         : transforme le chemin en adresse "file:///..." lisible
    #                         par un navigateur.
    command = [sys.executable, "-m", "playwright", "screenshot", "--channel", "msedge",
               "--full-page", html_path.as_uri(), str(png_path)]
    # 5. On lance la commande et on attend qu'elle finisse.
    #    capture_output=True : on récupère ses messages au lieu de les afficher ;
    #    text=True           : ces messages sont lus comme du texte.
    result = subprocess.run(command, capture_output=True, text=True)
    # 6. returncode = 0 veut dire "tout s'est bien passé" (convention des programmes).
    #    On vérifie aussi que l'image existe vraiment sur le disque.
    if result.returncode == 0 and png_path.exists():
        print("Image enregistrée :", png_path)
        return png_path
    # Échec : on le dit, et on renvoie None (« pas d'image ») plutôt qu'un
    # chemin vers un fichier qui n'existe pas.
    print("Capture PNG impossible, HTML disponible :", html_path)
    return None
