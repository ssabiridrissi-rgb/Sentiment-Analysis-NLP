# =============================================================
# ui.py : petits éléments d'affichage réutilisés par l'application
# (aucune logique NLP ici : seulement de la mise en forme)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# Ce module regroupe les "briques" visuelles utilisées par
# app/streamlit_app.py :
#   - apply_style()          : ajoute un peu de CSS (style) à la page ;
#   - page_header(...)       : affiche le titre + sous-titre d'une page ;
#   - sentiment_badge(label) : fabrique un badge coloré POSITIVE / NEGATIVE.
#
# Pourquoi un fichier à part ? Pour ne pas répéter le même code dans
# chaque page, et pour séparer l'APPARENCE (ici) de la LOGIQUE (dans src/).
# Analogie : c'est la boîte de tampons et de feutres de l'application ;
# chaque page vient y piocher au lieu de redessiner à la main.
#
# Rappel CSS : le CSS est le langage qui décrit l'apparence d'une page web
# (couleurs, marges, arrondis...). Streamlit génère du HTML ; on peut donc
# lui ajouter nos propres règles CSS.
# =============================================================
import streamlit as st

# Style CSS léger : cartes, titres, badges
# Le texte ci-dessous est du CSS entouré d'une balise <style>. Il est
# rangé dans une constante (nom en MAJUSCULES = valeur qui ne change pas).
# Ce que fait chaque règle :
#   - [data-testid="stMainBlockContainer"] : zone principale de Streamlit ;
#     on ajoute de l'espace en haut et on limite la largeur à 1200 px
#     pour que les lignes ne soient pas trop longues sur grand écran.
#   - .badge     : forme commune des badges (pilule arrondie, texte gras blanc).
#   - .badge-pos : fond bleu pour POSITIVE.
#   - .badge-neg : fond rouge pour NEGATIVE.
#     (mêmes couleurs que les graphiques de l'application ; le couple
#     bleu / rouge est aussi plus facile à distinguer que vert / rouge
#     pour les personnes daltoniennes)
#   - div[data-testid="stMetric"] : les cartes de chiffres (st.metric)
#     reçoivent un fond gris très léger et des coins arrondis.
CSS = """
<style>
[data-testid="stMainBlockContainer"] {padding-top: 3.5rem; max-width: 1200px;}
.badge {display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px;
        font-weight: 700; font-size: 1.1rem; color: white;}
.badge-pos {background: #2E6FBF;}
.badge-neg {background: #C8414B;}
div[data-testid="stMetric"] {background: rgba(128,128,128,0.08); border-radius: 12px; padding: 0.8rem 1rem;}
</style>
"""


def apply_style():
    """Ajoute le CSS à la page.

    À appeler une fois, au début de l'application. Comme Streamlit relit
    tout le script à chaque clic, ce CSS est réinjecté à chaque exécution,
    ce qui garantit que le style est toujours présent.
    """
    # st.markdown affiche normalement du texte. Par sécurité, Streamlit
    # bloque le HTML par défaut ; unsafe_allow_html=True l'autorise ici,
    # car ce HTML (notre CSS) est écrit par nous et sans danger.
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title, subtitle):
    """Titre + sous-titre en haut d'une page.

    title    : grand titre de la page (ex : "Sentiment Analyzer")
    subtitle : petite phrase grise d'explication sous le titre
    Utiliser la même fonction partout donne un en-tête identique à toutes les pages.
    """
    # Grand titre (équivalent d'un <h1> en HTML)
    st.title(title)
    # Petit texte gris, discret, sous le titre
    st.caption(subtitle)


def sentiment_badge(label):
    """Badge coloré POSITIVE (bleu) ou NEGATIVE (rouge).

    label : 1 pour un avis positif, 0 pour un avis négatif
            (convention du projet : neg = 0, pos = 1).
    Renvoie une CHAÎNE de HTML (elle n'affiche rien elle-même) :
    l'appelant doit la passer à st.markdown(..., unsafe_allow_html=True).
    Les classes "badge", "badge-pos" et "badge-neg" sont définies dans CSS ci-dessus.
    """
    # Label 1 = POSITIVE -> badge bleu
    if label == 1:
        return '<span class="badge badge-pos">POSITIVE</span>'
    # Tout autre label (donc 0) = NEGATIVE -> badge rouge.
    # Pas besoin de "else" : si label valait 1, on serait déjà sorti avec "return".
    return '<span class="badge badge-neg">NEGATIVE</span>'
