# =============================================================
# ui.py : petits éléments d'affichage réutilisés par l'application
# (aucune logique NLP ici : seulement de la mise en forme)
# =============================================================
#
# RÔLE DE CE FICHIER
# ------------------
# L'application a l'allure d'une "copie corrigée" : le modèle lit l'avis
# comme un professeur, souligne les mots décisifs (rouge = négatif,
# vert = positif) et écrit son verdict dans la marge.
#
# Ce module regroupe les "briques" visuelles utilisées par
# app/streamlit_app.py :
#   - apply_style()               : ajoute le CSS (style) à la page ;
#   - page_header(...)            : titre + sous-titre d'une page ;
#   - sentiment_badge(label)      : petite pastille POSITIF / NÉGATIF ;
#   - underlined_review(...)      : l'avis avec les mots décisifs soulignés ;
#   - margin_verdict(...)         : le verdict écrit "dans la marge" ;
#   - preprocessing_card(...)     : une colonne "même avis, autre prétraitement".
#
# Pourquoi un fichier à part ? Pour ne pas répéter le même code dans
# chaque page, et pour séparer l'APPARENCE (ici) de la LOGIQUE (dans src/).
#
# SÉCURITÉ : le texte écrit par l'utilisateur est toujours "échappé" avec
# html.escape avant d'être mis dans du HTML. Ainsi, s'il tape "<script>",
# ce texte s'affiche tel quel au lieu d'être exécuté par le navigateur.
# =============================================================
import html   # html.escape : rend un texte sans danger dans une page HTML
import re     # expressions régulières : découper un texte en mots

import streamlit as st

# Les couleurs de la "copie corrigée", rangées dans des constantes
# (nom en MAJUSCULES = valeur qui ne change pas).
INK = "#1d2a6b"        # encre bleu nuit : titres, barre latérale
PAPER = "#fbfaf6"      # papier : fond de la page
RED = "#c8102e"        # rouge du correcteur : NÉGATIF
GREEN = "#1f7a4d"      # vert : POSITIF
HAIRLINE = "#e7e3d8"   # filet fin entre les blocs
MUTED = "#5b6172"      # texte secondaire (légendes)

# Style CSS de toute l'application.
# Ce que font les grandes règles :
#   - la zone principale est limitée à 1240 px de large ;
#   - les chiffres utilisent des "chiffres tabulaires" (tous la même largeur),
#     pour que les colonnes de nombres restent alignées ;
#   - les titres sont à l'encre, sans ombres ni dégradés ;
#   - .mot-pos / .mot-neg : soulignement vert / rouge des mots décisifs ;
#   - .verdict : le grand verdict dans la marge, séparé par un filet rouge
#     (comme la marge rouge d'une copie d'école) ;
#   - .chip : petite pastille de verdict ;
#   - .carte-pre : une colonne de la comparaison des 4 prétraitements.
STYLE = f"""
<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding-top: 2.2rem; }}
html, body, [class*="st-"] {{ font-variant-numeric: tabular-nums; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 700; }}
::selection {{ background: #d9def5; }}
[data-testid="stMetric"] {{ border-top: 1px solid {HAIRLINE}; padding-top: .6rem; }}
[data-testid="stMetricValue"] {{ color: {INK}; }}
[data-testid="stSidebar"] h2 {{ color: #f4f2ea; font-size: 1.35rem; margin-bottom: 0; }}
hr {{ border-color: {HAIRLINE}; }}

.copie {{ font-size: 1.32rem; line-height: 2.05; color: #1d2433; }}
.mot-pos {{ text-decoration: underline 2.5px {GREEN}; text-underline-offset: 5px; }}
.mot-neg {{ text-decoration: underline 2.5px {RED}; text-underline-offset: 5px; }}
.legende {{ color: {MUTED}; font-size: .9rem; margin-top: .4rem; }}
.legende .mot-pos, .legende .mot-neg {{ color: #1d2433; }}

.verdict {{ border-left: 2px solid {RED}; padding: .2rem 0 .2rem 1.4rem; }}
.verdict .mot {{ font-size: 2.6rem; font-weight: 700; line-height: 1.1; }}
.verdict .probas {{ margin-top: .8rem; font-size: 1.05rem; color: #1d2433; }}
.verdict .probas b {{ font-size: 1.25rem; }}
.verdict .note {{ margin-top: .7rem; color: {MUTED}; font-size: .92rem; font-style: italic; }}

.chip {{ display: inline-block; padding: .12rem .55rem; border-radius: 3px;
        font-size: .78rem; font-weight: 700; letter-spacing: .04em; color: white; }}
.chip-pos {{ background: {GREEN}; }}
.chip-neg {{ background: {RED}; }}

.carte-pre {{ border-top: 1px solid {INK}; padding-top: .7rem; }}
.carte-pre .nom {{ font-weight: 700; color: {INK}; }}
.carte-pre .proba {{ color: {MUTED}; font-size: .88rem; margin: .3rem 0 .5rem; }}
.carte-pre .texte {{ font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
                     font-size: .82rem; line-height: 1.55; color: #2b3142;
                     max-height: 9.5rem; overflow-y: auto; word-break: break-word; }}
</style>
"""


def apply_style():
    """Ajoute notre CSS à la page (à appeler une fois, en haut de l'application)."""
    st.html(STYLE)


def page_header(title, subtitle):
    """Affiche le titre d'une page et une phrase d'explication en dessous."""
    st.title(title)
    st.caption(subtitle)


def sentiment_badge(label):
    """Renvoie le HTML d'une petite pastille de verdict.

    label : 1 = POSITIF (pastille verte), 0 = NÉGATIF (pastille rouge).
    """
    if label == 1:
        return '<span class="chip chip-pos">POSITIF</span>'
    return '<span class="chip chip-neg">NÉGATIF</span>'


def underlined_review(prepared, scores, how_many=6):
    """Renvoie le HTML de l'avis avec les mots décisifs soulignés.

    prepared : le texte tel que le modèle le lit ;
    scores   : {terme: score} calculé par explain_review (src/model_training.py) ;
    how_many : combien de mots souligner de chaque côté (positif / négatif).

    Seuls les mots seuls sont soulignés (pas les paires de mots), pour que
    le soulignement tombe exactement sur un mot visible du texte.
    """
    # 1. On sépare les mots positifs et négatifs (score assez marqué : plus de 0.6).
    positive_words = []
    negative_words = []
    for term, score in scores.items():
        if " " in term:            # une paire de mots : on l'ignore ici
            continue
        if score > 0.6:
            positive_words.append((score, term))
        elif score < -0.6:
            negative_words.append((score, term))
    # 2. On garde les plus forts de chaque côté.
    positive_words.sort(reverse=True)    # du plus positif au moins positif
    negative_words.sort()                # du plus négatif au moins négatif
    to_green = set()
    for score, term in positive_words[:how_many]:
        to_green.add(term)
    to_red = set()
    for score, term in negative_words[:how_many]:
        to_red.add(term)

    # 3. On découpe le texte en morceaux : des mots (\w+) et le reste (espaces,
    #    ponctuation), pour pouvoir le recoller exactement à l'identique.
    pieces = re.findall(r"\w+|\W+", prepared)
    parts = []
    for piece in pieces:
        safe = html.escape(piece)          # jamais de HTML venant de l'utilisateur
        word = piece.lower()
        if word in to_green:
            parts.append(f'<span class="mot-pos">{safe}</span>')
        elif word in to_red:
            parts.append(f'<span class="mot-neg">{safe}</span>')
        else:
            parts.append(safe)
    return '<div class="copie">' + "".join(parts) + "</div>"


def margin_verdict(label, proba_neg, proba_pos):
    """Renvoie le HTML du verdict "écrit dans la marge"."""
    if label == 1:
        word, color = "POSITIF", GREEN
    else:
        word, color = "NÉGATIF", RED
    return (
        '<div class="verdict">'
        f'<div class="mot" style="color:{color}">{word}</div>'
        '<div class="probas">'
        f'P(positif) <b>{proba_pos:.1%}</b><br>'
        f'P(négatif) <b>{proba_neg:.1%}</b>'
        '</div>'
        '<div class="note">Un score, pas une certitude : Naive Bayes additionne '
        'les indices de chaque mot comme s\'ils étaient indépendants, '
        'd\'où des probabilités souvent extrêmes.</div>'
        '</div>'
    )


def preprocessing_card(display_name, prepared, label, proba_pos):
    """Renvoie le HTML d'une colonne de la comparaison "même avis, 4 prétraitements".

    display_name : nom du prétraitement (ex. "spaCy Lemmatization") ;
    prepared     : le texte transformé que CE modèle lit vraiment ;
    label        : son verdict (0 ou 1) ; proba_pos : sa probabilité POSITIF.
    """
    return (
        '<div class="carte-pre">'
        f'<div class="nom">{html.escape(display_name)}</div>'
        f'<div class="proba">{sentiment_badge(label)}&nbsp; P(positif) {proba_pos:.1%}</div>'
        f'<div class="texte">{html.escape(prepared)}</div>'
        '</div>'
    )
