"""From Movie Reviews to Sentiment Insights - project package.

Rôle de ce fichier
------------------
Ce fichier (même presque vide) dit à Python : « le dossier src est un
PAQUET, c'est-à-dire une boîte qui contient plusieurs modules ».
Grâce à lui, on peut écrire dans les notebooks, les tests et l'application :

    from src.config import RANDOM_SEED
    from src import spacy_processor

Analogie : c'est l'étiquette collée sur un carton de déménagement.
Sans étiquette, Python ne sait pas que le carton « src » contient des
outils à utiliser.

Partie du TP : toutes (A, B, C, D, E). Il ne contient aucun code de calcul.

Ce que contient le paquet src :
    config.py              réglages communs (chemins, graine 42, tailles...)
    data_loader.py         Partie A (Q1) : lecture des avis IMDb
    data_validation.py     Q3 et Q19 : contrôles qualité
    preprocessing.py       nettoyage <br /> et gestion des négations
    spacy_processor.py     Partie B (spaCy)
    nltk_processor.py      Partie C (NLTK)
    feature_engineering.py Partie D (colonnes Excel) + texte des 4 modèles (E)
    model_training.py      Partie E : entraînement des modèles
    model_evaluation.py    Partie E : métriques
    visualization.py       graphiques
"""
