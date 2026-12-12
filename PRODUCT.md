# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: a jury / professor evaluating an applied NLP school project (TP) during a live oral defense. Saad drives the app on a laptop, usually mirrored to a classroom projector, and has about five minutes to show that the pipeline works end to end. The jury watches rather than clicks; they must understand each screen at a glance from a few metres away.

Secondary (confirmed as "jury first"): anyone opening the public deployment from the GitHub README later.

## Product Purpose

Sentiment AI (repo "From Movie Reviews to Sentiment Insights") demonstrates a complete NLP pipeline on real IMDb reviews: linguistic analysis with spaCy and NLTK, an Excel dataset of 7,000 analysed reviews, four Multinomial Naive Bayes models trained on four preprocessing variants, and live prediction. Success = the jury sees, in a few minutes, that the student understands each step (data → linguistics → features → model → evaluation) and that the predictions are real, honest and explainable.

## Positioning

Not a commercial sentiment API: an explainable teaching instrument. Its distinct mechanism is the side-by-side comparison of four preprocessing strategies on the same data, plus transparent linguistics (tokens, lemmas, stems, entities, dependency tree) for any review.

## Operating Context

- Live oral demo, laptop + projector, French-speaking jury.
- Deployed on Streamlit Community Cloud (https://sentiment-imd.streamlit.app/), built with Streamlit 1.68 (styling only through injected CSS / HTML, native widgets).
- Code must stay beginner-level Python with French comments (the student must be able to explain every line).

## Capabilities and Constraints

- Five pages: Dashboard, Sentiment Analyzer, NLP Explorer, Model Performance, Dataset Explorer.
- Interface language: French (the reviews themselves stay in English; the models only understand English).
- Real results only: best model "Texte original" accuracy 0.8335, F1 0.8252; four models within 1.7 F1 points; McNemar p ≈ 0.61 between the top two (no significant difference). Naive Bayes probabilities are often extreme and must be presented as a score, not a certainty.
- The app must never show fake results when models or data are missing.

## Evidence on Hand

- data/processed/imdb_nlp_analysis.xlsx (7,000 reviews, 19 columns), outputs/metrics/*.json|csv, reports/figures/*.png, models/*/model.joblib.
- No testimonials, users or external benchmarks exist; none may be invented.

## Product Principles

1. Explain before impressing: every number on screen says what it means.
2. Honesty over polish: small gaps between models are stated as non-significant; limits (sarcasm, extreme probabilities) are shown.
3. Readable from the back of the room: hierarchy and contrast hold on a projector.
4. The student stays in control: simple code, no magic.
