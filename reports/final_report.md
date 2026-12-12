# From Movie Reviews to Sentiment Insights

*Rapport final — projet NLP appliqué avec spaCy, NLTK, Excel et Multinomial Naive Bayes*

## 1. Problème

Une plateforme de films reçoit des milliers d'avis. L'objectif est d'extraire automatiquement des informations linguistiques
de ces avis, de les organiser dans un fichier Excel et de prédire si un avis est **POSITIVE** ou **NEGATIVE**.

## 2. Dataset

- **IMDb Large Movie Review Dataset (aclImdb)**, Stanford, uniquement les dossiers étiquetés `train/pos`, `train/neg`, `test/pos`, `test/neg`.
- Échantillon tiré avec la graine **42** : **5 000 avis train** (2 500 / 2 500) et **2 000 avis test** (1 000 / 1 000). Splits officiels jamais mélangés.
- Contrôle qualité (Q3) : **0 avis vide**, **0 label manquant**, **1 texte en double** dans le train et **2** dans le test (doublons du dataset officiel, labels cohérents),
  **5 textes** présents à la fois dans le train et le test. **Rien n'a été supprimé** : l'impact est négligeable (≈ 0,25 % du test) et l'on respecte l'échantillon tiré.
- Longueur moyenne : ≈ 240 mots par avis ; les avis positifs du train sont légèrement plus longs (1 375 contre 1 333 caractères en moyenne).
- Les balises `<br />` restent dans `review_text` ; elles sont remplacées par un espace seulement dans la copie envoyée à spaCy/NLTK.

## 3. Pipeline spaCy (`en_core_web_sm`, Q4–Q11)

Inspection détaillée de 6 avis courts (3 positifs, 3 négatifs), traités avec `nlp.pipe`.

- **Tokenization :** `didn't` → `did` + `n't` ; chaque signe de ponctuation est un token (`is_punct`) ; `3/10` et `5.0` sont des tokens numériques (`like_num`).
- **Phrases :** l'avis `train_neg_02122` contient 8 phrases qui alternent éloges (*« The animation is well done »*) et critiques
  (*« it feels very manipulative »*) : la segmentation montre une opinion mitigée. Limite : sans point, spaCy ne coupe pas (*« …B-Movie Events that… »*).
- **POS :** les 5 adjectifs les plus fréquents de l'échantillon (*bad, alien, few, good, most*) n'apparaissent que 2 fois chacun : l'échantillon est trop petit pour conclure.
- **Lemmes :** `were → be`, `movies → movie`, `worst → bad`, `saw → see`.
- **Entités :** `ORG`, `PERSON` et `DATE` dominent ; le petit modèle se trompe sur ce texte informel (*Stupid* → `ORG`, *Burgess Meredith* → `ORG`/`LOC`).
  Sur 100 avis traités par la fonction `analyze_review` (Q11), 1 avis n'a aucune entité.
- **Stopwords :** la liste spaCy contient `not`, `no`, `never`, `n't`, mais aussi `very`, `too`, `but`. Les supprimer tous transformerait
  *« not good »* en *« good »* : **les négations sont toujours conservées**.

**displaCy (Q10)**

![Arbre de dépendances](screenshots/displacy_dependency.png)

*Dépendances de « This is a simple tale but it feels very manipulative. » : `but` (`cc`) coordonne (`conj`) une description neutre et
un jugement négatif ; `manipulative` est le complément (`acomp`) de `feels`, modifié par `very` (`advmod`).*

![Entités nommées](screenshots/displacy_entities.png)

*Entités de l'avis `train_neg_00030` : acteurs correctement reconnus (`PERSON`), mais erreurs visibles (Stupid → `ORG`, Burgess Meredith → `LOC`).*

## 4. Pipeline NLTK et comparaison (Q12–Q17)

Mêmes 6 avis. Observations réelles :

| Tâche | Exemple observé | NLTK | spaCy | Choix |
|---|---|---|---|---|
| Tokenization | `sci-fi`, guillemets | `sci-fi` ; `` `` `` / `''` | `sci` `-` `fi` ; `"` | spaCy (cohérent avec POS, lemmes, NER) |
| Phrases | avis sans ponctuation `train_pos_02428` | 1 phrase | 5 phrases | spaCy (utilise la syntaxe) |
| POS | `is` / `feels` | `VBZ` / `VBZ` | `AUX` / `VERB` + `tag_` Penn | spaCy (deux niveaux) ; tags Penn identiques à 94 % |
| Lemmatisation | `decided`, `was`, `saw` | sans POS : `decided`, `wa` ; avec POS : `decide`, `be`, `saw` | `decide`, `be`, `see` | spaCy (accord WordNet+POS/spaCy : 95 %, contre 85 % sans POS) |
| Stemming | `movies`, `really` | `movi`, `realli` (pas de vrais mots) | — | NLTK (seule option) |
| Stopwords | `never`, `n't` | absents (198 mots) | présents (326 mots) | spaCy + négations conservées |

## 5. Dataset Excel (Q18–Q21)

- **7 000 lignes** (une par avis), 18 colonnes obligatoires + `stopword_filtered_text` (texte de l'expérience 4). Fichier `data/processed/imdb_nlp_analysis.xlsx`,
  **deux feuilles `train` (5 000) et `test` (2 000)**.
- Validation (Q19) : 0 valeur manquante, 7 000 `review_id` uniques, classes équilibrées, `review_text` identique au texte original.
  89 avis du train n'ont aucune entité (`entity_texts` vide, ce qui est normal).
- Export / rechargement (Q20) : même nombre de lignes, mêmes colonnes, mêmes labels. **Seule exception documentée :** l'avis `train_pos_01757`
  commence par 4 caractères de contrôle `` qu'Excel refuse ; ils sont retirés uniquement dans le fichier Excel.
- Analyse (Q21), moyennes sur le train :

| Sentiment | token_count | sentence_count | adjective_count |
|---|---|---|---|
| NEGATIVE | 274,9 | 13,4 | 20,5 |
| POSITIVE | 279,9 | 12,7 | 21,3 |

![Moyennes par sentiment](figures/mean_features_by_sentiment.png)

Les écarts sont minimes et les médianes presque identiques (≈ 205 tokens, 16 adjectifs, 7,5 % d'adjectifs) : la longueur ou le nombre d'adjectifs
ne permet pas de séparer les classes. Même un écart plus net ne serait qu'une **corrélation** : écrire plus d'adjectifs ne *rend* pas un avis positif ;
le style de l'auteur, le genre du film ou la longueur peuvent expliquer ces différences.

## 6. Classification (Q22–Q27)

- **Features (Q22) :** `CountVectorizer(lowercase=True, min_df=2, max_df=0.95, ngram_range=(1, 2))`, **ajusté sur les 5 000 avis train uniquement** ;
  le test passe seulement par `transform()`. Matrice document-terme train : 5 000 × 123 816, 0,23 % de cases non nulles.
- **Modèle :** `MultinomialNB(alpha=1.0)`, mêmes données et mêmes métriques pour les 4 expériences (precision / recall / F1 pour la classe POSITIVE).

| Prétraitement | Vocabulaire | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Original Text** (baseline) | 123 816 | **0.8335** | **0.8685** | 0.786 | **0.8252** |
| spaCy Lemmatization | 110 794 | 0.8305 | 0.8620 | **0.787** | 0.8228 |
| NLTK Stemming | 111 198 | 0.8265 | 0.8592 | 0.781 | 0.8182 |
| Stopword Filtering (négations gardées) | 65 350 | 0.8165 | 0.8474 | 0.772 | 0.8080 |

![Matrices de confusion](figures/confusion_matrices.png)

- **Meilleur F1 : texte original (0.8252)**, mais l'écart total n'est que de 1,7 point. Entre les deux meilleurs, le test de McNemar donne **p ≈ 0.61** :
  la différence n'est **pas significative**. On ne peut pas affirmer qu'une méthode est meilleure en général.
- **Stopwords (Q25) :** leur suppression **dégrade** légèrement les résultats (−1,7 point de F1), même en gardant `not/no/never/n't` :
  la liste spaCy enlève aussi `very`, `too`, `but`, `really`… et casse des bigrammes utiles.
- Les modèles ont une précision supérieure au rappel : ils manquent surtout des avis positifs (baseline : 214 faux négatifs contre 119 faux positifs).

**Erreurs (Q26)**, expliquées à partir des mots qui ont le plus pesé :

| Avis | Vrai → prédit | Raison plausible |
|---|---|---|
| `test_pos_00999` | POS → NEG | « I am not a big golf fan and I think it is **kinda boring** » parle du golf, pas du film ; ton familier (« Oh my god ») |
| `test_neg_00002` | NEG → POS | Résumé de l'intrigue ; noms (*Betty Grable*, *Fox*) associés à des avis positifs dans le train |
| `test_neg_00012` | NEG → POS | Sarcasme / question rhétorique : « What is so funny about… ? Absolutely nothing! » |
| `test_pos_00986` | POS → NEG | Comparaison : vocabulaire négatif visant *d'autres* films (« rotten kids movies », « bored out of my skull ») |
| `test_neg_00050` | NEG → POS | Opinion mixte : éloge des films précédents (« masterpiece », « iconic ») avant de critiquer la suite |
| `test_pos_00988` | POS → NEG | Avis nuancé et nostalgique (« pretty cheese », « wouldn't fit ») sans mots positifs explicites |

Un modèle « sac de mots » ne sait pas **à quoi se rapporte** un mot (négation, sarcasme, comparaison, résumé). Ses probabilités, souvent 0 ou 1, ne sont pas fiables.

## 7. Conclusion

- spaCy est retenu pour l'analyse linguistique (tokens, phrases, POS, lemmes, entités) ; NLTK sert pour le stemming et la comparaison.
- Le fichier Excel contient 7 000 avis entièrement traités et vérifiés.
- Un simple CountVectorizer + Multinomial Naive Bayes atteint **≈ 83 % d'accuracy** sur 2 000 avis de test jamais vus.
  **Recommandation : la baseline sur le texte original** (meilleur F1 ici, la plus simple), en sachant que la lemmatisation spaCy donne un résultat équivalent.
- Limites : sarcasme, opinions mixtes, comparaisons et négations à distance restent difficiles ; des modèles qui tiennent compte du contexte
  (régression logistique sur TF-IDF, ou modèles de type transformer) seraient la suite logique.
- Une application Streamlit (`streamlit run app/streamlit_app.py`) permet de tester un avis personnel avec les vrais modèles et de consulter les résultats.
