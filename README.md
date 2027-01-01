# Projet Deep Learning et NLP — Master 1 DSGL (UADB)

Ce projet porte sur l'entraînement, la comparaison et le déploiement de six architectures de réseaux de neurones récurrents (`SimpleRNN`, `Bidirectional SimpleRNN`, `LSTM`, `Bidirectional LSTM`, `GRU`, `Bidirectional GRU`) sur deux tâches de traitement automatique du langage naturel :

1. **Analyse de sentiments en français** à partir de tweets (`french_tweets_data.csv`).
2. **Autocomplétion multilingue** (prédiction du mot suivant) en **français** et en **wolof** (`galsenai/french-wolof-translation`), ainsi qu'un modèle complémentaire en anglais (`next_word_predictor.txt`).

---

## Organisation du dépôt

```text
Projet_final_DL/
├── data/
│   └── raw/                          # Jeux de données bruts
├── notebooks/
│   ├── 01_sentiment_analysis_fr.ipynb
│   ├── 02_autocompletion_fr.ipynb
│   └── 03_autocompletion_wolof.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py              # Nettoyage des corpus (français, wolof, anglais)
│   ├── sequence_builder.py           # Tokenisation, padding et construction des séquences (X, y)
│   ├── models.py                     # Construction des 6 architectures récurrentes
│   ├── evaluation.py                 # Métriques, courbes d'apprentissage et génération de texte
│   └── train_english_autocompletion.py
├── artifacts/
│   ├── sentiment_fr/                 # Modèle, tokenizer, config et métriques (sentiments FR)
│   ├── autocompletion_fr/            # Modèle, tokenizer, config et métriques (autocomplétion FR)
│   ├── autocompletion_wolof/         # Modèle, tokenizer, config et métriques (autocomplétion Wolof)
│   └── autocompletion_en/            # Modèle, tokenizer, config et métriques (autocomplétion EN)
├── app/
│   ├── streamlit_app.py              # Application web Streamlit
│   └── style.css                     # Feuille de style de l'interface
├── tests/
│   └── test_pipeline.py              # Tests unitaires et d'intégration (pytest)
├── requirements.txt
└── README.md
```

---

## Méthodologie et prétraitement

- **Analyse de sentiments (Français) :**
  - Jeu de données `french_tweets_data.csv` (23 784 tweets, 2 classes équilibrées : Négatif / Positif).
  - Découpage stratifié 80 % / 20 % effectué avant la tokenisation ; le `Tokenizer` est ajusté uniquement sur le jeu d'entraînement afin d'éviter toute fuite de données.
  - Suppression des URLs, mentions et du symbole `#` tout en conservant les accents français et les termes de négation (`n'`, `ne`, `pas`, `jamais`, `aucun`, `rien`, `plus`).

- **Autocomplétion (Français et Wolof) :**
  - Corpus issu de `galsenai/french-wolof-translation` (sous-corpus FLORES).
  - Conservation des sauts de ligne et de la ponctuation de fin de phrase (`.`, `!`, `?`) pour délimiter les phrases ; préservation des diacritiques wolofs (`é, ë, à, ñ, ŋ, ó`) et des consonnes géminées.
  - Construction des paires séquentielles $X = [w_1, \dots, w_t]$ et $y = w_{t+1}$ avant tout passage dans les couches récurrentes, avec entraînement sur l'ensemble du corpus retenu.

---

## Résultats comparatifs

### 1. Analyse de sentiments en français

| Architecture | Accuracy | F1-macro | Époques | Paramètres |
| :--- | :---: | :---: | :---: | :---: |
| **`Bidirectional_LSTM`** *(retenu)* | **74,54 %** | **74,53 %** | 6 | 706 177 |
| `LSTM` | 73,61 % | 73,60 % | 6 | 673 089 |
| `GRU` | 73,80 % | 73,55 % | 7 | 665 025 |
| `Bidirectional_GRU` | 73,19 % | 72,88 % | 6 | 690 049 |
| `SimpleRNN` | 71,26 % | 71,26 % | 6 | 648 321 |
| `Bidirectional_SimpleRNN` | 69,29 % | 69,07 % | 6 | 656 641 |

### 2. Autocomplétion en français

| Architecture | Best Loss | Perplexité | Top-1 | Top-5 | Paramètres |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Bidirectional_GRU`** *(retenu)* | **0,6923** | **2,00** | **82,86 %** | **95,47 %** | 339 420 |
| `Bidirectional_SimpleRNN` | 0,7337 | 2,08 | 82,06 % | 94,91 % | 306 012 |
| `Bidirectional_LSTM` | 1,1006 | 3,01 | 72,43 % | 91,17 % | 355 548 |
| `SimpleRNN` | 1,7212 | 5,59 | 59,84 % | 83,16 % | 201 756 |
| `LSTM` | 2,0615 | 7,86 | 52,40 % | 77,30 % | 226 524 |
| `GRU` | 2,1674 | 8,74 | 50,93 % | 74,80 % | 218 460 |

### 3. Autocomplétion en wolof

| Architecture | Best Loss | Perplexité | Top-1 | Top-5 | Paramètres |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Bidirectional_SimpleRNN`** *(retenu)* | **0,6035** | **1,83** | **86,30 %** | **96,57 %** | 306 012 |
| `Bidirectional_GRU` | 0,6942 | 2,00 | 83,32 % | 95,84 % | 339 420 |
| `Bidirectional_LSTM` | 1,2123 | 3,36 | 71,11 % | 90,63 % | 355 548 |
| `SimpleRNN` | 1,4029 | 4,07 | 67,53 % | 88,08 % | 201 756 |
| `LSTM` | 2,3644 | 10,64 | 48,15 % | 72,81 % | 226 524 |
| `GRU` | 2,4873 | 12,03 | 46,66 % | 70,91 % | 218 460 |

---

## Utilisation

### Installation des dépendances

```bash
pip install -r requirements.txt
```

### Exécution des tests

```bash
pytest -v tests/test_pipeline.py
```

### Lancement de l'application Streamlit

```bash
streamlit run app/streamlit_app.py
```
