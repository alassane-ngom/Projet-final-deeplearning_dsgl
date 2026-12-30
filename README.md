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
| **`Bidirectional_LSTM`** *(retenu)* | **74,78 %** | **74,71 %** | 6 | 706 177 |
| `GRU` | 74,29 % | 74,11 % | 7 | 665 025 |
| `LSTM` | 74,18 % | 74,18 % | 6 | 673 089 |
| `Bidirectional_GRU` | 73,25 % | 72,86 % | 6 | 690 049 |
| `Bidirectional_SimpleRNN` | 65,67 % | 65,64 % | 6 | 656 641 |
| `SimpleRNN` | 63,51 % | 63,37 % | 6 | 648 321 |

### 2. Autocomplétion en français

| Architecture | Best Loss | Perplexité | Top-1 | Top-5 | Paramètres |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Bidirectional_GRU`** *(retenu)* | **0,5475** | **1,73** | **86,10 %** | **96,36 %** | 339 420 |
| `Bidirectional_SimpleRNN` | 0,7428 | 2,10 | 81,13 % | 94,86 % | 306 012 |
| `Bidirectional_LSTM` | 1,0011 | 2,72 | 74,96 % | 92,03 % | 355 548 |
| `SimpleRNN` | 1,7455 | 5,73 | 59,43 % | 83,02 % | 201 756 |
| `LSTM` | 2,0525 | 7,79 | 52,10 % | 78,04 % | 226 524 |
| `GRU` | 5,1176 | 166,94 | 21,86 % | 35,06 % | 218 460 |

### 3. Autocomplétion en wolof

| Architecture | Best Loss | Perplexité | Top-1 | Top-5 | Paramètres |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Bidirectional_SimpleRNN`** *(retenu)* | **0,5720** | **1,77** | **86,86 %** | **96,51 %** | 306 012 |
| `Bidirectional_GRU` | 0,6360 | 1,89 | 85,15 % | 96,57 % | 339 420 |
| `Bidirectional_LSTM` | 1,2142 | 3,37 | 70,85 % | 90,25 % | 355 548 |
| `SimpleRNN` | 1,6331 | 5,12 | 62,40 % | 85,30 % | 201 756 |
| `LSTM` | 2,3783 | 10,79 | 48,31 % | 73,35 % | 226 524 |
| `GRU` | 2,6865 | 14,68 | 44,65 % | 68,51 % | 218 460 |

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
