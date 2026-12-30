"""Suite de tests unitaires et d'intégration pour le pipeline Deep Learning & NLP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import generate_text, predict_next_words
from src.preprocessing import (
    clean_english_autocompletion,
    clean_french_autocompletion,
    clean_french_sentiment,
    clean_wolof_autocompletion,
)
from src.sequence_builder import (
    prepare_autocompletion_sequences,
    prepare_sentiment_sequences,
)


def test_clean_french_sentiment_preserves_accents_and_negations() -> None:
    raw = "Je n’ai PAS du tout aimé ce café @user #Déçu https://example.com"
    cleaned = clean_french_sentiment(raw)
    assert "é" in cleaned
    assert "ç" in cleaned
    assert "n'ai" in cleaned
    assert "pas" in cleaned
    assert "@user" not in cleaned
    assert "https://" not in cleaned
    assert "déçu" in cleaned
    assert "#" not in cleaned


def test_clean_french_autocompletion_preserves_newlines_and_periods() -> None:
    texts = ["Bonjour tout le monde. Comment allez-vous ?", "Il fait beau aujourd'hui.\nÀ demain !"]
    cleaned = clean_french_autocompletion(texts)
    assert "\n" in cleaned
    assert "." in cleaned
    assert "?" in cleaned
    assert "!" in cleaned


def test_clean_wolof_autocompletion_selects_wolof_column_and_preserves_diacritics() -> None:
    df = pd.DataFrame(
        {
            "french": ["Bonjour les amis."],
            "wolof": ["Nanga def sama xarit yi. Ñu ngi ci jàmm ak ŋaay."],
        }
    )
    cleaned = clean_wolof_autocompletion(df)
    assert "bonjour" not in cleaned
    assert "ñu" in cleaned
    assert "jàmm" in cleaned
    assert "ŋaay" in cleaned
    assert "." in cleaned


def test_sentiment_sequence_builder_no_leakage_and_shapes() -> None:
    texts = [
        "j'aime beaucoup ce film",
        "ce film est génial",
        "super expérience aujourd'hui",
        "très bon produit",
        "je déteste ce service",
        "nul et décevant",
        "horrible expérience",
        "je ne recommande pas",
        "vraiment mauvais",
        "catastrophe totale",
    ]
    labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    X_tr, X_te, y_tr, y_te, tok, max_len, vocab_size = prepare_sentiment_sequences(
        texts, labels, test_size=0.2, random_state=42
    )
    assert X_tr.shape == (8, max_len)
    assert X_te.shape == (2, max_len)
    assert len(y_tr) == 8 and len(y_te) == 2
    assert vocab_size == len(tok.word_index) + 1


def test_autocompletion_sequence_builder_no_future_leakage() -> None:
    corpus = "le chat dort sur le tapis.\nle chien court dans le jardin."
    X, y, tok, max_seq_len, vocab_size, sentences = prepare_autocompletion_sequences(corpus)
    assert len(sentences) == 2
    assert X.ndim == 2
    assert y.ndim == 1
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] == max_seq_len - 1
    assert vocab_size == len(tok.word_index) + 1
    # Vérifie que la première séquence de la première phrase a bien [w1] -> w2
    w1 = tok.word_index["le"]
    w2 = tok.word_index["chat"]
    assert X[0, -1] == w1
    assert y[0] == w2


@pytest.mark.parametrize(
    "task_dir",
    ["sentiment_fr", "autocompletion_fr", "autocompletion_wolof"],
)
def test_saved_artifacts_load_and_predict(task_dir: str) -> None:
    base = PROJECT_ROOT / "artifacts" / task_dir
    assert (base / "best_model.keras").exists(), f"Manquant : {base / 'best_model.keras'}"
    assert (base / "tokenizer.json").exists(), f"Manquant : {base / 'tokenizer.json'}"
    assert (base / "config.json").exists(), f"Manquant : {base / 'config.json'}"
    assert (base / "metrics.csv").exists(), f"Manquant : {base / 'metrics.csv'}"

    model = tf.keras.models.load_model(base / "best_model.keras")
    tok = tokenizer_from_json((base / "tokenizer.json").read_text(encoding="utf-8"))
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))

    if task_dir == "sentiment_fr":
        cleaned = clean_french_sentiment("Ce film n'est pas mauvais, je l'ai bien aimé.")
        seq = tok.texts_to_sequences([cleaned])
        pad = pad_sequences(seq, maxlen=int(cfg["max_len"]), padding="post", truncating="post")
        prob = float(model.predict(pad, verbose=0)[0][0])
        assert 0.0 <= prob <= 1.0
    else:
        clean_fn = (
            clean_french_autocompletion
            if task_dir == "autocompletion_fr"
            else clean_wolof_autocompletion
        )
        seed = "le gouvernement" if task_dir == "autocompletion_fr" else "ci biir"
        max_seq_len = int(cfg["max_seq_len"])

        top5, probs = predict_next_words(model, tok, seed, max_seq_len, clean_fn=clean_fn, top_k=5)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-4)
        assert len(top5) == 5

        for n_words in (5, 10, 15):
            gen_text, steps = generate_text(
                model,
                tok,
                seed,
                max_seq_len,
                num_words_to_generate=n_words,
                clean_fn=clean_fn,
                strategy="greedy",
            )
            assert len(steps) == n_words
            assert len(gen_text.split()) >= len(seed.split()) + n_words


def test_streamlit_app_imports_cleanly() -> None:
    import app.streamlit_app as app_module

    assert callable(app_module.main)
    assert callable(app_module.load_task_artifacts)
