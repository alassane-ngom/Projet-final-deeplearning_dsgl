"""Tokenisation, padding et construction de séquences (X, y) sans fuite de données."""

from __future__ import annotations

import re
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


def prepare_sentiment_sequences(
    texts: Sequence[str],
    labels: Sequence[int],
    test_size: float = 0.2,
    random_state: int = 42,
    max_len: Optional[int] = None,
    num_words: Optional[int] = None,
    oov_token: str = "<OOV>",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tokenizer, int, int]:
    """Prépare les tenseurs d'entraînement et de test pour l'analyse de sentiments.

    Garantit zéro fuite de données :
    1. Découpage stratifié Train/Test effectué AVANT toute tokenisation.
    2. Tokenizer ajusté (fit_on_texts) UNIQUEMENT sur X_train.
    3. max_len calculé uniquement à partir des longueurs de X_train (95e percentile).
    """
    texts_arr = np.asarray(list(texts), dtype=object)
    labels_arr = np.asarray(list(labels))

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        texts_arr,
        labels_arr,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_arr,
    )

    tokenizer = Tokenizer(num_words=num_words, oov_token=oov_token)
    tokenizer.fit_on_texts(X_train_raw.tolist())

    train_seqs = tokenizer.texts_to_sequences(X_train_raw.tolist())
    test_seqs = tokenizer.texts_to_sequences(X_test_raw.tolist())

    if max_len is None:
        lengths = [len(s) for s in train_seqs]
        p95 = int(np.percentile(lengths, 95)) if lengths else 20
        max_len = max(10, min(p95, 100))

    X_train_pad = pad_sequences(
        train_seqs, maxlen=max_len, padding="post", truncating="post"
    )
    X_test_pad = pad_sequences(
        test_seqs, maxlen=max_len, padding="post", truncating="post"
    )

    full_vocab = len(tokenizer.word_index) + 1
    vocab_size = min(num_words, full_vocab) if num_words is not None else full_vocab

    return X_train_pad, X_test_pad, y_train, y_test, tokenizer, max_len, vocab_size


def split_sentences_for_autocompletion(cleaned_text: str) -> list[str]:
    """Découpe un corpus nettoyé en phrases selon les sauts de ligne et ponctuations de fin."""
    raw_sentences = re.split(r"[\n.!?]+", cleaned_text)
    sentences: list[str] = []
    for sent in raw_sentences:
        # Retirer la ponctuation résiduelle isolée tout en gardant les apostrophes internes
        s = re.sub(r"\s+", " ", sent).strip(" \t\r\n-'")
        if len(s.split()) >= 2:
            sentences.append(s)
    return sentences


def prepare_autocompletion_sequences(
    cleaned_text: str,
    num_words: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    oov_token: str = "<OOV>",
) -> Tuple[np.ndarray, np.ndarray, Tokenizer, int, int, list[str]]:
    """Construit les paires (X, y) pour l'autocomplétion sur 100 % du corpus.

    Garantit zéro fuite de données avant toute couche Bidirectional :
    Pour chaque phrase [w_1, ..., w_k], chaque paire (X, y) isole strictement
    X = [w_1, ..., w_i] (contexte passé) et y = w_{i+1} (mot cible suivant).
    Le padding est appliqué en mode 'pre' pour aligner le contexte récent juste avant y.
    """
    sentences = split_sentences_for_autocompletion(cleaned_text)
    if not sentences:
        raise ValueError("Le corpus nettoyé ne contient aucune phrase exploitable (>= 2 mots).")

    tokenizer = Tokenizer(
        num_words=num_words,
        oov_token=oov_token,
        filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
    )
    tokenizer.fit_on_texts(sentences)

    full_vocab = len(tokenizer.word_index) + 1
    vocab_size = min(num_words, full_vocab) if num_words is not None else full_vocab

    input_sequences: list[list[int]] = []
    token_lists = tokenizer.texts_to_sequences(sentences)
    for token_list in token_lists:
        for i in range(1, len(token_list)):
            n_gram_seq = token_list[: i + 1]
            input_sequences.append(n_gram_seq)

    if not input_sequences:
        raise ValueError("Aucune séquence n-gramme générée à partir du corpus.")

    if max_seq_len is None:
        lengths = [len(seq) for seq in input_sequences]
        p95 = int(np.percentile(lengths, 95))
        # Plafonner pour éviter un padding excessif sur de rares phrases très longues
        max_seq_len = max(5, min(p95, 35))

    padded = pad_sequences(
        input_sequences,
        maxlen=max_seq_len,
        padding="pre",
        truncating="pre",
    )

    X = padded[:, :-1]
    y = padded[:, -1]
    return X, y, tokenizer, max_seq_len, vocab_size, sentences
