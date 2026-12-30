"""Constructeur unifié des 6 architectures récurrentes (RNN, LSTM, GRU et variantes bidirectionnelles)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    GRU,
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    Input,
    SimpleRNN,
)
from tensorflow.keras.metrics import SparseTopKCategoricalAccuracy
from tensorflow.keras.optimizers import Adam

ARCHITECTURES: list[str] = [
    "SimpleRNN",
    "Bidirectional_SimpleRNN",
    "LSTM",
    "Bidirectional_LSTM",
    "GRU",
    "Bidirectional_GRU",
]


def build_recurrent_model(
    arch_name: str,
    vocab_size: int,
    max_len: int,
    task_type: str,
    num_classes: int = 2,
    embedding_dim: int = 64,
    rnn_units: int = 64,
    dropout_rate: float = 0.2,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Construit et compile l'une des 6 architectures récurrentes comparables.

    Paramètres
    ----------
    arch_name : str
        Nom de l'architecture parmi ARCHITECTURES.
    vocab_size : int
        Taille du vocabulaire (+1 pour le token de padding 0).
    max_len : int
        Longueur de la séquence d'entrée X.
    task_type : str
        'sentiment' ou 'autocompletion'.
    num_classes : int
        Nombre de classes (utilisé pour task_type == 'sentiment').
    embedding_dim : int
        Dimension de la couche Embedding.
    rnn_units : int
        Nombre de neurones récurrents.
    dropout_rate : float
        Taux de Dropout avant la couche de sortie.
    learning_rate : float
        Pas d'apprentissage pour Adam.
    """
    if arch_name not in ARCHITECTURES:
        raise ValueError(
            f"Architecture inconnue '{arch_name}'. Choix valides : {ARCHITECTURES}"
        )
    if task_type not in {"sentiment", "autocompletion"}:
        raise ValueError("task_type doit être 'sentiment' ou 'autocompletion'.")

    recurrent_map = {
        "SimpleRNN": lambda: SimpleRNN(rnn_units),
        "Bidirectional_SimpleRNN": lambda: Bidirectional(SimpleRNN(rnn_units)),
        "LSTM": lambda: LSTM(rnn_units),
        "Bidirectional_LSTM": lambda: Bidirectional(LSTM(rnn_units)),
        "GRU": lambda: GRU(rnn_units),
        "Bidirectional_GRU": lambda: Bidirectional(GRU(rnn_units)),
    }

    model = Sequential(name=arch_name)
    model.add(Input(shape=(max_len,)))
    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            name="embedding",
        )
    )
    model.add(recurrent_map[arch_name]())
    model.add(Dropout(dropout_rate, name="dropout"))

    if task_type == "sentiment":
        if num_classes == 2:
            model.add(Dense(1, activation="sigmoid", name="output"))
            loss = "binary_crossentropy"
            metrics = ["accuracy"]
        else:
            model.add(Dense(num_classes, activation="softmax", name="output"))
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]
    else:
        model.add(Dense(vocab_size, activation="softmax", name="output"))
        loss = "sparse_categorical_crossentropy"
        metrics = [
            "accuracy",
            SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
        ]

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=metrics,
    )
    return model
