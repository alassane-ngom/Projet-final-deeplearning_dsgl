"""Script reproductible d'entraînement du modèle d'autocomplétion Anglais (next_word_predictor.txt)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluate_autocompletion_history
from src.models import build_recurrent_model
from src.preprocessing import clean_english_autocompletion
from src.sequence_builder import prepare_autocompletion_sequences


def main() -> None:
    data_path = PROJECT_ROOT / "data" / "raw" / "next_word_predictor.txt"
    raw_text = data_path.read_text(encoding="utf-8")
    cleaned = clean_english_autocompletion(raw_text)

    X, y, tokenizer, max_seq_len, vocab_size, sentences = prepare_autocompletion_sequences(
        cleaned_text=cleaned,
        num_words=1500,
        max_seq_len=12,
    )
    print(f"[EN] Sentences: {len(sentences)} | X: {X.shape} | vocab_size: {vocab_size}")

    best_arch = "Bidirectional_LSTM"
    model = build_recurrent_model(
        arch_name=best_arch,
        vocab_size=vocab_size,
        max_len=X.shape[1],
        task_type="autocompletion",
        embedding_dim=64,
        rnn_units=64,
        dropout_rate=0.2,
        learning_rate=2e-3,
    )
    callbacks = [
        EarlyStopping(monitor="loss", patience=5, min_delta=0.05, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="loss", factor=0.5, patience=4, min_lr=1e-4, verbose=0),
    ]
    t0 = time.perf_counter()
    hist = model.fit(X, y, epochs=180, batch_size=512, callbacks=callbacks, verbose=0)
    elapsed = time.perf_counter() - t0
    stats = evaluate_autocompletion_history(hist.history)

    out_dir = PROJECT_ROOT / "artifacts" / "autocompletion_en"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "best_model.keras"
    model.save(model_path)
    (out_dir / "tokenizer.json").write_text(tokenizer.to_json(), encoding="utf-8")

    pd.DataFrame(
        [
            {
                "architecture": best_arch,
                **stats,
                "epochs_run": len(hist.history["loss"]),
                "train_time_sec": round(elapsed, 2),
                "params": model.count_params(),
            }
        ]
    ).to_csv(out_dir / "metrics.csv", index=False, encoding="utf-8")

    config = {
        "task": "autocompletion_en",
        "language": "Anglais",
        "best_architecture": best_arch,
        "vocab_size": int(vocab_size),
        "max_seq_len": int(max_seq_len),
        "embedding_dim": 64,
        "rnn_units": 64,
        "best_loss": float(stats["best_loss"]),
        "perplexity": float(stats["perplexity"]),
        "top1_accuracy": float(stats["top1_accuracy"]),
        "top5_accuracy": float(stats["top5_accuracy"]),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
    }
    (out_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[EN] Artefacts sauvegardés :", config)


if __name__ == "__main__":
    main()
