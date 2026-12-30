"""Fonctions d'évaluation, visualisation et génération de texte (Top-5 Softmax)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow.keras.preprocessing.sequence import pad_sequences


def evaluate_sentiment_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Calcule les métriques complètes sur le jeu de test pour l'analyse de sentiments."""
    y_prob = model.predict(X_test, verbose=0)
    if num_classes == 2:
        y_pred = (y_prob.ravel() >= 0.5).astype(int)
    else:
        y_pred = np.argmax(y_prob, axis=1)

    avg = "binary" if num_classes == 2 else "macro"
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=avg, zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0
        ),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def evaluate_autocompletion_history(history: Dict[str, list]) -> Dict[str, float]:
    """Extrait les métriques finales et la perplexité depuis l'historique Keras."""
    losses = history.get("loss", [])
    accs = history.get("accuracy", [])
    top5s = history.get("top5_accuracy", [])
    best_idx = int(np.argmin(losses)) if losses else 0
    best_loss = float(losses[best_idx]) if losses else float("nan")
    final_loss = float(losses[-1]) if losses else float("nan")
    return {
        "best_loss": best_loss,
        "final_loss": final_loss,
        "perplexity": float(np.exp(min(best_loss, 20.0))) if losses else float("nan"),
        "top1_accuracy": float(accs[best_idx]) if accs else float("nan"),
        "top5_accuracy": float(top5s[best_idx]) if top5s else float("nan"),
    }


def plot_training_curves(
    histories: Dict[str, Dict[str, list]],
    title_prefix: str = "",
    has_val: bool = True,
) -> plt.Figure:
    """Trace les courbes Loss et Accuracy superposées pour les 6 modèles."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    loss_key = "val_loss" if has_val else "loss"
    acc_key = "val_accuracy" if has_val else "accuracy"

    for name, hist in histories.items():
        if loss_key in hist:
            axes[0].plot(hist[loss_key], label=name, linewidth=1.8)
        if acc_key in hist:
            axes[1].plot(hist[acc_key], label=name, linewidth=1.8)

    axes[0].set_title(f"{title_prefix} — {loss_key}")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title(f"{title_prefix} — {acc_key}")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Matrice de confusion",
) -> plt.Figure:
    """Affiche une matrice de confusion lisible avec Seaborn."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def predict_next_words(
    model,
    tokenizer,
    seed_text: str,
    max_seq_len: int,
    clean_fn: Optional[Callable[[str], str]] = None,
    top_k: int = 5,
    exclude_tokens: Tuple[str, ...] = ("<OOV>", ""),
) -> Tuple[List[Tuple[str, float]], np.ndarray]:
    """Prédit les top-k mots suivants avec leurs probabilités Softmax exactes."""
    processed = clean_fn(seed_text) if clean_fn is not None else seed_text.lower().strip()
    token_list = tokenizer.texts_to_sequences([processed])[0]
    padded = pad_sequences(
        [token_list],
        maxlen=max_seq_len - 1,
        padding="pre",
        truncating="pre",
    )
    probs = model.predict(padded, verbose=0)[0]

    index_word = getattr(tokenizer, "index_word", {})
    sorted_indices = np.argsort(probs)[::-1]
    top_candidates: List[Tuple[str, float]] = []
    for idx in sorted_indices:
        if int(idx) == 0:
            continue
        word = index_word.get(int(idx), "")
        if word in exclude_tokens:
            continue
        top_candidates.append((word, float(probs[int(idx)])))
        if len(top_candidates) >= top_k:
            break

    return top_candidates, probs


def generate_text(
    model,
    tokenizer,
    seed_text: str,
    max_seq_len: int,
    num_words_to_generate: int = 8,
    clean_fn: Optional[Callable[[str], str]] = None,
    strategy: str = "greedy",
    temperature: float = 0.7,
    top_k: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[str, List[Dict[str, object]]]:
    """Génère itérativement N mots et retourne le texte complet + l'historique pas-à-pas.

    strategy : 'greedy' (Top-1) ou 'sampling' (échantillonnage pondéré Top-k avec température).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    current_text = seed_text.strip()
    steps: List[Dict[str, object]] = []

    for step_idx in range(1, num_words_to_generate + 1):
        candidates, _ = predict_next_words(
            model=model,
            tokenizer=tokenizer,
            seed_text=current_text,
            max_seq_len=max_seq_len,
            clean_fn=clean_fn,
            top_k=max(top_k, 5),
        )
        if not candidates:
            break

        if strategy == "sampling" and len(candidates) > 1:
            words_k = [w for w, _ in candidates[:top_k]]
            probs_k = np.array([max(p, 1e-12) for _, p in candidates[:top_k]], dtype=np.float64)
            scaled = np.log(probs_k) / max(temperature, 1e-3)
            exp_p = np.exp(scaled - np.max(scaled))
            sample_probs = exp_p / np.sum(exp_p)
            chosen_word = str(rng.choice(words_k, p=sample_probs))
            chosen_prob = dict(candidates).get(chosen_word, float(probs_k[0]))
        else:
            chosen_word, chosen_prob = candidates[0]

        current_text = f"{current_text} {chosen_word}".strip()
        steps.append(
            {
                "step": step_idx,
                "chosen_word": chosen_word,
                "chosen_prob": float(chosen_prob),
                "top5": candidates[:5],
            }
        )

    return current_text, steps
