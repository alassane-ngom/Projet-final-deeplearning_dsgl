"""Interface Streamlit pour l'analyse de sentiments et l'autocomplétion multilingue."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pandas as pd
import streamlit as st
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

ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
STYLE_PATH = Path(__file__).resolve().parent / "style.css"

st.set_page_config(
    page_title="UADB — Master DSGL | Deep Learning NLP",
    layout="wide",
)


def inject_styles() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_task_artifacts(task_dir_name: str) -> Optional[Dict[str, Any]]:
    task_dir = ARTIFACTS_ROOT / task_dir_name
    model_path = task_dir / "best_model.keras"
    tok_path = task_dir / "tokenizer.json"
    cfg_path = task_dir / "config.json"

    if not (model_path.exists() and tok_path.exists() and cfg_path.exists()):
        return None

    model = tf.keras.models.load_model(model_path)
    tokenizer = tokenizer_from_json(tok_path.read_text(encoding="utf-8"))
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    metrics_df = None
    metrics_path = task_dir / "metrics.csv"
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)

    label_encoder = None
    le_path = task_dir / "label_encoder.json"
    if le_path.exists():
        label_encoder = json.loads(le_path.read_text(encoding="utf-8"))

    return {
        "model": model,
        "tokenizer": tokenizer,
        "config": config,
        "metrics_df": metrics_df,
        "label_encoder": label_encoder,
    }


def render_sidebar(
    sent_art: Optional[Dict[str, Any]],
    fr_art: Optional[Dict[str, Any]],
    wo_art: Optional[Dict[str, Any]],
    en_art: Optional[Dict[str, Any]],
) -> None:
    st.sidebar.markdown("### Modèles chargés")
    st.sidebar.caption("UADB — Master 1 DSGL")

    if sent_art:
        cfg = sent_art["config"]
        st.sidebar.markdown("**Sentiments (Français)**")
        st.sidebar.markdown(
            f"- Architecture : `{cfg['best_architecture']}`\n"
            f"- Vocabulaire : `{cfg['vocab_size']:,}` mots\n"
            f"- Accuracy : `{cfg['best_accuracy']*100:.2f} %`\n"
            f"- F1-macro : `{cfg['best_f1_macro']*100:.2f} %`"
        )

    for label, art in [
        ("Autocomplétion (Français)", fr_art),
        ("Autocomplétion (Wolof)", wo_art),
        ("Autocomplétion (Anglais)", en_art),
    ]:
        if art:
            cfg = art["config"]
            st.sidebar.markdown(f"**{label}**")
            st.sidebar.markdown(
                f"- Architecture : `{cfg['best_architecture']}`\n"
                f"- Vocabulaire : `{cfg['vocab_size']:,}` mots\n"
                f"- Perplexité : `{cfg['perplexity']:.2f}`\n"
                f"- Top-1 / Top-5 : `{cfg['top1_accuracy']*100:.1f} %` / `{cfg['top5_accuracy']*100:.1f} %`"
            )


def render_probability_rows(items: list[tuple[str, float]]) -> None:
    rows_html = []
    for label, prob in items:
        pct = max(0.0, min(100.0, prob * 100.0))
        safe_label = html.escape(label)
        rows_html.append(
            f"<div class='apple-prob-row'>"
            f"<div class='apple-prob-header'><span>{safe_label}</span>"
            f"<span class='apple-prob-pct'>{pct:.2f} %</span></div>"
            f"<div class='apple-prob-track'>"
            f"<div class='apple-prob-fill' style='width: {pct:.2f}%;'></div>"
            f"</div></div>"
        )
    st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_sentiment_tab(sent_art: Optional[Dict[str, Any]]) -> None:
    if not sent_art:
        st.error("Les artefacts d'analyse de sentiments (`artifacts/sentiment_fr/`) sont introuvables.")
        return

    cfg = sent_art["config"]
    model = sent_art["model"]
    tokenizer = sent_art["tokenizer"]
    max_len = int(cfg["max_len"])

    st.caption("Exemples rapides")
    col1, col2, col3 = st.columns(3)
    if col1.button("Exemple positif", width="stretch"):
        st.session_state["sentiment_input"] = "J'ai adoré ce voyage, l'accueil était chaleureux et magnifique !"
    if col2.button("Négatif avec négation", width="stretch"):
        st.session_state["sentiment_input"] = "Je ne recommande pas du tout ce service, rien n'a fonctionné."
    if col3.button("Négation positive", width="stretch"):
        st.session_state["sentiment_input"] = "Ce film n'est pas mauvais du tout, j'ai bien aimé la fin."

    user_text = st.text_area(
        "Phrase en français à analyser",
        key="sentiment_input",
        height=110,
        placeholder="Saisissez un avis ou un tweet en français...",
    )

    if st.button("Analyser le sentiment", type="primary"):
        cleaned = clean_french_sentiment(user_text)
        if not cleaned:
            st.warning("Veuillez saisir un texte valide avant de lancer l'analyse.")
            return

        seq = tokenizer.texts_to_sequences([cleaned])
        oov_id = tokenizer.word_index.get("<OOV>")
        if not [tok for tok in seq[0] if tok != oov_id]:
            st.warning("Tous les mots saisis sont hors vocabulaire (`<OOV>`).")

        padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
        prob_pos = float(model.predict(padded, verbose=0)[0][0])
        prob_neg = 1.0 - prob_pos

        is_pos = prob_pos >= 0.5
        pred_label = "Positif" if is_pos else "Négatif"
        badge_cls = "apple-badge-pos" if is_pos else "apple-badge-neg"
        confidence = prob_pos if is_pos else prob_neg

        st.markdown(
            f"<div class='apple-card'>"
            f"<div class='apple-card-title'>Résultat de l'analyse</div>"
            f"<span class='apple-badge {badge_cls}'>{pred_label} — {confidence * 100:.1f} %</span>"
            f"<p style='margin-top:0.75rem; font-size:0.88rem; color:var(--apple-label-2);'>"
            f"Texte prétraité : <code>{html.escape(cleaned)}</code></p>"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='apple-card'><div class='apple-card-title'>Distribution des probabilités</div>", unsafe_allow_html=True)
        render_probability_rows([("Positif", prob_pos), ("Négatif", prob_neg)])
        st.markdown("</div>", unsafe_allow_html=True)


def render_autocompletion_tab(
    fr_art: Optional[Dict[str, Any]],
    wo_art: Optional[Dict[str, Any]],
    en_art: Optional[Dict[str, Any]],
) -> None:
    lang_choice = st.selectbox("Langue du modèle", ["Français", "Wolof", "Anglais"])

    lang_map: Dict[str, tuple[Optional[Dict[str, Any]], Callable[[str], str], list[str]]] = {
        "Français": (
            fr_art,
            clean_french_autocompletion,
            ["le gouvernement a", "il est important de", "dans le cadre de"],
        ),
        "Wolof": (
            wo_art,
            clean_wolof_autocompletion,
            ["ci biir", "dafa am", "ngir mëna"],
        ),
        "Anglais": (
            en_art,
            clean_english_autocompletion,
            ["the sun was", "in the distance", "people were out"],
        ),
    }

    art, clean_fn, examples = lang_map[lang_choice]

    if art is None:
        if lang_choice == "Anglais":
            st.markdown(
                "<div class='apple-info-note'>"
                "Aucun modèle Anglais n'est chargé dans le périmètre des 3 notebooks du projet "
                "(Analyse de sentiments FR, Autocomplétion FR, Autocomplétion Wolof)."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.error(f"Les artefacts du modèle {lang_choice} sont introuvables dans `artifacts/`.")
        return

    cfg = art["config"]
    model = art["model"]
    tokenizer = art["tokenizer"]
    max_seq_len = int(cfg["max_seq_len"])

    seed_key = f"auto_seed_{lang_choice}"
    if seed_key not in st.session_state:
        st.session_state[seed_key] = examples[0]

    st.caption(f"Amorces suggérées ({lang_choice})")
    b_cols = st.columns(len(examples))
    for idx, ex in enumerate(examples):
        if b_cols[idx].button(ex, key=f"ex_{lang_choice}_{idx}", width="stretch"):
            st.session_state[seed_key] = ex

    seed_text = st.text_input(
        "Début de phrase",
        key=seed_key,
        placeholder=f"Ex. : {examples[0]}",
    )

    c1, c2 = st.columns(2)
    with c1:
        num_words = st.slider("Nombre de mots à générer", min_value=5, max_value=15, value=8)
    with c2:
        strategy_label = st.radio(
            "Stratégie de décodage",
            ["Glouton (Top-1)", "Échantillonnage pondéré (Top-k)"],
        )
    strategy = "greedy" if strategy_label.startswith("Glouton") else "sampling"

    if st.button("Générer la suite", type="primary"):
        if not seed_text.strip():
            st.warning("Veuillez saisir une amorce non vide.")
            return

        top5_initial, _ = predict_next_words(
            model=model,
            tokenizer=tokenizer,
            seed_text=seed_text,
            max_seq_len=max_seq_len,
            clean_fn=clean_fn,
            top_k=5,
        )
        generated_text, steps = generate_text(
            model=model,
            tokenizer=tokenizer,
            seed_text=seed_text,
            max_seq_len=max_seq_len,
            num_words_to_generate=num_words,
            clean_fn=clean_fn,
            strategy=strategy,
            temperature=0.75,
            top_k=5,
        )

        st.markdown(
            f"<div class='apple-card'>"
            f"<div class='apple-card-title'>Texte généré ({num_words} mots)</div>"
            f"<div class='apple-generated-text'>{html.escape(generated_text)}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if top5_initial:
            st.markdown("<div class='apple-card'><div class='apple-card-title'>Top-5 des mots suivants (probabilités Softmax)</div>", unsafe_allow_html=True)
            render_probability_rows(top5_initial)
            st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Historique pas-à-pas"):
            hist_rows = [
                {
                    "Étape": s["step"],
                    "Mot choisi": s["chosen_word"],
                    "Probabilité (%)": round(s["chosen_prob"] * 100, 2),
                    "Top-3 alternatifs": ", ".join(f"{w} ({p*100:.1f}%)" for w, p in s["top5"][:3]),
                }
                for s in steps
            ]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)


def main() -> None:
    inject_styles()

    st.markdown(
        "<div class='apple-hero'>"
        "<h1 class='apple-hero-title'>Traitement Automatique du Langage</h1>"
        "<p class='apple-hero-subtitle'>Analyse de sentiments et autocomplétion multilingue par réseaux récurrents (UADB — Master 1 DSGL)</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    sent_art = load_task_artifacts("sentiment_fr")
    fr_art = load_task_artifacts("autocompletion_fr")
    wo_art = load_task_artifacts("autocompletion_wolof")
    en_art = load_task_artifacts("autocompletion_en")

    render_sidebar(sent_art, fr_art, wo_art, en_art)

    tab1, tab2 = st.tabs(["Analyse de sentiments", "Autocomplétion multilingue"])
    with tab1:
        render_sentiment_tab(sent_art)
    with tab2:
        render_autocompletion_tab(fr_art, wo_art, en_art)


if __name__ == "__main__":
    main()
