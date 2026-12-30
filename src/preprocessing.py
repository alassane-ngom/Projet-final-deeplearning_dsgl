"""Fonctions déterministes de prétraitement textuel pour le Français et le Wolof."""

from __future__ import annotations

import html
import re
from typing import Iterable, Union

import pandas as pd


_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def _normalize_apostrophes(text: str) -> str:
    """Normalise les apostrophes typographiques tout en conservant les apostrophes droites."""
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("ʼ", "'")
        .replace("`", "'")
    )


def clean_french_sentiment(text: str) -> str:
    """Nettoie un tweet/texte français pour l'analyse de sentiments.

    Règles pédagogiques respectées :
    - Passage en minuscules.
    - Suppression des URLs et des mentions (@utilisateur).
    - Suppression du symbole '#' en conservant le mot du hashtag.
    - Conservation intégrale des accents français (é, è, ê, à, ù, ç, î, ô, û, ë, ï...).
    - Conservation impérative des négations et apostrophes (n', ne, pas, jamais, aucun, rien, plus, ni).
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = html.unescape(str(text))
    cleaned = _normalize_apostrophes(cleaned).lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = _HASHTAG_RE.sub(r"\1", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    # Conserver lettres (y compris accents français), chiffres, apostrophes et ponctuation de base
    cleaned = re.sub(r"[^a-z0-9àâäéèêëîïôöùûüçœæ'\s!?.,]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_lines(
    df_or_texts: Union[pd.DataFrame, pd.Series, Iterable[str], str],
    preferred_columns: tuple[str, ...],
) -> list[str]:
    """Extrait une liste de chaînes depuis un DataFrame, Series, itérable ou str."""
    if isinstance(df_or_texts, str):
        return df_or_texts.splitlines()
    if isinstance(df_or_texts, pd.DataFrame):
        lower_map = {col.lower(): col for col in df_or_texts.columns}
        selected_col = None
        for candidate in preferred_columns:
            if candidate.lower() in lower_map:
                selected_col = lower_map[candidate.lower()]
                break
        if selected_col is None:
            # Fallback : première colonne de type texte/objet
            obj_cols = df_or_texts.select_dtypes(include=["object", "string"]).columns
            if len(obj_cols) == 0:
                raise ValueError(
                    f"Aucune colonne textuelle trouvée parmi {list(df_or_texts.columns)}"
                )
            selected_col = obj_cols[0]
        return df_or_texts[selected_col].dropna().astype(str).tolist()
    if isinstance(df_or_texts, pd.Series):
        return df_or_texts.dropna().astype(str).tolist()
    return [str(item) for item in df_or_texts if item is not None]


def _clean_autocompletion_line(line: str, allowed_chars_pattern: str) -> str:
    """Nettoie une ligne individuelle pour l'autocomplétion en préservant la ponctuation de fin de phrase."""
    cleaned = html.unescape(line)
    cleaned = _normalize_apostrophes(cleaned).lower()
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = re.sub(allowed_chars_pattern, " ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def clean_french_autocompletion(
    df_or_texts: Union[pd.DataFrame, pd.Series, Iterable[str], str],
) -> str:
    """Nettoie un corpus français pour l'autocomplétion.

    Préserve les sauts de ligne '\\n' et la ponctuation de fin de phrase ('.', '!', '?')
    qui délimitent les phrases, ainsi que tous les accents français et apostrophes.
    """
    raw_lines = _extract_lines(df_or_texts, preferred_columns=("french", "fr", "text", "texte"))
    cleaned_lines: list[str] = []
    # Lettres françaises accentuées, chiffres, apostrophes, tirets et ponctuation de phrase
    allowed_pattern = r"[^a-z0-9àâäéèêëîïôöùûüçœæ'\-\s.!?]"
    for block in raw_lines:
        for subline in str(block).splitlines():
            line = _clean_autocompletion_line(subline, allowed_pattern)
            if line:
                cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def clean_wolof_autocompletion(
    df_or_texts: Union[pd.DataFrame, pd.Series, Iterable[str], str],
) -> str:
    """Nettoie un corpus wolof pour l'autocomplétion.

    - Sélectionne uniquement la colonne wolof si un DataFrame multilingue est fourni.
    - Préserve les diacritiques wolofs (é, ë, à, ñ, ŋ, ó, etc.), les apostrophes et
      les consonnes géminées/prénasalisées (mb, nd, nj, ng, bb, dd, jj, gg, ...).
    - Préserve les sauts de ligne '\\n' et la ponctuation de phrase ('.', '!', '?').
    """
    raw_lines = _extract_lines(df_or_texts, preferred_columns=("wolof", "wo", "text"))
    cleaned_lines: list[str] = []
    # Inclut les caractères latins étendus utilisés en wolof (ñ, ŋ, ë, é, à, ó, etc.)
    allowed_pattern = r"[^a-z0-9àâäéèêëîïôöùûüçñŋóòú'\-\s.!?]"
    for block in raw_lines:
        for subline in str(block).splitlines():
            line = _clean_autocompletion_line(subline, allowed_pattern)
            if line:
                cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def clean_english_autocompletion(
    df_or_texts: Union[pd.DataFrame, pd.Series, Iterable[str], str],
) -> str:
    """Nettoie un corpus anglais pour l'autocomplétion en préservant '\\n' et '.', '!', '?'."""
    raw_lines = _extract_lines(df_or_texts, preferred_columns=("english", "en", "text"))
    cleaned_lines: list[str] = []
    allowed_pattern = r"[^a-z0-9'\-\s.!?]"
    for block in raw_lines:
        for subline in str(block).splitlines():
            line = _clean_autocompletion_line(subline, allowed_pattern)
            if line:
                cleaned_lines.append(line)
    return "\n".join(cleaned_lines)
