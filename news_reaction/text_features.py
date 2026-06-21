from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from typing import Any

from .config import (
    DEFAULT_EMBEDDING_MODEL,
    EVENT_KEYWORDS,
    EVENT_TYPE_KEYWORDS,
    HASH_EMBEDDING_DIMS,
    NEGATIVE_WORDS,
    POSITIVE_WORDS,
)
from .utils import normalize_whitespace


def clean_text(text: str | None) -> str:
    text = normalize_whitespace(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def score_sentiment(text: str) -> dict[str, float]:
    cleaned = clean_text(text)
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        tokens = re.findall(r"[a-zA-Z']+", cleaned.lower())
        if not tokens:
            return {"sentiment_neg": 0.0, "sentiment_neu": 1.0, "sentiment_pos": 0.0, "sentiment_compound": 0.0}
        positive = sum(token in POSITIVE_WORDS for token in tokens)
        negative = sum(token in NEGATIVE_WORDS for token in tokens)
        compound = (positive - negative) / math.sqrt(len(tokens))
        pos = positive / len(tokens)
        neg = negative / len(tokens)
        neu = max(0.0, 1.0 - pos - neg)
        return {
            "sentiment_neg": float(neg),
            "sentiment_neu": float(neu),
            "sentiment_pos": float(pos),
            "sentiment_compound": float(max(-1.0, min(1.0, compound))),
        }

    scores = SentimentIntensityAnalyzer().polarity_scores(cleaned)
    return {
        "sentiment_neg": float(scores["neg"]),
        "sentiment_neu": float(scores["neu"]),
        "sentiment_pos": float(scores["pos"]),
        "sentiment_compound": float(scores["compound"]),
    }


def extract_event_flags(text: str) -> dict[str, int]:
    lowered = clean_text(text).lower()
    flags: dict[str, int] = {}
    for event, keywords in EVENT_KEYWORDS.items():
        flags[f"event_{event}"] = int(any(keyword in lowered for keyword in keywords))
    return flags


def extract_event_type_flags(text: str) -> dict[str, int]:
    lowered = clean_text(text).lower()
    return {
        f"is_{event_type}": int(any(keyword in lowered for keyword in keywords))
        for event_type, keywords in EVENT_TYPE_KEYWORDS.items()
    }


def classify_topic(text: str) -> str:
    lowered = clean_text(text).lower()
    scores: dict[str, int] = {}
    for event, keywords in EVENT_KEYWORDS.items():
        scores[event] = sum(lowered.count(keyword) for keyword in keywords)
    if scores:
        best_event, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score > 0:
            return best_event
    return "general"


def classify_event_type(text: str) -> str:
    lowered = clean_text(text).lower()
    scores = {
        event_type: sum(lowered.count(keyword) for keyword in keywords)
        for event_type, keywords in EVENT_TYPE_KEYWORDS.items()
    }
    if scores:
        best_event, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score > 0:
            return best_event
    return "general"


def extract_named_entities(text: str) -> dict[str, Any]:
    cleaned = clean_text(text)
    try:
        import spacy
    except ImportError:
        tickers = sorted(set(re.findall(r"\b[A-Z]{2,5}\b", cleaned)))
        org_like = sorted(set(re.findall(r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3}\b", cleaned)))[:20]
        return {
            "entity_count": len(tickers) + len(org_like),
            "entities": "; ".join(tickers[:20] + org_like[:20]),
            "ner_model": "regex-fallback",
        }

    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        return {"entity_count": 0, "entities": "", "ner_model": "spacy-unavailable"}
    doc = nlp(cleaned[:100_000])
    entities = [f"{ent.text}:{ent.label_}" for ent in doc.ents]
    return {
        "entity_count": len(entities),
        "entities": "; ".join(entities[:50]),
        "ner_model": "en_core_web_sm",
    }


def embed_texts(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    dims: int = HASH_EMBEDDING_DIMS,
) -> tuple[list[list[float]], str]:
    cleaned = [clean_text(text) for text in texts]
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return [_hash_embedding(text, dims) for text in cleaned], "hashing-fallback"

    try:
        if os.environ.get("NEWS_REACTION_EMBEDDING_BACKEND", "").lower() == "hash":
            return [_hash_embedding(text, dims) for text in cleaned], "hashing-fallback"
        allow_download = os.environ.get("NEWS_REACTION_ALLOW_MODEL_DOWNLOAD", "").lower() in {"1", "true", "yes"}
        if allow_download:
            model = SentenceTransformer(model_name)
        else:
            model = SentenceTransformer(model_name, local_files_only=True)
        vectors = model.encode(cleaned, normalize_embeddings=True, show_progress_bar=False)
        return [[float(value) for value in vector] for vector in vectors], model_name
    except Exception:
        return [_hash_embedding(text, dims) for text in cleaned], "hashing-fallback"


def _hash_embedding(text: str, dims: int) -> list[float]:
    vector = [0.0 for _ in range(dims)]
    counts = Counter(re.findall(r"[a-zA-Z0-9']+", text.lower()))
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * float(count)
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector
