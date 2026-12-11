"""Query normalization and conservative, deterministic query expansion."""

import json
import re
import unicodedata

from django.conf import settings

from .types import QueryPlan

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9]+")

# Small, auditable domain thesaurus. Generic expansion is intentionally NOT
# attempted: only explicit synonyms are used, and every variant is logged in
# the result so a reviewer can see what was searched.
DEFAULT_SYNONYMS = {
    "auto": ("vehicle",),
    "car": ("vehicle",),
    "vehicle": ("car", "automobile"),
    "policy": ("coverage",),
    "coverage": ("policy", "protection"),
    "claim": ("loss",),
    "premium": ("instalment", "rate"),
    "deductible": ("excess",),
    "hospital": ("medical",),
    "medical": ("hospital", "health"),
    "theft": ("stolen", "burglary"),
    "flood": ("water damage",),
    "fire": ("burn",),
    "exclusion": ("excluded",),
    "payout": ("settlement", "indemnity"),
}


def _configured_synonyms():
    configured = getattr(settings, "RAG_QUERY_SYNONYMS", None)
    if isinstance(configured, str) and configured.strip():
        try:
            parsed = json.loads(configured)
        except (TypeError, ValueError):
            parsed = {}
    elif isinstance(configured, dict):
        parsed = configured
    else:
        parsed = {}

    merged = {key: tuple(values) for key, values in DEFAULT_SYNONYMS.items()}
    for key, values in (parsed or {}).items():
        if isinstance(values, str):
            values = (values,)
        if isinstance(values, (list, tuple)):
            cleaned = tuple(
                str(value).strip() for value in values if str(value).strip()
            )
            if cleaned:
                merged[str(key).lower()] = cleaned
    return merged


def normalize_query(query, max_length=1000):
    """Unicode/whitespace/control-character normalization, bounded length."""
    if query is None:
        return ""
    text = unicodedata.normalize("NFKC", str(query))
    text = _CONTROL.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    if max_length and len(text) > max_length:
        text = text[:max_length].rstrip()
    return text


def expand_query(normalized, *, synonyms=None, max_variants=3):
    """
    Return deterministic replacement variants for known insurance synonyms.

    Expansion is deliberately conservative: each variant replaces one known
    term with one synonym. No variant is generated when the query contains no
    known term.
    """
    if not normalized or max_variants < 1:
        return []

    synonyms = synonyms if synonyms is not None else _configured_synonyms()
    tokens = set(_WORD.findall(normalized.lower()))

    variants = []
    for term in sorted(tokens):
        for replacement in synonyms.get(term, ()):  # deterministic order
            pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            if not pattern.search(normalized):
                continue
            variant = pattern.sub(replacement, normalized, count=1)
            variant = _WHITESPACE.sub(" ", variant).strip()
            if variant and variant.lower() != normalized.lower():
                if variant not in variants:
                    variants.append(variant)
            if len(variants) >= max_variants:
                return variants
    return variants


def build_query_plan(query, *, max_length=1000, expansion=True, max_variants=3):
    normalized = normalize_query(query, max_length=max_length)
    variants = (
        expand_query(normalized, max_variants=max_variants) if expansion else []
    )
    return QueryPlan(original=str(query or ""), normalized=normalized, variants=variants)
