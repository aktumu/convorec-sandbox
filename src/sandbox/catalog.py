"""Category data access and stateless full-catalog retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

from sandbox.index.builder import (
    INDEX_SCHEMA_VERSION,
    MODEL_NAME,
    MODEL_REVISION,
    _ordered_asin_sha256,
    _sha256,
    load_products,
)
from sandbox.product_text import PRODUCT_TEXT_VERSION, serialize_product


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PERSONAS_DIR = REPO_ROOT / "data" / "personas"
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=64)
def load_config(category: str) -> dict[str, Any]:
    path = REPO_ROOT / "configs" / f"{category}.yaml"
    if not path.is_file():
        raise ValueError(f"unsupported category: {category!r}")
    return yaml.safe_load(path.read_text())


def category_with_article(category: str) -> str:
    """Return the configured category name with the correct indefinite article."""
    display_name = str(load_config(category)["display_name"]).strip()
    article = "an" if display_name[:1].lower() in "aeiou" else "a"
    return f"{article} {display_name.lower()}"


PRODUCT_CARD_BULLET_LIMIT = 10
PRODUCT_CARD_BULLET_CHAR_LIMIT = 5500


@lru_cache(maxsize=64)
def load_catalog(category: str) -> tuple[dict[str, Any], ...]:
    return tuple(load_products(REPO_ROOT / load_config(category)["catalog_path"]))


def get_products(category: str, asins: list[str]) -> list[dict[str, Any]]:
    by_asin = {product.get("asin"): product for product in load_catalog(category)}
    return [by_asin[asin] for asin in asins if asin in by_asin]


def default_slate(category: str) -> list[dict[str, Any]]:
    asins = list(load_config(category).get("default_slate") or [])
    products = get_products(category, asins)
    if len(asins) != 3 or len(set(asins)) != 3 or len(products) != 3:
        raise ValueError(f"{category!r} default_slate must contain three unique catalog ASINs")
    return products


@lru_cache(maxsize=1)
def dense_model() -> SentenceTransformer:
    return SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        local_files_only=True,
    )


@lru_cache(maxsize=8)
def _load_index(category: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    config = load_config(category)
    index_dir = REPO_ROOT / config["index_dir"]
    embeddings_path = index_dir / "embeddings.npy"
    manifest_path = index_dir / "index_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"dense index manifest missing for {category!r}")
    manifest = json.loads(manifest_path.read_text())
    expected = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "model_id": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "product_text_version": PRODUCT_TEXT_VERSION,
    }
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"dense index metadata mismatch for {category!r}: {mismatches}")
    embeddings = np.load(embeddings_path)
    products = list(load_catalog(category))
    actual = {
        "product_count": len(products),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "catalog_sha256": _sha256(REPO_ROOT / config["catalog_path"]),
        "ordered_asin_sha256": _ordered_asin_sha256(products),
        "embeddings_sha256": _sha256(embeddings_path),
    }
    stale = {
        key: (manifest.get(key), value)
        for key, value in actual.items()
        if manifest.get(key) != value
    }
    if stale:
        raise ValueError(f"dense index is stale for {category!r}: {stale}")
    return embeddings, products


def validate_category(category: str) -> None:
    config = load_config(category)
    products = list(load_catalog(category))
    asins = [product.get("asin") for product in products]
    if not products or any(not asin for asin in asins) or len(asins) != len(set(asins)):
        raise ValueError(f"{category!r} catalog has missing or duplicate ASINs")
    default_slate(category)
    questions = REPO_ROOT / config["questions_path"]
    personas = PERSONAS_DIR / f"{category}.json"
    if not questions.is_file() or not personas.is_file():
        raise ValueError(f"{category!r} is missing questions or personas")
    _load_index(category)


def _dense_scores(category: str, query: str) -> dict[str, float]:
    embeddings, products = _load_index(category)
    vector = dense_model().encode(
        [query], normalize_embeddings=True, convert_to_numpy=True
    )[0].astype(np.float32)
    scores = embeddings @ vector
    return {
        product["asin"]: float(scores[index])
        for index, product in enumerate(products)
    }


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


@lru_cache(maxsize=64)
def _bm25_scores(category: str, query: str) -> dict[str, float]:
    products = load_catalog(category)
    documents = [_tokens(serialize_product(product)) for product in products]
    if not documents:
        return {}
    frequencies = [Counter(document) for document in documents]
    document_frequency: Counter[str] = Counter()
    for frequency in frequencies:
        document_frequency.update(frequency.keys())
    average_length = sum(map(len, documents)) / len(documents)
    query_terms = _tokens(query)
    inverse = {
        term: math.log(
            1 + (len(documents) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5)
        )
        for term in set(query_terms)
    }
    scores: dict[str, float] = {}
    for product, document, frequency in zip(products, documents, frequencies):
        length_norm = 1.2 * (0.25 + 0.75 * len(document) / average_length)
        score = 0.0
        for term in query_terms:
            count = frequency[term]
            score += inverse[term] * count * 2.2 / (count + length_norm)
        scores[product["asin"]] = score
    return scores


@dataclass(frozen=True)
class RetrievalResult:
    products: list[dict[str, Any]]
    lane_sources: dict[str, list[str]] = field(default_factory=dict)
    eligible_count: int = 0


def retrieve_catalog(
    category: str,
    query: str,
    *,
    focus_query: str | None = None,
    max_price: float | None = None,
    target_price: float | None = None,
    min_price: float | None = None,
    limit: int = 15,
) -> RetrievalResult:
    """Hybrid recall with a small focus-and-target-price reserve when available."""
    if limit < 1:
        raise ValueError("retrieval limit must be positive")
    if target_price is not None and target_price <= 0:
        raise ValueError("target_price must be positive")
    if min_price is not None and min_price <= 0:
        raise ValueError("min_price must be positive")
    eligible = [
        product
        for product in load_catalog(category)
        if isinstance(product.get("price"), (int, float))
        and (max_price is None or float(product["price"]) <= max_price)
        and (min_price is None or float(product["price"]) >= min_price)
    ]
    dense = _dense_scores(category, query)
    lexical = _bm25_scores(category, query)
    lane_specs: list[tuple[str, dict[str, float]]] = [
        ("dense", dense),
        ("bm25", lexical),
    ]
    focused_query = (focus_query or "").strip()
    if focused_query and focused_query.casefold() != query.strip().casefold():
        lane_specs.append(("focused_dense", _dense_scores(category, focused_query)))
        lane_specs.append(("focused_bm25", _bm25_scores(category, focused_query)))
    lanes = [
        sorted(
            eligible,
            key=lambda product, values=values: (-values[product["asin"]], product["asin"]),
        )
        for _, values in lane_specs
    ]
    selected: list[dict[str, Any]] = []
    sources: dict[str, list[str]] = {}
    seen: set[str] = set()
    reserve = min(5, limit // 3) if target_price is not None and focused_query else 0
    baseline_limit = limit - reserve
    position = 0
    while len(selected) < baseline_limit and any(position < len(lane) for lane in lanes):
        for (name, _), lane in zip(lane_specs, lanes):
            if position >= len(lane):
                continue
            product = lane[position]
            asin = product["asin"]
            sources.setdefault(asin, []).append(name)
            if asin not in seen:
                selected.append(product)
                seen.add(asin)
                if len(selected) == baseline_limit:
                    break
        position += 1
    if reserve:
        focus_scores = _bm25_scores(category, focused_query)
        focus_ranked = sorted(
            eligible, key=lambda product: (-focus_scores[product["asin"]], product["asin"])
        )
        price_ranked = sorted(
            eligible, key=lambda product: (abs(float(product["price"]) - target_price), product["asin"])
        )
        focus_ranks = {product["asin"]: rank for rank, product in enumerate(focus_ranked, 1)}
        price_ranks = {product["asin"]: rank for rank, product in enumerate(price_ranked, 1)}
        fused = sorted(
            eligible,
            key=lambda product: (
                -(
                    1 / (60 + focus_ranks[product["asin"]])
                    + 1 / (60 + price_ranks[product["asin"]])
                ),
                product["asin"],
            ),
        )
        for product in fused:
            asin = product["asin"]
            if asin in seen:
                continue
            selected.append(product)
            seen.add(asin)
            sources[asin] = ["focus_price_rrf"]
            if len(selected) == limit:
                break
    return RetrievalResult(
        products=selected,
        lane_sources={product["asin"]: sources[product["asin"]] for product in selected},
        eligible_count=len(eligible),
    )
