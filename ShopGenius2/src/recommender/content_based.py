"""Content-based recommender and persistent vector index for ShopGenius."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "into", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "with", "wear", "designed", "crafted", "brings", "suited", "across",
        "during", "weather", "everyday", "outfits", "aesthetic", "versatile",
        "pairing", "i", "me", "my", "need", "want", "looking", "something",
        "some", "show", "find", "get", "give", "please", "nice", "good",
    }
)

FASHION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "tee": ("t-shirt", "t-shirts", "top", "tops"),
    "tees": ("t-shirt", "t-shirts", "top", "tops"),
    "tshirt": ("t-shirt", "t-shirts", "crewneck"),
    "pants": ("trousers", "chinos", "jeans", "bottoms"),
    "slacks": ("trousers", "tailored", "work", "formal"),
    "chinos": ("trousers", "chino", "pants"),
    "denim": ("jeans", "jacket"),
    "office": ("work", "formal", "tailored", "blazer", "trousers", "loafers"),
    "business": ("work", "formal", "tailored", "blazer"),
    "interview": ("work", "formal", "tailored", "blazer", "shirt"),
    "gym": ("workout", "athleisure", "active", "sneakers", "shorts", "hoodie"),
    "running": ("workout", "athleisure", "sneakers", "breathable"),
    "sport": ("workout", "athleisure", "active"),
    "summer": ("spring", "linen", "shorts", "sandals", "sundress", "breezy"),
    "winter": ("fall", "wool", "coat", "sweater", "puffer", "boots", "scarf"),
    "warm": ("fall", "winter", "wool", "fleece", "sweater", "coat", "jacket"),
    "cold": ("fall", "winter", "wool", "fleece", "coat", "boots"),
    "rain": ("water-resistant", "water-repellent", "windbreaker", "trench", "boots"),
    "weekend": ("casual", "relaxed", "travel", "denim", "sneakers", "tote"),
    "trip": ("travel", "weekend", "versatile", "duffel", "sneakers", "jumpsuit"),
    "vacation": ("travel", "weekend", "linen", "sandals", "casual"),
    "party": ("formal", "cocktail", "satin", "gown", "dress", "heels"),
    "wedding": ("formal", "gown", "cocktail", "tailored", "blazer"),
    "shoes": ("footwear", "sneakers", "boots", "loafers", "sandals"),
    "purse": ("bag", "bags", "tote", "crossbody"),
    "bag": ("bags", "tote", "sling", "duffel"),
    "affordable": ("classic", "everyday"),
    "cheap": ("classic", "everyday"),
}


def build_product_document(product: dict[str, Any]) -> str:
    """Construct the canonical rich text representation for a product."""
    tags = str(product.get("style_tags", "")).replace("|", " ")
    return " ".join(
        [
            str(product["title"]),
            str(product["title"]),  # Upweight title terms naturally
            str(product["category"]),
            str(product["subcategory"]),
            str(product["subcategory"]),
            str(product["brand"]),
            str(product["color"]),
            str(product["material"]),
            str(product["occasion"]),
            str(product["season"]).replace("/", " "),
            str(product["primary_style"]),
            tags,
            str(product["description"]),
        ]
    )


def tokenize(text: str, expand_synonyms: bool = False) -> list[str]:
    """Tokenize text into normalized unigrams and bigrams with optional fashion synonym expansion."""
    cleaned = re.sub(r"[^a-z0-9\-\s]", " ", text.lower())
    raw_tokens = [tok for tok in cleaned.split() if len(tok) > 1 and tok not in STOPWORDS]

    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if tok.endswith("s") and len(tok) > 4:
            tokens.append(tok[:-1])
        if expand_synonyms and tok in FASHION_SYNONYMS:
            tokens.extend(FASHION_SYNONYMS[tok])

    bigrams = [f"{raw_tokens[i]}_{raw_tokens[i + 1]}" for i in range(len(raw_tokens) - 1)]
    return tokens + bigrams


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b[key] for key, val in vec_a.items() if key in vec_b)


def dense_cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense float vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def matches_filters(product: dict[str, Any], filters: dict[str, Any] | None = None) -> bool:
    """Check whether a product satisfies structured metadata filters."""
    if not filters:
        return True

    if filters.get("in_stock_only") and not product["in_stock"]:
        return False

    exclude_ids = filters.get("exclude_product_ids")
    if exclude_ids and product["product_id"] in exclude_ids:
        return False

    if filters.get("category"):
        cat_q = str(filters["category"]).strip().lower()
        if cat_q not in product["category"].lower():
            return False

    if filters.get("subcategory"):
        sub_q = str(filters["subcategory"]).strip().lower()
        if sub_q not in product["subcategory"].lower():
            return False

    if filters.get("min_price") is not None and product["price"] < float(filters["min_price"]):
        return False

    if filters.get("max_price") is not None and product["price"] > float(filters["max_price"]):
        return False

    if filters.get("color"):
        color_q = str(filters["color"]).strip().lower()
        if color_q not in product["color"].lower():
            return False

    if filters.get("occasion"):
        occ_q = str(filters["occasion"]).strip().lower()
        if occ_q not in product["occasion"].lower():
            return False

    if filters.get("season"):
        season_q = str(filters["season"]).strip().lower()
        prod_season = product["season"].lower()
        if prod_season != "all-season" and season_q not in prod_season:
            return False

    if filters.get("size"):
        req_size = str(filters["size"]).strip().upper()
        sizes = [s.upper() for s in product["sizes_list"]]
        if "ONE SIZE" not in sizes and req_size not in sizes:
            return False

    return True


class ContentBasedRecommender:
    """TF-IDF vector index (plus optional Gemini dense embeddings) with metadata filtering."""

    def __init__(self, products: list[dict[str, Any]], index_path: Path | None = None) -> None:
        self.products = products
        self.products_by_id: dict[str, dict[str, Any]] = {p["product_id"]: p for p in products}
        self.index_path = index_path
        self.idf: dict[str, float] = {}
        self.product_vectors: dict[str, dict[str, float]] = {}
        self.dense_vectors: dict[str, list[float]] = {}
        self.embedding_backend: str = "tfidf-sublinear-v1"
        self._fit_or_load()

    def _fit_or_load(self) -> None:
        """Build TF-IDF vectors and persist/load the vector index."""
        n_docs = len(self.products)
        doc_tokens: dict[str, list[str]] = {}
        df_counts: Counter[str] = Counter()

        for product in self.products:
            pid = product["product_id"]
            tokens = tokenize(build_product_document(product), expand_synonyms=False)
            doc_tokens[pid] = tokens
            for term in set(tokens):
                df_counts[term] += 1

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for term, df in df_counts.items()
        }

        for pid, tokens in doc_tokens.items():
            self.product_vectors[pid] = self._vectorize_tokens(tokens)

        if self.index_path is not None:
            self._sync_index_file()

    def _sync_index_file(self) -> None:
        """Persist vector index metadata and optionally load cached neural embeddings."""
        assert self.index_path is not None
        if self.index_path.exists():
            try:
                with self.index_path.open("r", encoding="utf-8") as handle:
                    cached = json.load(handle)
                if cached.get("num_products") == len(self.products) and cached.get("dense_vectors"):
                    self.dense_vectors = cached["dense_vectors"]
                    self.embedding_backend = cached.get("backend", self.embedding_backend)
                    return
            except (OSError, json.JSONDecodeError):
                pass

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": self.embedding_backend,
            "num_products": len(self.products),
            "vocab_size": len(self.idf),
            "product_vectors": self.product_vectors,
            "dense_vectors": self.dense_vectors,
        }
        with self.index_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def _vectorize_tokens(self, tokens: list[str]) -> dict[str, float]:
        """Compute L2-normalized sublinear TF-IDF vector from token list."""
        tf_counts = Counter(tokens)
        raw_vec: dict[str, float] = {}
        for term, count in tf_counts.items():
            if term in self.idf:
                raw_vec[term] = (1.0 + math.log(count)) * self.idf[term]
        norm = math.sqrt(sum(v * v for v in raw_vec.values()))
        if norm == 0.0:
            return {}
        return {term: val / norm for term, val in raw_vec.items()}

    def embed_query(self, query_text: str) -> dict[str, float]:
        """Convert a natural-language shopping query into an expanded TF-IDF vector."""
        tokens = tokenize(query_text, expand_synonyms=True)
        return self._vectorize_tokens(tokens)

    def _maybe_gemini_query_embedding(self, query_text: str) -> list[float] | None:
        """Optionally embed query via Gemini API when dense vectors & API key are available."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or not self.dense_vectors:
            return None
        try:
            import requests

            url = f"https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent?key={api_key}"
            resp = requests.post(
                url,
                json={"content": {"parts": [{"text": query_text}]}},
                timeout=8,
            )
            resp.raise_for_status()
            return resp.json()["embedding"]["values"]
        except Exception:
            return None

    def search(
        self,
        query: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K products matching a text query and structured metadata filters."""
        q_vec = self.embed_query(query)
        q_dense = self._maybe_gemini_query_embedding(query)

        scored: list[tuple[float, dict[str, Any]]] = []
        for product in self.products:
            if not matches_filters(product, filters):
                continue
            pid = product["product_id"]
            if q_dense and pid in self.dense_vectors:
                sim = 0.65 * dense_cosine_similarity(q_dense, self.dense_vectors[pid]) + 0.35 * cosine_similarity(
                    q_vec, self.product_vectors[pid]
                )
            else:
                sim = cosine_similarity(q_vec, self.product_vectors[pid])
            scored.append((sim, product))

        scored.sort(
            key=lambda item: (
                round(item[0], 6),
                item[1]["in_stock"],
                item[1]["rating_avg"],
                item[1]["rating_count"],
            ),
            reverse=True,
        )

        results: list[dict[str, Any]] = []
        for sim, product in scored[:top_k]:
            results.append(
                {
                    **product,
                    "content_score": round(float(sim), 4),
                }
            )
        return results

    def find_similar_items(
        self,
        product_id: str,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Find content-similar products (used for out-of-stock alternatives & item cold-start)."""
        target = self.products_by_id.get(product_id)
        if not target:
            return []
        target_vec = self.product_vectors.get(product_id, {})

        effective_filters = dict(filters or {})
        excluded = set(effective_filters.get("exclude_product_ids") or set())
        excluded.add(product_id)
        effective_filters["exclude_product_ids"] = excluded

        scored: list[tuple[float, dict[str, Any]]] = []
        for product in self.products:
            if not matches_filters(product, effective_filters):
                continue
            pid = product["product_id"]
            sim = cosine_similarity(target_vec, self.product_vectors.get(pid, {}))
            # Boost exact subcategory & price-band proximity for clean replacements
            subcat_bonus = 0.15 if product["subcategory"] == target["subcategory"] else 0.0
            cat_bonus = 0.05 if product["category"] == target["category"] else 0.0
            price_diff = abs(product["price"] - target["price"]) / max(target["price"], 1.0)
            price_bonus = max(0.0, 0.10 * (1.0 - min(price_diff, 1.0)))
            total_sim = min(1.0, sim + subcat_bonus + cat_bonus + price_bonus)
            scored.append((total_sim, product))

        scored.sort(key=lambda item: (item[0], item[1]["rating_avg"]), reverse=True)
        return [{**prod, "content_score": round(float(score), 4)} for score, prod in scored[:top_k]]

    def score_all_for_user(
        self,
        user_profile: dict[str, Any] | None,
        user_interactions: list[dict[str, Any]],
        query: str | None = None,
    ) -> dict[str, float]:
        """Compute normalized content-based affinity scores in [0, 1] across all products."""
        user_vec: dict[str, float] = defaultdict(float)

        # 1. Build profile vector from positive historical interactions
        if user_interactions:
            for event in user_interactions:
                pid = event["product_id"]
                p_vec = self.product_vectors.get(pid)
                if not p_vec:
                    continue
                weight = float(event["weight"])
                for term, val in p_vec.items():
                    user_vec[term] += weight * val

        # 2. Blend onboarding preferences (essential for cold-start users)
        if user_profile:
            pref_text = " ".join(
                user_profile.get("preferred_styles", [])
                + user_profile.get("preferred_categories", [])
            )
            pref_vec = self.embed_query(pref_text)
            pref_weight = 1.0 if not user_interactions else 0.35
            for term, val in pref_vec.items():
                user_vec[term] += pref_weight * val

        # 3. Blend active conversational query if supplied
        if query:
            q_vec = self.embed_query(query)
            q_weight = 2.5 if user_interactions else 2.0
            for term, val in q_vec.items():
                user_vec[term] += q_weight * val

        # L2-normalize user vector
        norm = math.sqrt(sum(v * v for v in user_vec.values()))
        norm_user_vec = {k: v / norm for k, v in user_vec.items()} if norm > 0 else {}

        raw_scores: dict[str, float] = {}
        for product in self.products:
            pid = product["product_id"]
            sim = cosine_similarity(norm_user_vec, self.product_vectors.get(pid, {}))
            if query and sim > 0:
                # Small boost when query directly hits category/subcategory/color
                q_low = query.lower()
                if product["subcategory"].lower() in q_low or product["color"].lower() in q_low:
                    sim = min(1.0, sim + 0.12)
            raw_scores[pid] = max(0.0, min(1.0, sim))

        return raw_scores
