"""Adaptive Hybrid Recommender with cold-start handling and explainability for ShopGenius."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.recommender.collaborative import CollaborativeRecommender
from src.recommender.content_based import ContentBasedRecommender, matches_filters
from src.recommender.data_loader import (
    get_project_root,
    load_interactions,
    load_products,
    load_project_config,
    load_users,
)


def _budget_fit_score(price: float, tier: str) -> float:
    """Return normalized [0, 1] fit between product price and user budget tier."""
    if tier == "budget":
        return 1.0 if price <= 45.0 else (0.45 if price <= 75.0 else 0.1)
    if tier == "mid":
        return 1.0 if 30.0 <= price <= 115.0 else 0.45
    return 1.0 if price >= 70.0 else 0.55


class HybridRecommender:
    """Combines Content-Based embeddings, Collaborative Filtering, and Cold-Start logic."""

    def __init__(
        self,
        products: list[dict[str, Any]],
        users: dict[str, dict[str, Any]],
        interactions: list[dict[str, Any]],
        cfg: dict[str, Any],
        data_dir: Path | None = None,
    ) -> None:
        self.products = products
        self.products_by_id = {p["product_id"]: p for p in products}
        self.all_product_ids = [p["product_id"] for p in products]
        self.users = users
        self.interactions = interactions
        self.cfg = cfg

        rec_cfg = cfg["recommender"]
        self.alpha_default = float(rec_cfg["hybrid_alpha_default"])
        self.cold_user_threshold = int(rec_cfg["cold_start_user_threshold"])
        seed = int(cfg["project"]["random_seed"])

        index_path = (data_dir / "vector_index.json") if data_dir else None
        self.content_model = ContentBasedRecommender(products=products, index_path=index_path)
        self.cf_model = CollaborativeRecommender(seed=seed)
        self.cf_model.fit(interactions=interactions, all_product_ids=self.all_product_ids)

        self.user_history: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.user_seen_products: dict[str, set[str]] = defaultdict(set)
        for event in interactions:
            self.user_history[event["user_id"]].append(event)
            self.user_seen_products[event["user_id"]].add(event["product_id"])

    @classmethod
    def from_project_root(cls, project_root: Path | None = None) -> "HybridRecommender":
        """Convenience constructor loading config and data files from disk."""
        root = project_root or get_project_root()
        cfg = load_project_config(root)
        data_dir = root / cfg["dataset"]["output_dir"]
        return cls(
            products=load_products(data_dir),
            users=load_users(data_dir),
            interactions=load_interactions(data_dir),
            cfg=cfg,
            data_dir=data_dir,
        )

    def _effective_alpha(self, user_id: str | None, product_id: str, has_query: bool) -> float:
        """Compute adaptive blending weight alpha for CF vs Content-Based."""
        if not user_id or not self.cf_model.has_user_history(user_id):
            return 0.0
        if not self.cf_model.has_item_history(product_id):
            return 0.0
        n_events = len(self.user_history.get(user_id, []))
        ramp = min(1.0, n_events / float(max(1, self.cold_user_threshold * 3)))
        base_alpha = self.alpha_default * ramp
        # When user supplies an active search query, prioritize content match over CF history
        return base_alpha * 0.55 if has_query else base_alpha

    def _build_reasons(
        self,
        product: dict[str, Any],
        user_profile: dict[str, Any] | None,
        query: str | None,
        filters: dict[str, Any] | None,
        cf_score: float,
        cf_anchor: str | None,
        cb_score: float,
        is_user_cold_start: bool,
    ) -> list[str]:
        """Generate grounded, human-readable explanations for a recommended item."""
        reasons: list[str] = []

        if query and cb_score >= 0.12:
            reasons.append(f"Matches your search for '{query.strip()}'")

        if filters and filters.get("max_price") is not None:
            reasons.append(f"Within your ${float(filters['max_price']):.2f} budget")

        if user_profile:
            pref_styles = set(user_profile.get("preferred_styles", []))
            pref_cats = set(user_profile.get("preferred_categories", []))
            if product["primary_style"] in pref_styles and product["category"] in pref_cats:
                reasons.append(
                    f"Fits your {product['primary_style']} style & {product['category']} preference"
                )
            elif product["primary_style"] in pref_styles:
                reasons.append(f"Matches your {product['primary_style']} style preference")
            elif product["category"] in pref_cats:
                reasons.append(f"Matches your preferred {product['category']} category")

        if cf_anchor and cf_score >= 0.25:
            anchor_prod = self.products_by_id.get(cf_anchor)
            if anchor_prod:
                reasons.append(f"Similar taste to shoppers who liked {anchor_prod['title']}")

        if product["is_new_arrival"]:
            reasons.append("New arrival matched via product attributes & text embedding")
        elif is_user_cold_start and not reasons:
            reasons.append("Trending item matched to your onboarding profile")

        if product["rating_count"] > 0 and product["rating_avg"] >= 4.2 and len(reasons) < 3:
            reasons.append(
                f"Highly rated ({product['rating_avg']:.1f}/5 across {product['rating_count']} reviews)"
            )

        if not reasons:
            reasons.append("Well-rounded match across catalogue popularity & style attributes")

        return reasons[:3]

    def _apply_diversity_rerank(
        self,
        ranked: list[dict[str, Any]],
        top_k: int,
        max_per_subcategory: int = 2,
    ) -> list[dict[str, Any]]:
        """Mitigate filter bubbles by capping repeated subcategories in top results."""
        selected: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        subcat_counts: Counter[str] = Counter()

        for item in ranked:
            sub = item["subcategory"]
            if subcat_counts[sub] < max_per_subcategory:
                selected.append(item)
                subcat_counts[sub] += 1
            else:
                deferred.append(item)
            if len(selected) >= top_k:
                return selected

        # Backfill if strict cap left fewer than top_k filtered candidates
        for item in deferred:
            selected.append(item)
            if len(selected) >= top_k:
                break
        return selected

    def recommend(
        self,
        user_id: str | None = None,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
        top_k: int = 5,
        exclude_seen: bool = False,
        mode: str = "hybrid",
        diversify: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate ranked recommendations using hybrid, content, cf, or popularity mode."""
        user_profile = self.users.get(user_id) if user_id else None
        user_events = self.user_history.get(user_id, []) if user_id else []
        is_user_cold = (user_id is None) or (len(user_events) == 0)

        effective_filters = dict(filters or {})
        if exclude_seen and user_id:
            seen = set(effective_filters.get("exclude_product_ids") or set())
            seen.update(self.user_seen_products.get(user_id, set()))
            effective_filters["exclude_product_ids"] = seen

        cb_scores = self.content_model.score_all_for_user(
            user_profile=user_profile,
            user_interactions=user_events,
            query=query,
        )
        if user_id and mode in {"hybrid", "cf"}:
            cf_scores, cf_anchors = self.cf_model.score_all_for_user(user_id, self.all_product_ids)
        else:
            cf_scores = {pid: 0.0 for pid in self.all_product_ids}
            cf_anchors = {pid: None for pid in self.all_product_ids}
        pop_scores = self.cf_model.popularity_scores

        candidates: list[dict[str, Any]] = []
        has_query = bool(query and query.strip())

        for product in self.products:
            if not matches_filters(product, effective_filters):
                continue

            pid = product["product_id"]
            cb_s = cb_scores.get(pid, 0.0)
            cf_s = cf_scores.get(pid, 0.0)
            pop_s = pop_scores.get(pid, 0.0)

            profile_bonus = 0.0
            if user_profile:
                if product["primary_style"] in user_profile["preferred_styles"]:
                    profile_bonus += 0.14
                if product["category"] in user_profile["preferred_categories"]:
                    profile_bonus += 0.08
                profile_bonus += 0.08 * _budget_fit_score(product["price"], user_profile["budget_tier"])

            # Controlled cold-start item boost so new arrivals with 0 CF history remain discoverable
            new_arrival_boost = 0.07 if product["is_new_arrival"] else 0.0

            if mode == "popularity":
                final_score = pop_s
                alpha_used = 0.0
            elif mode == "content":
                final_score = 0.85 * cb_s + 0.15 * profile_bonus
                alpha_used = 0.0
            elif mode == "cf":
                final_score = cf_s if not is_user_cold else pop_s
                alpha_used = 1.0 if not is_user_cold else 0.0
            else:
                alpha_used = self._effective_alpha(user_id, pid, has_query=has_query)
                base_blend = alpha_used * cf_s + (1.0 - alpha_used) * cb_s
                pop_weight = 0.18 if is_user_cold and not has_query else 0.07
                final_score = (1.0 - pop_weight) * base_blend + pop_weight * pop_s + profile_bonus + new_arrival_boost

            reasons = self._build_reasons(
                product=product,
                user_profile=user_profile,
                query=query,
                filters=effective_filters,
                cf_score=cf_s,
                cf_anchor=cf_anchors.get(pid),
                cb_score=cb_s,
                is_user_cold_start=is_user_cold,
            )

            candidates.append(
                {
                    **product,
                    "score": round(float(final_score), 4),
                    "content_score": round(float(cb_s), 4),
                    "cf_score": round(float(cf_s), 4),
                    "popularity_score": round(float(pop_s), 4),
                    "alpha_used": round(float(alpha_used), 3),
                    "cold_start_user": is_user_cold,
                    "reasons": reasons,
                }
            )

        candidates.sort(
            key=lambda item: (item["score"], item["in_stock"], item["rating_avg"]),
            reverse=True,
        )

        # Skip subcategory cap if user explicitly narrowed to a subcategory
        if diversify and not effective_filters.get("subcategory"):
            return self._apply_diversity_rerank(candidates, top_k=top_k)
        return candidates[:top_k]

    def find_alternatives(
        self,
        product_id: str,
        in_stock_only: bool = True,
        max_price: float | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Find in-stock similar alternatives for an out-of-stock or unavailable item."""
        target = self.products_by_id.get(product_id)
        if not target:
            return []

        filters: dict[str, Any] = {"in_stock_only": in_stock_only}
        if max_price is not None:
            filters["max_price"] = max_price

        similar = self.content_model.find_similar_items(product_id, filters=filters, top_k=top_k)
        enriched: list[dict[str, Any]] = []
        for item in similar:
            reasons = [f"Similar {item['subcategory'].lower()} to {target['title']}"]
            if item["price"] <= target["price"]:
                reasons.append(f"Priced at ${item['price']:.2f} (at or below original item)")
            if item["in_stock"]:
                reasons.append(f"Currently in stock ({item['stock_count']} units)")
            enriched.append({**item, "score": item["content_score"], "reasons": reasons})
        return enriched
