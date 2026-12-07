"""Structured shopping tools and JSON schemas for the ShopGenius conversational agent."""

from __future__ import annotations

from typing import Any

from src.recommender.hybrid import HybridRecommender


COMPLEMENTARY_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Tops": ("Bottoms", "Outerwear", "Footwear", "Accessories"),
    "Bottoms": ("Tops", "Outerwear", "Footwear", "Accessories"),
    "Outerwear": ("Tops", "Bottoms", "Footwear", "Accessories"),
    "Dresses & Jumpsuits": ("Outerwear", "Footwear", "Accessories"),
    "Footwear": ("Tops", "Bottoms", "Outerwear", "Accessories"),
    "Accessories": ("Tops", "Bottoms", "Dresses & Jumpsuits", "Outerwear"),
}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_catalogue",
            "description": (
                "Search the fashion catalogue using semantic text matching and metadata filters "
                "(category, subcategory, price range, color, size, season, occasion, stock status)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "category": {"type": "string", "description": "Optional top-level category (Tops, Bottoms, Outerwear, Dresses & Jumpsuits, Footwear, Accessories)."},
                    "subcategory": {"type": "string", "description": "Optional subcategory (e.g. Jeans, Trousers, Jackets, Sneakers, Blazers)."},
                    "min_price": {"type": "number", "description": "Optional minimum price in USD."},
                    "max_price": {"type": "number", "description": "Optional maximum price in USD."},
                    "color": {"type": "string", "description": "Optional color filter."},
                    "size": {"type": "string", "description": "Optional size filter (XS, S, M, L, XL, 7-11)."},
                    "season": {"type": "string", "description": "Optional season (Spring/Summer, Fall/Winter, All-Season)."},
                    "occasion": {"type": "string", "description": "Optional occasion (Casual, Work, Weekend, Formal, Workout, Travel)."},
                    "in_stock_only": {"type": "boolean", "description": "If true, return only in-stock items."},
                    "top_k": {"type": "integer", "description": "Number of products to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_personalized_recommendations",
            "description": (
                "Get hybrid personalized recommendations for a shopper based on their history "
                "or cold-start onboarding profile, optionally conditioned on a query and budget/category filters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "Anonymous shopper ID (e.g. USR-0001)."},
                    "query": {"type": "string", "description": "Optional current shopping request or style context."},
                    "category": {"type": "string", "description": "Optional category filter."},
                    "subcategory": {"type": "string", "description": "Optional subcategory filter."},
                    "max_price": {"type": "number", "description": "Optional maximum price in USD."},
                    "color": {"type": "string", "description": "Optional color filter."},
                    "size": {"type": "string", "description": "Optional size filter."},
                    "season": {"type": "string", "description": "Optional season filter."},
                    "occasion": {"type": "string", "description": "Optional occasion filter."},
                    "in_stock_only": {"type": "boolean", "description": "Whether to exclude out-of-stock items."},
                    "top_k": {"type": "integer", "description": "Number of recommendations to return (default 5)."},
                },
                "required": ["user_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar_or_alternatives",
            "description": (
                "Find similar in-stock alternatives for an out-of-stock, over-budget, or anchor product."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string", "description": "Target product ID (e.g. PROD-0013)."},
                    "in_stock_only": {"type": "boolean", "description": "Whether to restrict alternatives to in-stock items."},
                    "max_price": {"type": "number", "description": "Optional maximum price cap in USD."},
                    "top_k": {"type": "integer", "description": "Number of alternatives to return (default 4)."},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_details",
            "description": "Retrieve full specifications, stock count, available sizes, and price for a product ID or title.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id_or_title": {"type": "string", "description": "Exact product ID (PROD-XXXX) or title substring."},
                },
                "required": ["product_id_or_title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_outfit_complement",
            "description": "Recommend complementary items from other categories (e.g. top and footwear) to pair with an anchor product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "anchor_product_id": {"type": "string", "description": "Anchor product ID to pair with."},
                    "target_categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of categories to pick complements from (e.g. ['Tops', 'Footwear']).",
                    },
                    "max_price": {"type": "number", "description": "Optional maximum price per complementary item."},
                    "top_k": {"type": "integer", "description": "Total complementary items to return (default 4)."},
                },
                "required": ["anchor_product_id"],
            },
        },
    },
]


def _serialize_product(item: dict[str, Any]) -> dict[str, Any]:
    """Return a clean JSON-serializable product card payload."""
    return {
        "product_id": item["product_id"],
        "title": item["title"],
        "category": item["category"],
        "subcategory": item["subcategory"],
        "brand": item["brand"],
        "price": item["price"],
        "currency": item["currency"],
        "sizes_available": item["sizes_available"],
        "color": item["color"],
        "season": item["season"],
        "material": item["material"],
        "occasion": item["occasion"],
        "primary_style": item["primary_style"],
        "stock_count": item["stock_count"],
        "in_stock": item["in_stock"],
        "is_new_arrival": item["is_new_arrival"],
        "rating_avg": item["rating_avg"],
        "rating_count": item["rating_count"],
        "score": item.get("score", item.get("content_score", 0.0)),
        "reasons": item.get("reasons", []),
    }


class ShoppingToolset:
    """Executes grounded catalogue, recommender, and outfit tools against HybridRecommender."""

    def __init__(self, recommender: HybridRecommender) -> None:
        self.recommender = recommender

    def resolve_product(self, product_id_or_title: str) -> dict[str, Any] | None:
        """Resolve an exact product_id or closest title match."""
        key = product_id_or_title.strip()
        if key.upper() in self.recommender.products_by_id:
            return self.recommender.products_by_id[key.upper()]

        matches = self.recommender.content_model.search(query=key, top_k=1)
        if matches and matches[0]["content_score"] >= 0.25:
            return matches[0]
        return None

    def search_catalogue(
        self,
        query: str,
        category: str | None = None,
        subcategory: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        color: str | None = None,
        size: str | None = None,
        season: str | None = None,
        occasion: str | None = None,
        in_stock_only: bool = True,
        top_k: int = 5,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Search products with semantic similarity + metadata filtering + OOS check."""
        filters = {
            "category": category,
            "subcategory": subcategory,
            "min_price": min_price,
            "max_price": max_price,
            "color": color,
            "size": size,
            "season": season,
            "occasion": occasion,
            "in_stock_only": in_stock_only,
        }
        results = self.recommender.recommend(
            user_id=user_id,
            query=query,
            filters=filters,
            top_k=top_k,
            diversify=True,
        )

        # Filter out items with zero semantic overlap when an explicit non-empty query was given
        if query.strip():
            strong = [r for r in results if r["content_score"] > 0.0]
            if strong:
                results = strong
            else:
                results = []

        # If nothing matched in-stock, check if out-of-stock matches exist so agent can recover
        oos_matches: list[dict[str, Any]] = []
        if not results and in_stock_only:
            oos_filters = {**filters, "in_stock_only": False}
            raw_oos = self.recommender.content_model.search(query=query, filters=oos_filters, top_k=2)
            oos_matches = [_serialize_product(p) for p in raw_oos if p["content_score"] > 0.0 and not p["in_stock"]]

        return {
            "tool": "search_catalogue",
            "query": query,
            "filters_applied": {k: v for k, v in filters.items() if v is not None},
            "count": len(results),
            "products": [_serialize_product(r) for r in results],
            "out_of_stock_matches": oos_matches,
        }

    def get_personalized_recommendations(
        self,
        user_id: str,
        query: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        max_price: float | None = None,
        color: str | None = None,
        size: str | None = None,
        season: str | None = None,
        occasion: str | None = None,
        in_stock_only: bool = True,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return hybrid personalized recommendations for a returning or cold-start shopper."""
        filters = {
            "category": category,
            "subcategory": subcategory,
            "max_price": max_price,
            "color": color,
            "size": size,
            "season": season,
            "occasion": occasion,
            "in_stock_only": in_stock_only,
        }
        results = self.recommender.recommend(
            user_id=user_id,
            query=query,
            filters=filters,
            top_k=top_k,
            exclude_seen=True,
            diversify=True,
        )
        user_prof = self.recommender.users.get(user_id)
        is_cold = (user_prof is None) or (len(self.recommender.user_history.get(user_id, [])) == 0)
        return {
            "tool": "get_personalized_recommendations",
            "user_id": user_id,
            "is_cold_start_user": is_cold,
            "count": len(results),
            "products": [_serialize_product(r) for r in results],
        }

    def find_similar_or_alternatives(
        self,
        product_id: str,
        in_stock_only: bool = True,
        max_price: float | None = None,
        top_k: int = 4,
    ) -> dict[str, Any]:
        """Return in-stock similar alternatives for a given product ID or title."""
        resolved = self.resolve_product(product_id)
        if not resolved:
            return {
                "tool": "find_similar_or_alternatives",
                "error": f"Product '{product_id}' not found.",
                "products": [],
            }
        alts = self.recommender.find_alternatives(
            product_id=resolved["product_id"],
            in_stock_only=in_stock_only,
            max_price=max_price,
            top_k=top_k,
        )
        return {
            "tool": "find_similar_or_alternatives",
            "source_product": _serialize_product(resolved),
            "count": len(alts),
            "products": [_serialize_product(a) for a in alts],
        }

    def get_product_details(self, product_id_or_title: str) -> dict[str, Any]:
        """Fetch full product details and live inventory status."""
        resolved = self.resolve_product(product_id_or_title)
        if not resolved:
            return {
                "tool": "get_product_details",
                "found": False,
                "error": f"No product matching '{product_id_or_title}' was found in the catalogue.",
            }
        return {
            "tool": "get_product_details",
            "found": True,
            "product": {**_serialize_product(resolved), "description": resolved["description"]},
        }

    def build_outfit_complement(
        self,
        anchor_product_id: str,
        target_categories: list[str] | None = None,
        max_price: float | None = None,
        top_k: int = 4,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Suggest complementary items from other categories matching style, occasion, and season."""
        anchor = self.resolve_product(anchor_product_id)
        if not anchor:
            return {
                "tool": "build_outfit_complement",
                "error": f"Anchor product '{anchor_product_id}' not found.",
                "products": [],
            }

        categories = tuple(target_categories) if target_categories else COMPLEMENTARY_CATEGORIES.get(
            anchor["category"], ("Tops", "Footwear", "Accessories")
        )
        style_query = f"{anchor['primary_style']} {anchor['occasion']} {anchor['season']}".replace("/", " ")
        picks: list[dict[str, Any]] = []
        per_cat = max(1, (top_k + len(categories) - 1) // len(categories))

        for cat in categories:
            if cat == anchor["category"]:
                continue
            cat_recs = self.recommender.recommend(
                user_id=user_id,
                query=style_query,
                filters={
                    "category": cat,
                    "max_price": max_price,
                    "in_stock_only": True,
                    "exclude_product_ids": {anchor["product_id"]},
                },
                top_k=per_cat,
                diversify=True,
            )
            for item in cat_recs:
                item_copy = dict(item)
                item_copy["reasons"] = [
                    f"Pairs well with {anchor['title']} ({anchor['primary_style']}, {anchor['occasion']})",
                    f"In stock ({item['stock_count']} units) at ${item['price']:.2f}",
                ]
                picks.append(_serialize_product(item_copy))
                if len(picks) >= top_k:
                    break
            if len(picks) >= top_k:
                break

        return {
            "tool": "build_outfit_complement",
            "anchor_product": _serialize_product(anchor),
            "count": len(picks),
            "products": picks,
        }

    @staticmethod
    def _coerce_args(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Coerce LLM-supplied arguments to the JSON-schema types (small models often send "120" for 120)."""
        schema = next((t["function"]["parameters"]["properties"] for t in TOOL_SCHEMAS if t["function"]["name"] == tool_name), {})
        clean: dict[str, Any] = {}
        for key, val in args.items():
            if val is None or key not in schema:
                clean[key] = val
                continue
            want = schema[key].get("type")
            try:
                if want == "number":
                    val = float(str(val).replace("$", "").replace(",", "").strip())
                elif want == "integer":
                    val = int(float(str(val).strip()))
                elif want == "boolean" and isinstance(val, str):
                    val = val.strip().lower() in {"true", "1", "yes"}
                elif want == "array" and isinstance(val, str):
                    val = [v.strip() for v in val.strip("[]").replace("'", "").replace('"', "").split(",") if v.strip()]
                elif want == "string" and not isinstance(val, str):
                    val = str(val)
            except (TypeError, ValueError):
                val = None  # drop unusable value instead of crashing the whole turn
            clean[key] = val
        return clean

    def invoke(self, tool_name: str, arguments: dict[str, Any], default_user_id: str | None = None) -> dict[str, Any]:
        """Dispatch a structured tool call by name, tolerating wrong types / extra keys from LLMs."""
        import inspect

        handlers = {
            "search_catalogue": self.search_catalogue,
            "get_personalized_recommendations": self.get_personalized_recommendations,
            "find_similar_or_alternatives": self.find_similar_or_alternatives,
            "get_product_details": self.get_product_details,
            "build_outfit_complement": self.build_outfit_complement,
        }
        handler = handlers.get(tool_name)
        if not handler:
            return {"error": f"Unknown tool '{tool_name}'", "products": []}

        args = self._coerce_args(tool_name, dict(arguments or {}))
        sig = inspect.signature(handler)
        if "user_id" in sig.parameters and default_user_id and args.get("user_id") in (None, "", "GUEST", "USR-XXXX", "user_id"):
            args["user_id"] = default_user_id
        filtered_args = {k: v for k, v in args.items() if k in sig.parameters and v is not None}
        try:
            return handler(**filtered_args)
        except Exception as exc:  # never let a bad LLM tool call crash the chat turn
            return {"tool": tool_name, "error": f"{type(exc).__name__}: {exc}", "products": []}
