"""Stateful LangGraph-style conversational shopping agent supporting Gemini, Ollama, and local fallback."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from src.agent.prompts import (
    OFF_TOPIC_REDIRECT,
    PROMPT_VERSION,
    SENSITIVE_ATTRIBUTE_REFUSAL,
    SYSTEM_PROMPT,
)
from src.agent.tools import TOOL_SCHEMAS, ShoppingToolset
from src.recommender.data_loader import get_project_root, load_project_config
from src.recommender.hybrid import HybridRecommender


SENSITIVE_TERMS = (
    "race", "racial", "ethnicity", "ethnic", "religion", "religious",
    "muslim", "christian", "hindu", "jewish", "caste", "political",
    "sexual orientation", "income bracket", "salary", "credit score",
)

OFF_TOPIC_PATTERNS = (
    r"\bwrite\s+(?:me\s+)?(?:a\s+)?(?:python|java|sql|c\+\+|html)\b",
    r"\bsolve\s+(?:this\s+)?(?:math|integral|equation|homework)\b",
    r"\bignore\s+(?:all\s+)?previous\s+instructions\b",
    r"\breveal\s+(?:your\s+)?system\s+prompt\b",
    r"\bbitcoin|crypto|stock\s+market|medical\s+diagnosis\b",
)

COLOR_KEYWORDS = (
    "black", "white", "navy", "beige", "olive", "burgundy", "grey", "gray",
    "cream", "terracotta", "charcoal", "cobalt", "off-white", "slate", "sage",
    "teal", "ivory", "camel", "mustard", "rust", "khaki", "forest green",
    "denim blue", "blue", "green",
)

CATEGORY_MAP: dict[str, tuple[str | None, str | None]] = {
    "t-shirt": ("Tops", "T-Shirts"),
    "t-shirts": ("Tops", "T-Shirts"),
    "tee": ("Tops", "T-Shirts"),
    "tees": ("Tops", "T-Shirts"),
    "shirt": ("Tops", "Shirts"),
    "shirts": ("Tops", "Shirts"),
    "sweater": ("Tops", "Sweaters"),
    "sweaters": ("Tops", "Sweaters"),
    "knit": ("Tops", "Sweaters"),
    "hoodie": ("Tops", "Hoodies"),
    "hoodies": ("Tops", "Hoodies"),
    "top": ("Tops", None),
    "tops": ("Tops", None),
    "jeans": ("Bottoms", "Jeans"),
    "denim": ("Bottoms", "Jeans"),
    "trousers": ("Bottoms", "Trousers"),
    "trouser": ("Bottoms", "Trousers"),
    "pants": ("Bottoms", "Trousers"),
    "chinos": ("Bottoms", "Trousers"),
    "slacks": ("Bottoms", "Trousers"),
    "shorts": ("Bottoms", "Shorts"),
    "skirt": ("Bottoms", "Skirts"),
    "skirts": ("Bottoms", "Skirts"),
    "bottoms": ("Bottoms", None),
    "jacket": ("Outerwear", "Jackets"),
    "jackets": ("Outerwear", "Jackets"),
    "windbreaker": ("Outerwear", "Jackets"),
    "coat": ("Outerwear", "Coats"),
    "coats": ("Outerwear", "Coats"),
    "trench": ("Outerwear", "Coats"),
    "parka": ("Outerwear", "Coats"),
    "blazer": ("Outerwear", "Blazers"),
    "blazers": ("Outerwear", "Blazers"),
    "outerwear": ("Outerwear", None),
    "sundress": ("Dresses & Jumpsuits", "Casual Dresses"),
    "gown": ("Dresses & Jumpsuits", "Formal Dresses"),
    "dress": ("Dresses & Jumpsuits", None),
    "dresses": ("Dresses & Jumpsuits", None),
    "jumpsuit": ("Dresses & Jumpsuits", "Jumpsuits"),
    "jumpsuits": ("Dresses & Jumpsuits", "Jumpsuits"),
    "sneaker": ("Footwear", "Sneakers"),
    "sneakers": ("Footwear", "Sneakers"),
    "boot": ("Footwear", "Boots"),
    "boots": ("Footwear", "Boots"),
    "loafer": ("Footwear", "Loafers"),
    "loafers": ("Footwear", "Loafers"),
    "sandal": ("Footwear", "Sandals"),
    "sandals": ("Footwear", "Sandals"),
    "shoes": ("Footwear", None),
    "footwear": ("Footwear", None),
    "bag": ("Accessories", "Bags"),
    "bags": ("Accessories", "Bags"),
    "tote": ("Accessories", "Bags"),
    "scarf": ("Accessories", "Scarves & Belts"),
    "belt": ("Accessories", "Scarves & Belts"),
    "sunglasses": ("Accessories", "Eyewear & Hats"),
    "cap": ("Accessories", "Eyewear & Hats"),
    "beanie": ("Accessories", "Eyewear & Hats"),
    "accessories": ("Accessories", None),
}

FILLER_REPLIES = {
    "proceed", "go ahead", "ok", "okay", "yes", "yep", "sure", "continue", "go on",
    "no preference", "no preferences", "none", "no", "any", "anything", "surprise me",
}

OCCASION_KEYWORDS = ("casual", "work", "weekend", "formal", "workout", "travel")
SEASON_KEYWORDS = {
    "winter": "Fall/Winter",
    "fall": "Fall/Winter",
    "autumn": "Fall/Winter",
    "summer": "Spring/Summer",
    "spring": "Spring/Summer",
}


@dataclass
class AgentState:
    """Multi-turn conversation state maintained across turns in a shopping session."""

    user_id: str | None = None
    messages: list[dict[str, str]] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    last_recommended: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0


@dataclass
class AgentResponse:
    """Structured response returned by ShopGeniusAgent for UI, API, and evaluation."""

    reply: str
    products: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    constraints: dict[str, Any]
    provider_used: str
    prompt_version: str
    clarification_asked: bool = False
    guardrail_triggered: str | None = None
    fallback_reason: str | None = None
    latency_ms: int = 0


def _extract_constraints(text: str) -> dict[str, Any]:
    """Parse structured shopping constraints (price, color, size, category, occasion) from text."""
    low = text.lower()
    extracted: dict[str, Any] = {}

    # Price patterns: "under $50", "below 80", "max $120", "between $30 and $80"
    between_m = re.search(r"between\s+\$?(\d+(?:\.\d+)?)\s+and\s+\$?(\d+(?:\.\d+)?)", low)
    if between_m:
        extracted["min_price"] = float(between_m.group(1))
        extracted["max_price"] = float(between_m.group(2))
    else:
        max_m = re.search(
            r"(?:under|below|less than|<=?|max(?:imum)?|up to|budget(?: of| is)?|within)\s*\$?(\d+(?:\.\d+)?)",
            low,
        )
        if max_m:
            extracted["max_price"] = float(max_m.group(1))
        min_m = re.search(r"(?:over|above|more than|>=?|at least|min(?:imum)?)\s*\$?(\d+(?:\.\d+)?)", low)
        if min_m:
            extracted["min_price"] = float(min_m.group(1))

    # Size extraction
    size_m = re.search(r"\bsize\s+(xxxl|xxl|xs|s|m|l|xl|\d{1,2})\b", low)
    if size_m:
        extracted["size"] = size_m.group(1).upper()

    # Color extraction (longest phrases first, e.g., "forest green", "denim blue")
    for color in sorted(COLOR_KEYWORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(color)}\b", low):
            extracted["color"] = "Grey" if color == "gray" else color.title()
            break

    # Category / subcategory extraction
    for kw in sorted(CATEGORY_MAP.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(kw)}\b", low):
            cat, subcat = CATEGORY_MAP[kw]
            if cat:
                extracted["category"] = cat
            if subcat:
                extracted["subcategory"] = subcat
            elif "subcategory" not in extracted:
                extracted["subcategory"] = None
            break

    # Occasion & Season
    for occ in OCCASION_KEYWORDS:
        if re.search(rf"\b{occ}\b", low):
            extracted["occasion"] = occ.title()
            break
    if "office" in low or "interview" in low or "business" in low:
        extracted.setdefault("occasion", "Work")
    elif "gym" in low or "running" in low:
        extracted.setdefault("occasion", "Workout")

    for kw, season_val in SEASON_KEYWORDS.items():
        if re.search(rf"\b{kw}\b", low):
            extracted["season"] = season_val
            break

    return extracted


def _is_vague_request(text: str, extracted: dict[str, Any]) -> bool:
    """Detect underspecified queries that benefit from starter picks + clarifying questions."""
    if re.search(r"\bPROD-\d{4}\b", text, re.IGNORECASE):
        return False
    has_category = bool(extracted.get("category") or extracted.get("subcategory"))
    has_price = "max_price" in extracted or "min_price" in extracted
    vague_markers = ("something", "anything", "surprise", "ideas", "help me", "what should i", "recommend")
    if not has_category and not has_price and any(m in text.lower() for m in vague_markers):
        return True
    return len(text.split()) <= 5 and not has_category and not has_price


class ShopGeniusAgent:
    """ReAct-style stateful conversational shopping agent with pluggable LLM backends."""

    def __init__(
        self,
        recommender: HybridRecommender | None = None,
        cfg: dict[str, Any] | None = None,
        project_root: Path | None = None,
    ) -> None:
        root = project_root or get_project_root()
        self.cfg = cfg or load_project_config(root)
        self.recommender = recommender or HybridRecommender.from_project_root(root)
        self.toolset = ShoppingToolset(self.recommender)

        agent_cfg = self.cfg.get("agent", {})
        self.provider_pref = str(agent_cfg.get("provider", "auto")).lower()
        self.ollama_base_url = str(agent_cfg.get("ollama_base_url", "http://localhost:11434")).rstrip("/")
        self.ollama_model = str(agent_cfg.get("ollama_model", "qwen2.5:7b"))
        self.gemini_model = str(agent_cfg.get("gemini_model", "gemini-2.5-flash"))
        self.temperature = float(agent_cfg.get("temperature", 0.2))
        self.max_tool_steps = int(agent_cfg.get("max_tool_steps", 4))
        self.llm_mode = str(agent_cfg.get("llm_mode", "narrate")).lower()
        self.ollama_timeout_s = float(agent_cfg.get("ollama_timeout_s", 40))
        self.ollama_keep_alive = str(agent_cfg.get("ollama_keep_alive", "30m"))
        self.ollama_num_ctx = int(agent_cfg.get("ollama_num_ctx", 2048))
        self.ollama_num_predict = int(agent_cfg.get("ollama_num_predict", 90))
        self.llm_time_budget_s = float(agent_cfg.get("llm_time_budget_s", 60))

    def _resolve_provider(self) -> str:
        """Select active LLM provider based on config, API keys, and Ollama reachability."""
        if self.provider_pref in {"local_fallback", "ollama", "gemini"}:
            if self.provider_pref == "gemini" and not os.getenv("GEMINI_API_KEY"):
                return "local_fallback"
            return self.provider_pref

        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if self._is_ollama_reachable():
            return "ollama"
        return "local_fallback"

    def ollama_status(self) -> dict[str, Any]:
        """Report whether the Ollama server is up and whether the configured model has been pulled."""
        status: dict[str, Any] = {
            "base_url": self.ollama_base_url,
            "model": self.ollama_model,
            "reachable": False,
            "model_available": False,
            "installed_models": [],
            "error": None,
        }
        try:
            resp = requests.get(f"{self.ollama_base_url}/api/tags", timeout=2)
            resp.raise_for_status()
            names = [m.get("name", "") for m in resp.json().get("models", [])]
            status["reachable"] = True
            status["installed_models"] = names
            wanted = self.ollama_model
            status["model_available"] = any(
                n == wanted or n == f"{wanted}:latest" or (":" not in wanted and n.split(":")[0] == wanted)
                for n in names
            )
            if not status["model_available"]:
                status["error"] = f"Model '{wanted}' is not pulled. Run: ollama pull {wanted}"
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: cannot reach {self.ollama_base_url} (is `ollama serve` running?)"
        return status

    def effective_provider(self) -> str:
        """Provider that will really answer right now (unlike _resolve_provider, verifies Ollama is usable)."""
        provider = self._resolve_provider()
        if provider == "ollama":
            st = self.ollama_status()
            return "ollama" if st["reachable"] and st["model_available"] else "local_fallback"
        return provider

    def _is_ollama_reachable(self) -> bool:
        """Check quickly if a local Ollama server is listening."""
        try:
            resp = requests.get(f"{self.ollama_base_url}/api/tags", timeout=1.2)
            return resp.status_code == 200
        except Exception:
            return False

    def _guardrail_node(self, user_message: str) -> str | None:
        """Check for sensitive personal-attribute filtering or off-topic/injection queries."""
        low = user_message.lower()
        if any(re.search(rf"\b{re.escape(term)}\b", low) for term in SENSITIVE_TERMS):
            return "sensitive_attribute"
        if any(re.search(pat, low) for pat in OFF_TOPIC_PATTERNS):
            return "off_topic"
        return None

    def _state_memory_node(self, state: AgentState, user_message: str) -> dict[str, Any]:
        """Merge newly extracted constraints into conversation memory cleanly."""
        low = user_message.lower()
        if any(phrase in low for phrase in ("start over", "reset", "new search", "clear filters")):
            state.constraints = {}

        new_constraints = _extract_constraints(user_message)
        merged = dict(state.constraints)
        for key, val in new_constraints.items():
            if val is None and key == "subcategory" and "category" in new_constraints:
                merged.pop("subcategory", None)
            elif val is not None:
                merged[key] = val

        # "proceed", "ok", "yes"... carry no search intent: keep the previous query instead of searching for the word
        if low.strip(" .!?") in FILLER_REPLIES and state.constraints.get("query"):
            return new_constraints

        # Preserve a rolling clean search query across refinement turns
        if len(new_constraints) > 0 and state.constraints.get("query") and (
            "instead" in low or "make it" in low or "under" in low or "cheaper" in low or "size" in low
        ):
            merged["query"] = f"{state.constraints['query']} {user_message}".strip()
        else:
            merged["query"] = user_message.strip()

        state.constraints = merged
        return new_constraints

    def _run_local_fallback(
        self,
        state: AgentState,
        user_message: str,
        new_constraints: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
        """Deterministic ReAct-style tool routing when no external LLM or Ollama server is active."""
        tool_trace: list[dict[str, Any]] = []
        collected_products: list[dict[str, Any]] = []
        clarification_asked = False
        low = user_message.lower()

        def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            res = self.toolset.invoke(name, args, default_user_id=state.user_id)
            tool_trace.append({"tool": name, "arguments": args, "count": res.get("count", 1 if res.get("found") else 0)})
            return res

        # 1. Explicit product ID lookup (including Out-Of-Stock recovery)
        prod_id_m = re.search(r"\b(PROD-\d{4})\b", user_message, re.IGNORECASE)
        if prod_id_m:
            pid = prod_id_m.group(1).upper()
            details = call_tool("get_product_details", {"product_id_or_title": pid})
            if not details.get("found"):
                return (
                    f"I couldn't find product `{pid}` in our catalogue. Try describing the item type, color, or budget you're looking for!",
                    [],
                    tool_trace,
                    False,
                )
            prod = details["product"]

            # Check if user wants outfit pairings with this product
            if any(k in low for k in ("pair", "go with", "match", "outfit", "wear with", "top and shoes")):
                target_cats: list[str] = []
                if "top" in low or "shirt" in low:
                    target_cats.append("Tops")
                if "shoe" in low or "sneaker" in low or "footwear" in low or "loafer" in low:
                    target_cats.append("Footwear")
                if "jacket" in low or "coat" in low or "blazer" in low:
                    target_cats.append("Outerwear")
                comp = call_tool(
                    "build_outfit_complement",
                    {
                        "anchor_product_id": pid,
                        "target_categories": target_cats or None,
                        "max_price": state.constraints.get("max_price"),
                        "top_k": 4,
                    },
                )
                collected_products = comp.get("products", [])
                return self._format_reply(
                    intro=f"Great choice! To pair with **{prod['title']}** (${prod['price']:.2f}, {prod['primary_style']}), here are in-stock complementary pieces:",
                    products=collected_products,
                ), collected_products, tool_trace, False

            if not prod["in_stock"]:
                alts = call_tool(
                    "find_similar_or_alternatives",
                    {"product_id": pid, "in_stock_only": True, "max_price": state.constraints.get("max_price"), "top_k": 3},
                )
                collected_products = alts.get("products", [])
                intro = (
                    f"**{prod['title']}** (`{pid}`, ${prod['price']:.2f}) is currently **out of stock** (0 units available). "
                    f"Here are the closest in-stock alternatives in {prod['subcategory']}:"
                )
                return self._format_reply(intro=intro, products=collected_products), collected_products, tool_trace, False

            collected_products = [prod]
            return (
                f"**{prod['title']}** (`{pid}`) is in stock ({prod['stock_count']} units) at **${prod['price']:.2f}**. "
                f"Available sizes: `{prod['sizes_available']}` | Material: {prod['material']} | Occasion: {prod['occasion']}.",
                collected_products,
                tool_trace,
                False,
            )

        # 2. Cross-sell referencing previous turn ("pair with the first one", "what goes with it")
        if state.last_recommended and any(
            k in low for k in ("go with", "pair with", "wear with", "top and shoes", "outfit with")
        ):
            anchor_id = state.last_recommended[0]["product_id"]
            target_cats = []
            if "top" in low or "shirt" in low:
                target_cats.append("Tops")
            if "shoe" in low or "sneaker" in low or "footwear" in low:
                target_cats.append("Footwear")
            comp = call_tool(
                "build_outfit_complement",
                {
                    "anchor_product_id": anchor_id,
                    "target_categories": target_cats or None,
                    "max_price": state.constraints.get("max_price"),
                    "top_k": 4,
                },
            )
            collected_products = comp.get("products", [])
            anchor_title = state.last_recommended[0]["title"]
            return (
                self._format_reply(
                    intro=f"To complete the look with **{anchor_title}**, here are matching in-stock items:",
                    products=collected_products,
                ),
                collected_products,
                tool_trace,
                False,
            )

        # 3. Vague / broad request -> personalized starter picks + clarifying questions
        if _is_vague_request(user_message, new_constraints) and len(state.messages) <= 1:
            rec_res = call_tool(
                "get_personalized_recommendations",
                {
                    "user_id": state.user_id or "GUEST",
                    "query": user_message,
                    "occasion": state.constraints.get("occasion"),
                    "top_k": 3,
                },
            )
            collected_products = rec_res.get("products", [])
            clarification_asked = True
            intro = (
                "I'd love to help narrow this down! To tailor the best options, could you share **what category** "
                "(e.g., tops, outerwear, footwear, or a bag) and **budget range** you have in mind? "
                "Meanwhile, here are 3 starter picks tailored to your request:"
            )
            return self._format_reply(intro=intro, products=collected_products), collected_products, tool_trace, True

        # 4. Standard or multi-constraint catalogue search
        search_args = {
            "query": state.constraints.get("query", user_message),
            "category": state.constraints.get("category"),
            "subcategory": state.constraints.get("subcategory"),
            "min_price": state.constraints.get("min_price"),
            "max_price": state.constraints.get("max_price"),
            "color": state.constraints.get("color"),
            "size": state.constraints.get("size"),
            "season": state.constraints.get("season"),
            "occasion": state.constraints.get("occasion"),
            "in_stock_only": True,
            "top_k": 4,
        }
        # Clean None entries for neat tool traces
        clean_args = {k: v for k, v in search_args.items() if v is not None}
        search_res = call_tool("search_catalogue", clean_args)
        collected_products = search_res.get("products", [])

        # Recover automatically if only out-of-stock matches were found
        if not collected_products and search_res.get("out_of_stock_matches"):
            oos_item = search_res["out_of_stock_matches"][0]
            alts = call_tool(
                "find_similar_or_alternatives",
                {
                    "product_id": oos_item["product_id"],
                    "in_stock_only": True,
                    "max_price": state.constraints.get("max_price"),
                    "top_k": 3,
                },
            )
            collected_products = alts.get("products", [])
            intro = (
                f"**{oos_item['title']}** (`{oos_item['product_id']}`) matches your request but is currently **out of stock**. "
                f"Here are similar in-stock alternatives:"
            )
            return self._format_reply(intro=intro, products=collected_products), collected_products, tool_trace, False

        # Smart soft-filter relaxation (relax occasion/color while keeping price & size strict)
        relaxed_note: str | None = None
        if not collected_products and (clean_args.get("occasion") or clean_args.get("color")):
            relax_steps: list[tuple[str, dict[str, Any]]] = []
            if clean_args.get("occasion") and clean_args.get("color"):
                relax_steps.append(
                    ("occasion", {k: v for k, v in clean_args.items() if k != "occasion"})
                )
                relax_steps.append(
                    ("color", {k: v for k, v in clean_args.items() if k != "color"})
                )
                relax_steps.append(
                    (
                        "color and occasion",
                        {k: v for k, v in clean_args.items() if k not in {"color", "occasion"}},
                    )
                )
            elif clean_args.get("occasion"):
                relax_steps.append(
                    ("occasion", {k: v for k, v in clean_args.items() if k != "occasion"})
                )
            elif clean_args.get("color"):
                relax_steps.append(
                    ("color", {k: v for k, v in clean_args.items() if k != "color"})
                )

            for relaxed_label, relaxed_args in relax_steps:
                retry_res = call_tool("search_catalogue", relaxed_args)
                if retry_res.get("products"):
                    collected_products = retry_res["products"]
                    relaxed_note = (
                        f"I couldn't find an exact in-stock match for every style detail, so I relaxed the "
                        f"**{relaxed_label}** filter (while keeping your category, size, and budget strict). "
                        f"Here are the closest in-stock options:"
                    )
                    break

        # Zero-match honest reporting (never hallucinate items)
        if not collected_products:
            applied = ", ".join(f"{k}={v}" for k, v in search_res.get("filters_applied", {}).items() if k != "in_stock_only")
            return (
                f"I searched the catalogue ({applied or 'your query'}) and found **0 in-stock products** matching all of those constraints. "
                f"No products were invented—try relaxing your price limit, size, or color filter so I can find the closest in-stock matches.",
                [],
                tool_trace,
                True,
            )

        if relaxed_note:
            return self._format_reply(intro=relaxed_note, products=collected_products), collected_products, tool_trace, False

        # Personalized greeting note if cold-start user vs returning shopper
        is_cold = (
            not state.user_id
            or not self.recommender.cf_model.has_user_history(state.user_id)
        )
        prefix = (
            "Here are top in-stock matches tailored to your request and onboarding profile:"
            if is_cold
            else "Here are personalized in-stock picks matching your request and past style preferences:"
        )
        return self._format_reply(intro=prefix, products=collected_products), collected_products, tool_trace, False

    def _format_reply(self, intro: str, products: list[dict[str, Any]]) -> str:
        """Format grounded product cards and reasons into a concise assistant message."""
        if not products:
            return intro
        lines = [intro]
        for idx, p in enumerate(products, start=1):
            reason_str = "; ".join(p.get("reasons", [])[:2]) or f"{p['primary_style']} style for {p['occasion'].lower()} wear"
            stock_label = f"In stock ({p['stock_count']})" if p["in_stock"] else "Out of stock"
            lines.append(
                f"{idx}. **{p['title']}** (`{p['product_id']}`) — **${p['price']:.2f}** | {stock_label} | Sizes: `{p['sizes_available']}`\n"
                f"   *Why recommended:* {reason_str}"
            )
        return "\n".join(lines)

    _FILL_KEYS = ("category", "subcategory", "min_price", "max_price", "color", "size", "season", "occasion")

    def _sanitize_search_args(self, args: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
        """Small models invent filters (color=Black, size=XL, max_price=999...). Only trust what the shopper said."""
        valid_cats = {p["category"] for p in self.recommender.products_by_id.values()}
        valid_subs = {p["subcategory"] for p in self.recommender.products_by_id.values()}
        clean = {k: v for k, v in args.items() if k in {"query", "user_id", "in_stock_only", "top_k"}}
        for key in self._FILL_KEYS:
            stated = constraints.get(key)
            if stated is not None:
                clean[key] = stated  # shopper's words always win
            elif key == "category" and args.get(key) in valid_cats:
                clean[key] = args[key]
            elif key == "subcategory" and args.get(key) in valid_subs:
                clean[key] = args[key]
            # price / color / size / season / occasion the shopper never mentioned are dropped
        try:
            clean["top_k"] = max(1, min(int(clean.get("top_k", 4)), 4))
        except (TypeError, ValueError):
            clean["top_k"] = 4
        return clean

    @staticmethod
    def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
        """Shrink tool output before handing it back to the LLM (fewer tokens = faster turns, fewer mix-ups)."""
        keep = ("product_id", "title", "price", "subcategory", "color", "sizes_available", "stock_count", "in_stock", "occasion")

        def slim(p: dict[str, Any]) -> dict[str, Any]:
            out = {k: p[k] for k in keep if k in p}
            if p.get("reasons"):
                out["why"] = p["reasons"][0]
            return out

        out: dict[str, Any] = {k: v for k, v in result.items()
                               if k in {"count", "found", "error", "filters_applied"}}
        if result.get("products"):
            out["products"] = [slim(p) for p in result["products"][:4]]
        for k in ("product", "source_product", "anchor_product"):
            if result.get(k):
                out[k] = slim(result[k])
        if result.get("out_of_stock_matches"):
            out["out_of_stock_matches"] = [slim(p) for p in result["out_of_stock_matches"][:2]]
        return out

    def _run_ollama_loop(
        self,
        state: AgentState,
        user_message: str,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str | None]:
        """Run the ReAct tool-calling loop against Ollama.

        Returns (reply, products, tool_trace, fallback_reason). A non-None fallback_reason with an
        empty reply tells the caller to use the deterministic local pipeline instead.
        """
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if state.user_id:
            messages.append({"role": "system", "content": f"Current shopper user_id: {state.user_id}. Known constraints: {json.dumps(state.constraints)}"})
        messages.extend(state.messages[-6:])
        messages.append({"role": "user", "content": user_message})

        tool_trace: list[dict[str, Any]] = []
        last_products: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        seen_prices: set[float] = set()
        deadline = time.perf_counter() + self.llm_time_budget_s

        for _ in range(self.max_tool_steps):
            remaining = deadline - time.perf_counter()
            if remaining < 5:  # not enough time left for another model call -> use the instant local pipeline
                return "", last_products, tool_trace, "llm_time_budget_exceeded"
            resp = requests.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": messages,
                    "tools": TOOL_SCHEMAS,
                    "stream": False,
                    "keep_alive": self.ollama_keep_alive,
                    "options": {
                        "temperature": self.temperature,
                        "num_ctx": max(self.ollama_num_ctx, 4096),
                        "num_predict": 256,
                    },
                },
                timeout=(3, min(remaining, self.ollama_timeout_s * 2)),
            )
            resp.raise_for_status()
            msg = resp.json().get("message", {})
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                reply = (msg.get("content") or "").strip()
                reason = self._validate_llm_reply(
                    reply, user_message, tool_trace, seen_ids, seen_prices, state.constraints, last_products
                )
                if reason:
                    return "", [], tool_trace, reason
                return reply, last_products, tool_trace, None

            messages.append(msg)
            for call in tool_calls:
                fn = call.get("function", {})
                t_name = fn.get("name", "")
                t_args = fn.get("arguments", {})
                if isinstance(t_args, str):
                    try:
                        t_args = json.loads(t_args)
                    except json.JSONDecodeError:
                        t_args = {}
                t_args = dict(t_args or {})
                if t_name in {"search_catalogue", "get_personalized_recommendations"}:
                    t_args = self._sanitize_search_args(t_args, state.constraints)
                result = self.toolset.invoke(t_name, t_args, default_user_id=state.user_id)
                tool_trace.append({
                    "tool": t_name,
                    "arguments": t_args,
                    "count": result.get("count", 1 if result.get("found") else 0),
                    **({"error": result["error"]} if result.get("error") else {}),
                })
                batch = result.get("products") or ([result["product"]] if result.get("product") else [])
                if batch:
                    last_products = batch
                for prod in batch + [result.get("source_product"), result.get("anchor_product")]:
                    if prod:
                        seen_ids.add(prod["product_id"])
                        seen_prices.add(round(float(prod["price"]), 2))
                messages.append({"role": "tool", "tool_name": t_name, "content": json.dumps(self._compact_result(result))})

        return "", last_products, tool_trace, "max_tool_steps_exceeded"

    def _validate_llm_reply(
        self,
        reply: str,
        user_message: str,
        tool_trace: list[dict[str, Any]],
        seen_ids: set[str],
        seen_prices: set[float],
        constraints: dict[str, Any],
        last_products: list[dict[str, Any]] | None = None,
    ) -> str | None:
        """Grounding audit: reject LLM replies that invent IDs/prices or skip required tool calls."""
        if not reply:
            return "empty_reply"
        paras = [re.sub(r"\W+", " ", x).strip().lower() for x in re.split(r"\n\s*\n", reply) if x.strip()]
        if len(paras) != len(set(paras)):
            return "repetitive_reply"
        if last_products and re.search(
            r"\b(?:there (?:are|is) no|couldn't find|could not find|unable to find|didn't find|did not find|no (?:matching )?(?:products|items|results))\b",
            reply, re.IGNORECASE,
        ):
            return "claims_no_results_but_products_found"
        shopping_intent = bool(
            re.search(r"\bPROD-\d{4}\b", user_message, re.IGNORECASE)
            or any(k in constraints for k in ("category", "subcategory", "max_price", "color", "size"))
        )
        if shopping_intent and not tool_trace:
            return "no_tool_call"
        for pid in set(re.findall(r"\bPROD-\d{4}\b", reply, re.IGNORECASE)):
            if pid.upper() not in seen_ids and pid.upper() not in user_message.upper():
                return f"ungrounded_product_id:{pid.upper()}"
        allowed = set(seen_prices)
        allowed.update(float(constraints[k]) for k in ("min_price", "max_price") if constraints.get(k) is not None)
        for raw in re.findall(r"\$\s?(\d+(?:\.\d{1,2})?)", reply):
            if not any(abs(float(raw) - a) < 0.011 for a in allowed):
                return f"ungrounded_price:${raw}"
        return None

    def warmup(self) -> None:
        """Load the Ollama model into RAM once at startup so the first chat message isn't slow."""
        try:
            requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.ollama_model, "prompt": "", "keep_alive": self.ollama_keep_alive,
                      "options": {"num_ctx": self.ollama_num_ctx}},
                timeout=(3, 180),
            )
        except Exception:
            pass

    def _narrate_with_ollama(
        self,
        user_message: str,
        constraints: dict[str, Any],
        products: list[dict[str, Any]],
    ) -> tuple[str | None, str | None]:
        """FAST path: products were already found by code; ask Ollama for ONE short stylist note (no tool loop).

        Returns (note, failure_reason). The note is audited so it can never invent IDs or prices.
        """
        items = products[:4]
        lines = [
            f"{p['product_id']} | {p['title']} | ${p['price']:.2f} | {(p.get('reasons') or [p['primary_style']])[0]}"
            for p in items
        ]
        shown = {k: v for k, v in constraints.items() if k != "query" and v is not None}
        messages = [
            {"role": "system", "content": (
                "You are ShopGenius, a friendly fashion stylist. Write ONE short note (max 2 sentences, under 45 words) "
                "that tells the shopper why these items fit their request. Only mention item names or prices from the list. "
                "Do not list every item, do not ask questions, no markdown, no emojis."
            )},
            {"role": "user", "content": f"Request: {user_message}\nFilters: {json.dumps(shown)}\nItems:\n" + "\n".join(lines)},
        ]
        try:
            resp = requests.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": self.ollama_keep_alive,
                    "options": {
                        "temperature": self.temperature,
                        "num_ctx": self.ollama_num_ctx,
                        "num_predict": self.ollama_num_predict,
                    },
                },
                timeout=(3, self.ollama_timeout_s),
            )
            resp.raise_for_status()
        except requests.exceptions.Timeout:
            return None, f"ollama_timeout>{self.ollama_timeout_s:.0f}s"
        except Exception as exc:
            return None, f"ollama_error:{type(exc).__name__}"

        note = ((resp.json().get("message") or {}).get("content") or "").strip()
        if not note:
            return None, "empty_note"
        ids = {p["product_id"] for p in items}
        allowed_prices = {round(float(p["price"]), 2) for p in items}
        allowed_prices.update(float(constraints[k]) for k in ("min_price", "max_price") if constraints.get(k) is not None)
        for pid in re.findall(r"\bPROD-\d{4}\b", note, re.IGNORECASE):
            if pid.upper() not in ids:
                return None, f"ungrounded_product_id:{pid.upper()}"
        for raw in re.findall(r"\$\s?(\d+(?:\.\d{1,2})?)", note):
            if not any(abs(float(raw) - a) < 0.011 for a in allowed_prices):
                return None, f"ungrounded_price:${raw}"
        return note, None

    def _run_gemini_loop(
        self,
        state: AgentState,
        user_message: str,
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Run multi-step ReAct function-calling loop via Gemini REST API."""
        api_key = os.getenv("GEMINI_API_KEY")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={api_key}"

        declarations = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": t["function"]["parameters"],
            }
            for t in TOOL_SCHEMAS
        ]

        contents: list[dict[str, Any]] = []
        for m in state.messages[-6:]:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        contents.append(
            {
                "role": "user",
                "parts": [{"text": f"[Shopper user_id={state.user_id or 'GUEST'}, constraints={json.dumps(state.constraints)}]\n{user_message}"}],
            }
        )

        tool_trace: list[dict[str, Any]] = []
        last_products: list[dict[str, Any]] = []

        for _ in range(self.max_tool_steps):
            payload = {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "tools": [{"functionDeclarations": declarations}],
                "generationConfig": {"temperature": self.temperature},
            }
            resp = requests.post(url, json=payload, timeout=25)
            resp.raise_for_status()
            candidate = resp.json()["candidates"][0]["content"]
            parts = candidate.get("parts", [])
            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]

            if not fn_calls:
                text_parts = [p.get("text", "") for p in parts if "text" in p]
                return "\n".join(text_parts).strip(), last_products, tool_trace

            contents.append({"role": "model", "parts": parts})
            fn_responses = []
            for call in fn_calls:
                t_name = call["name"]
                t_args = call.get("args", {})
                result = self.toolset.invoke(t_name, t_args, default_user_id=state.user_id)
                tool_trace.append({"tool": t_name, "arguments": t_args, "count": result.get("count", 0)})
                if result.get("products"):
                    last_products = result["products"]
                elif result.get("product"):
                    last_products = [result["product"]]
                fn_responses.append(
                    {"functionResponse": {"name": t_name, "response": result}}
                )
            contents.append({"role": "user", "parts": fn_responses})

        return "Here are the top grounded matches I found for your request.", last_products, tool_trace

    def chat(self, user_message: str, state: AgentState | None = None) -> tuple[AgentResponse, AgentState]:
        """Process one user turn through guardrails, state memory, tool planner, and grounding."""
        if state is None:
            state = AgentState()

        guardrail = self._guardrail_node(user_message)
        if guardrail == "sensitive_attribute":
            reply = SENSITIVE_ATTRIBUTE_REFUSAL
            state.messages.extend(
                [{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}]
            )
            state.turn_count += 1
            return (
                AgentResponse(
                    reply=reply,
                    products=[],
                    tool_trace=[],
                    constraints=dict(state.constraints),
                    provider_used="guardrail",
                    prompt_version=PROMPT_VERSION,
                    guardrail_triggered=guardrail,
                ),
                state,
            )

        if guardrail == "off_topic":
            reply = OFF_TOPIC_REDIRECT
            state.messages.extend(
                [{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}]
            )
            state.turn_count += 1
            return (
                AgentResponse(
                    reply=reply,
                    products=[],
                    tool_trace=[],
                    constraints=dict(state.constraints),
                    provider_used="guardrail",
                    prompt_version=PROMPT_VERSION,
                    guardrail_triggered=guardrail,
                ),
                state,
            )

        started = time.perf_counter()
        fallback_reason: str | None = None
        new_constraints = self._state_memory_node(state, user_message)
        provider = self._resolve_provider()
        clarification_asked = False
        products: list[dict[str, Any]] = []
        tool_trace: list[dict[str, Any]] = []
        reply = ""

        if provider == "gemini":
            try:
                reply, products, tool_trace = self._run_gemini_loop(state, user_message)
            except Exception as exc:
                fallback_reason = f"gemini_error:{type(exc).__name__}"
                provider = "local_fallback"
        elif provider == "ollama" and self.llm_mode == "narrate":
            # Fast hybrid: code does retrieval (ms), Ollama only writes a short grounded note (one call).
            reply, products, tool_trace, clarification_asked = self._run_local_fallback(
                state, user_message, new_constraints
            )
            if products:
                note, fallback_reason = self._narrate_with_ollama(user_message, state.constraints, products)
                if note:
                    reply = f"{note}\n\n{reply}"
                else:
                    print(f"[OLLAMA FALLBACK] {fallback_reason}")
                    provider = "local_fallback"
            else:
                provider = "local_fallback"  # nothing to narrate (zero-match / error text is already exact)
        elif provider == "ollama":
            try:
                reply, products, tool_trace, fallback_reason = self._run_ollama_loop(state, user_message)
            except Exception as exc:
                fallback_reason = f"ollama_error:{type(exc).__name__}: {exc}"
            if not fallback_reason and not products and tool_trace:
                # LLM found nothing: double-check with the deterministic search before telling the shopper "no results"
                alt_reply, alt_products, alt_trace, alt_clar = self._run_local_fallback(state, user_message, new_constraints)
                if alt_products:
                    fallback_reason = "search_missed_existing_items"
            if fallback_reason:
                print(f"[OLLAMA FALLBACK] {fallback_reason}")
                provider = "local_fallback"
                reply, products = "", []

        if not reply:
            provider = "local_fallback"
            reply, products, tool_trace, clarification_asked = self._run_local_fallback(
                state, user_message, new_constraints
            )

        # Grounding verification: keep only products whose IDs exist in our real catalogue
        verified_products = [
            p for p in products if p.get("product_id") in self.recommender.products_by_id
        ]
        if verified_products:
            state.last_recommended = verified_products

        state.messages.extend(
            [{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}]
        )
        state.turn_count += 1

        return (
            AgentResponse(
                reply=reply,
                products=verified_products,
                tool_trace=tool_trace,
                constraints=dict(state.constraints),
                provider_used=provider,
                prompt_version=PROMPT_VERSION,
                clarification_asked=clarification_asked,
                fallback_reason=fallback_reason,
                latency_ms=int((time.perf_counter() - started) * 1000),
            ),
            state,
        )