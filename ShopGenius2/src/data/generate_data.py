"""Deterministic synthetic fashion catalogue, user, and interaction generator for ShopGenius.

Uses Python standard library modules so dataset generation runs reliably in any
Python 3.10+ environment while honoring config.yaml settings and fixed seeds.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SubcategorySpec:
    """Template metadata for generating realistic products in a subcategory."""

    category: str
    subcategory: str
    item_nouns: tuple[str, ...]
    price_range: tuple[float, float]
    materials: tuple[str, ...]
    occasions: tuple[str, ...]
    size_type: str  # "apparel", "footwear", "one_size"


SUBCATEGORY_SPECS: tuple[SubcategorySpec, ...] = (
    SubcategorySpec(
        category="Tops",
        subcategory="T-Shirts",
        item_nouns=("Crewneck Tee", "Relaxed Cotton Tee", "Ribbed Knit Tee", "Boxy Graphic Tee"),
        price_range=(16.0, 48.0),
        materials=("100% Organic Cotton", "Supima Cotton Jersey", "Cotton-Modal Blend"),
        occasions=("Casual", "Weekend", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Tops",
        subcategory="Shirts",
        item_nouns=("Oxford Button-Down", "Linen Camp Shirt", "Poplin Dress Shirt", "Flannel Overshirt"),
        price_range=(32.0, 89.0),
        materials=("Crisp Cotton Poplin", "Linen-Cotton Blend", "Brushed Cotton Flannel"),
        occasions=("Work", "Casual", "Weekend"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Tops",
        subcategory="Sweaters",
        item_nouns=("Merino Crewneck Sweater", "Cable Knit Pullover", "Lightweight Cardigan", "Mock-Neck Knit"),
        price_range=(45.0, 128.0),
        materials=("Merino Wool Blend", "Combed Cotton Knit", "Recycled Cashmere Blend"),
        occasions=("Work", "Casual", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Tops",
        subcategory="Hoodies",
        item_nouns=("Heavyweight Fleece Hoodie", "Zip-Up Tech Hoodie", "Cropped French Terry Hoodie"),
        price_range=(38.0, 95.0),
        materials=("Heavyweight Cotton Fleece", "French Terry Cotton", "Recycled Poly-Cotton"),
        occasions=("Casual", "Workout", "Weekend"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Bottoms",
        subcategory="Jeans",
        item_nouns=("Slim Straight Jeans", "Relaxed Tapered Denim", "High-Rise Wide-Leg Jeans", "Vintage Wash Jeans"),
        price_range=(48.0, 135.0),
        materials=("Stretch Organic Denim", "Rigid Selvedge Cotton", "Recycled Cotton Denim"),
        occasions=("Casual", "Weekend", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Bottoms",
        subcategory="Trousers",
        item_nouns=("Pleated Tailored Trousers", "Relaxed Wool-Blend Pants", "Ankle Chino Pants", "Drawstring Linen Trousers"),
        price_range=(42.0, 125.0),
        materials=("Tailored Twill Blend", "Stretch Chino Cotton", "Linen-Viscose Blend"),
        occasions=("Work", "Formal", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Bottoms",
        subcategory="Shorts",
        item_nouns=("Tailored Chino Shorts", "Athletic Mesh Shorts", "Linen Drawstring Shorts"),
        price_range=(24.0, 62.0),
        materials=("Breathable Cotton Twill", "Recycled Performance Mesh", "Washed European Linen"),
        occasions=("Casual", "Workout", "Weekend"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Bottoms",
        subcategory="Skirts",
        item_nouns=("Midi Satin Slip Skirt", "Pleated A-Line Skirt", "Denim Midi Skirt"),
        price_range=(36.0, 98.0),
        materials=("Recycled Satin", "Lightweight Crepe", "Stretch Cotton Denim"),
        occasions=("Work", "Casual", "Formal"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Outerwear",
        subcategory="Jackets",
        item_nouns=("Quilted Puffer Jacket", "Water-Resistant Windbreaker", "Classic Denim Jacket", "Suede Bomber Jacket"),
        price_range=(55.0, 185.0),
        materials=("Recycled Ripstop Nylon", "Insulated Poly-Shell", "Organic Cotton Canvas"),
        occasions=("Casual", "Travel", "Weekend"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Outerwear",
        subcategory="Coats",
        item_nouns=("Double-Breasted Wool Coat", "Belted Trench Coat", "Oversized Parka"),
        price_range=(88.0, 245.0),
        materials=("Italian Wool Blend", "Water-Repellent Cotton Gabardine", "Thermal Technical Shell"),
        occasions=("Work", "Formal", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Outerwear",
        subcategory="Blazers",
        item_nouns=("Single-Breasted Tailored Blazer", "Relaxed Linen Blazer", "Structured Knit Blazer"),
        price_range=(68.0, 175.0),
        materials=("Structured Wool Blend", "Breathable Linen Blend", "Ponte Stretch Knit"),
        occasions=("Work", "Formal", "Weekend"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Dresses & Jumpsuits",
        subcategory="Casual Dresses",
        item_nouns=("Tiered Cotton Midi Dress", "Ribbed Knit Tank Dress", "Wrap Linen Sundress"),
        price_range=(38.0, 105.0),
        materials=("Organic Poplin Cotton", "Ribbed Modal Knit", "Soft Linen Blend"),
        occasions=("Casual", "Weekend", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Dresses & Jumpsuits",
        subcategory="Formal Dresses",
        item_nouns=("Pleated Evening Gown", "Tailored Sheath Dress", "Draped Satin Cocktail Dress"),
        price_range=(79.0, 220.0),
        materials=("Silk-Touch Satin", "Structured Crepe", "Chiffon Georgette"),
        occasions=("Formal", "Work"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Dresses & Jumpsuits",
        subcategory="Jumpsuits",
        item_nouns=("Utility Belted Jumpsuit", "Wide-Leg Tailored Jumpsuit", "Soft Jersey Travel Jumpsuit"),
        price_range=(54.0, 138.0),
        materials=("Tencel Lyocell", "Stretch Tailored Crepe", "Cotton Twill"),
        occasions=("Weekend", "Work", "Travel"),
        size_type="apparel",
    ),
    SubcategorySpec(
        category="Footwear",
        subcategory="Sneakers",
        item_nouns=("Minimalist Leather Sneakers", "Cushioned Running Sneakers", "Retro Canvas Low-Tops"),
        price_range=(45.0, 145.0),
        materials=("Full-Grain Leather", "Engineered Knit Mesh", "Organic Cotton Canvas"),
        occasions=("Casual", "Workout", "Travel"),
        size_type="footwear",
    ),
    SubcategorySpec(
        category="Footwear",
        subcategory="Boots",
        item_nouns=("Leather Chelsea Boots", "Lug-Sole Lace-Up Boots", "Suede Ankle Boots"),
        price_range=(75.0, 195.0),
        materials=("Full-Grain Calf Leather", "Waterproof Nubuck", "Treated Suede"),
        occasions=("Casual", "Work", "Weekend"),
        size_type="footwear",
    ),
    SubcategorySpec(
        category="Footwear",
        subcategory="Loafers",
        item_nouns=("Penny Leather Loafers", "Suede Driving Loafers", "Lug-Sole Block Loafers"),
        price_range=(62.0, 155.0),
        materials=("Polished Box Leather", "Soft Goat Suede", "Vegan Microfiber Leather"),
        occasions=("Work", "Formal", "Casual"),
        size_type="footwear",
    ),
    SubcategorySpec(
        category="Footwear",
        subcategory="Sandals",
        item_nouns=("Strappy Leather Sandals", "Contoured Cork Slides", "Block-Heel Dress Sandals"),
        price_range=(28.0, 95.0),
        materials=("Vegetable-Tanned Leather", "Natural Cork & Suede", "Soft Vegan Leather"),
        occasions=("Casual", "Weekend", "Travel"),
        size_type="footwear",
    ),
    SubcategorySpec(
        category="Accessories",
        subcategory="Bags",
        item_nouns=("Structured Leather Tote", "Crossbody Nylon Sling", "Canvas Weekender Duffel"),
        price_range=(29.0, 165.0),
        materials=("Pebbled Full-Grain Leather", "Recycled Ballistic Nylon", "Heavyweight Waxed Canvas"),
        occasions=("Work", "Travel", "Casual"),
        size_type="one_size",
    ),
    SubcategorySpec(
        category="Accessories",
        subcategory="Scarves & Belts",
        item_nouns=("Brushed Wool Scarf", "Reversible Leather Belt", "Silk-Blend Neck Scarf"),
        price_range=(18.0, 68.0),
        materials=("100% Lambswool", "Full-Grain Bridle Leather", "Mulberry Silk Blend"),
        occasions=("Work", "Casual", "Formal"),
        size_type="one_size",
    ),
    SubcategorySpec(
        category="Accessories",
        subcategory="Eyewear & Hats",
        item_nouns=("Acetate Polarized Sunglasses", "Twill Baseball Cap", "Ribbed Merino Beanie"),
        price_range=(19.0, 79.0),
        materials=("Plant-Based Cellulose Acetate", "Organic Brushed Twill", "Extra-Fine Merino Wool"),
        occasions=("Casual", "Weekend", "Travel"),
        size_type="one_size",
    ),
)

STYLE_PROFILES: dict[str, dict[str, Any]] = {
    "minimalist": {
        "brands": ("NordicLine", "AtelierBase"),
        "colors": ("Black", "White", "Cream", "Grey", "Navy", "Beige"),
        "tags": ("minimalist", "capsule", "clean-lines", "versatile"),
        "price_multiplier": 1.05,
        "adjectives": ("sleek", "understated", "streamlined", "modern"),
    },
    "streetwear": {
        "brands": ("UrbanDrift", "MetroPulse"),
        "colors": ("Black", "Charcoal", "Olive", "Cobalt", "Off-White", "Burgundy"),
        "tags": ("streetwear", "relaxed-fit", "urban", "statement"),
        "price_multiplier": 1.0,
        "adjectives": ("oversized", "contemporary", "bold", "street-ready"),
    },
    "athleisure": {
        "brands": ("FlexCore", "AeroStride"),
        "colors": ("Black", "Slate", "Sage", "Navy", "Heather Grey", "Teal"),
        "tags": ("athleisure", "stretch", "breathable", "active"),
        "price_multiplier": 0.95,
        "adjectives": ("lightweight", "moisture-wicking", "flexible", "ergonomic"),
    },
    "formal": {
        "brands": ("AtelierVogue", "SavileModern"),
        "colors": ("Black", "Navy", "Charcoal", "Ivory", "Burgundy", "Camel"),
        "tags": ("formal", "tailored", "office-ready", "structured"),
        "price_multiplier": 1.2,
        "adjectives": ("tailored", "refined", "polished", "sharp"),
    },
    "bohemian": {
        "brands": ("SunWeave", "TerraCraft"),
        "colors": ("Terracotta", "Cream", "Olive", "Mustard", "Denim Blue", "Rust"),
        "tags": ("bohemian", "airy", "artisanal", "relaxed"),
        "price_multiplier": 0.92,
        "adjectives": ("breezy", "textured", "earthy", "effortless"),
    },
    "classic": {
        "brands": ("HeritageThread", "EcoStitch"),
        "colors": ("Navy", "White", "Denim Blue", "Khaki", "Black", "Forest Green"),
        "tags": ("classic", "everyday", "timeless", "durable"),
        "price_multiplier": 0.88,
        "adjectives": ("timeless", "dependable", "everyday", "comfortable"),
    },
}

SEASONS = ("Spring/Summer", "Fall/Winter", "All-Season")
APPAREL_SIZES = ("XS", "S", "M", "L", "XL")
FOOTWEAR_SIZES = ("7", "8", "9", "10", "11")
BUDGET_TIERS = ("budget", "mid", "premium")
BUDGET_TIER_WEIGHTS = (0.35, 0.45, 0.20)


def _parse_scalar(raw: str) -> Any:
    """Parse a simple YAML scalar value without requiring PyYAML."""
    val = raw.strip()
    if val.startswith('"') and val.endswith('"'):
        return val[1:-1]
    if val.startswith("'") and val.endswith("'"):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        return [_parse_scalar(item) for item in inner.split(",")] if inner else []
    if val.lower() in {"true", "false"}:
        return val.lower() == "true"
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def load_config(config_path: Path) -> dict[str, Any]:
    """Load config.yaml using PyYAML if installed, or a built-in minimal YAML parser."""
    try:
        import yaml  # type: ignore

        with config_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    except ImportError:
        root: dict[str, Any] = {}
        stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
        with config_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.split("#", 1)[0].rstrip()
                if not stripped.strip():
                    continue
                indent = len(stripped) - len(stripped.lstrip(" "))
                key, _, rest = stripped.lstrip(" ").partition(":")
                key = key.strip()
                rest = rest.strip()
                while len(stack) > 1 and stack[-1][0] >= indent:
                    stack.pop()
                parent = stack[-1][1]
                if rest == "":
                    child: dict[str, Any] = {}
                    parent[key] = child
                    stack.append((indent, child))
                else:
                    parent[key] = _parse_scalar(rest)
        return root


def _choose_sizes(rng: random.Random, size_type: str, in_stock: bool) -> str:
    """Return pipe-delimited available sizes or 'None' when out of stock."""
    if not in_stock:
        return "None"
    if size_type == "one_size":
        return "One Size"
    pool = APPAREL_SIZES if size_type == "apparel" else FOOTWEAR_SIZES
    count = rng.randint(3, len(pool))
    selected = sorted(rng.sample(pool, count), key=lambda val: pool.index(val))
    return "|".join(selected)


def _assign_season(subcategory: str, rng: random.Random) -> str:
    """Pick a plausible season based on the product subcategory."""
    if subcategory in {"Coats", "Sweaters", "Boots"}:
        return rng.choices(["Fall/Winter", "All-Season"], weights=[0.75, 0.25], k=1)[0]
    if subcategory in {"Shorts", "Sandals", "Casual Dresses"}:
        return rng.choices(["Spring/Summer", "All-Season"], weights=[0.75, 0.25], k=1)[0]
    return rng.choices(SEASONS, weights=[0.25, 0.25, 0.50], k=1)[0]


def generate_products(cfg: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Generate a deterministic fashion product catalogue with cold-start and out-of-stock slices."""
    ds_cfg = cfg["dataset"]
    num_products = int(ds_cfg["num_products"])
    num_cold_products = int(ds_cfg["num_cold_start_products"])
    num_out_of_stock = int(ds_cfg["num_out_of_stock_products"])

    date_start = datetime.fromisoformat(ds_cfg["date_start"])
    date_end = datetime.fromisoformat(ds_cfg["date_end"])
    total_days = (date_end - date_start).days

    style_names = tuple(STYLE_PROFILES.keys())
    out_of_stock_indices = set(
        rng.sample(range(0, num_products - num_cold_products), num_out_of_stock)
    )

    products: list[dict[str, Any]] = []
    for idx in range(num_products):
        spec = SUBCATEGORY_SPECS[idx % len(SUBCATEGORY_SPECS)]
        style_key = rng.choice(style_names)
        style = STYLE_PROFILES[style_key]

        brand = rng.choice(style["brands"])
        color = rng.choice(style["colors"])
        noun = rng.choice(spec.item_nouns)
        material = rng.choice(spec.materials)
        occasion = rng.choice(spec.occasions)
        adjective = rng.choice(style["adjectives"])
        season = _assign_season(spec.subcategory, rng)

        raw_price = rng.uniform(*spec.price_range) * float(style["price_multiplier"])
        price = round(max(12.99, round(raw_price) - 0.01), 2)

        is_new_arrival = idx >= (num_products - num_cold_products)
        in_stock = idx not in out_of_stock_indices
        stock_count = rng.randint(5, 84) if in_stock else 0

        if is_new_arrival:
            created_dt = date_end - timedelta(days=rng.randint(0, 13))
            rating_avg = 0.0
            rating_count = 0
        else:
            created_dt = date_start + timedelta(days=rng.randint(0, max(1, total_days - 45)))
            rating_avg = round(rng.uniform(3.6, 4.95), 2)
            rating_count = rng.randint(4, 139)

        extra_tags = rng.sample(style["tags"], 2)
        tag_list = list(
            dict.fromkeys([style_key, occasion.lower(), season.lower().split("/")[0], *extra_tags])
        )
        style_tags = "|".join(tag_list)

        title = f"{brand} {adjective.title()} {color} {noun}"
        description = (
            f"Crafted from {material.lower()}, this {adjective} {noun.lower()} in {color.lower()} "
            f"brings a {style_key} aesthetic suited for {occasion.lower()} wear during {season.lower()} weather. "
            f"Designed by {brand} for versatile pairing across everyday outfits."
        )

        products.append(
            {
                "product_id": f"PROD-{idx + 1:04d}",
                "title": title,
                "category": spec.category,
                "subcategory": spec.subcategory,
                "brand": brand,
                "price": price,
                "currency": "USD",
                "sizes_available": _choose_sizes(rng, spec.size_type, in_stock),
                "color": color,
                "season": season,
                "material": material,
                "occasion": occasion,
                "primary_style": style_key,
                "style_tags": style_tags,
                "stock_count": stock_count,
                "in_stock": in_stock,
                "is_new_arrival": is_new_arrival,
                "rating_avg": rating_avg,
                "rating_count": rating_count,
                "description": description,
                "created_at": created_dt.strftime("%Y-%m-%d"),
            }
        )

    return products


def generate_users(cfg: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Generate synthetic shopper profiles without PII or sensitive personal attributes."""
    ds_cfg = cfg["dataset"]
    num_users = int(ds_cfg["num_users"])
    num_cold_users = int(ds_cfg["num_cold_start_users"])
    date_start = datetime.fromisoformat(ds_cfg["date_start"])
    date_end = datetime.fromisoformat(ds_cfg["date_end"])
    total_days = (date_end - date_start).days

    style_names = tuple(STYLE_PROFILES.keys())
    categories = sorted({spec.category for spec in SUBCATEGORY_SPECS})

    users: list[dict[str, Any]] = []
    for idx in range(num_users):
        is_cold_start = idx >= (num_users - num_cold_users)
        pref_styles = "|".join(rng.sample(style_names, 2))
        pref_categories = "|".join(rng.sample(categories, rng.randint(2, 3)))
        budget_tier = rng.choices(BUDGET_TIERS, weights=BUDGET_TIER_WEIGHTS, k=1)[0]

        if is_cold_start:
            signup_dt = date_end - timedelta(days=rng.randint(0, 6))
        else:
            signup_dt = date_start + timedelta(days=rng.randint(0, max(1, total_days - 30)))

        users.append(
            {
                "user_id": f"USR-{idx + 1:04d}",
                "preferred_styles": pref_styles,
                "preferred_categories": pref_categories,
                "budget_tier": budget_tier,
                "preferred_size_apparel": rng.choice(APPAREL_SIZES),
                "preferred_size_footwear": rng.choice(FOOTWEAR_SIZES),
                "is_cold_start": is_cold_start,
                "signup_date": signup_dt.strftime("%Y-%m-%d"),
            }
        )

    return users


def _budget_score(price: float, tier: str) -> float:
    """Score how well a product price fits a user's synthetic budget tier."""
    if tier == "budget":
        return 1.2 if price <= 45.0 else (0.4 if price <= 75.0 else 0.08)
    if tier == "mid":
        return 1.2 if 30.0 <= price <= 115.0 else 0.45
    return 1.2 if price >= 70.0 else 0.55


def generate_interactions(
    cfg: dict[str, Any],
    products: list[dict[str, Any]],
    users: list[dict[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate affinity-driven user-item interactions for active users and established items."""
    ds_cfg = cfg["dataset"]
    weights_cfg = cfg["recommender"]["interaction_weights"]
    date_end = datetime.fromisoformat(ds_cfg["date_end"])

    min_int = int(ds_cfg["min_interactions_per_active_user"])
    max_int = int(ds_cfg["max_interactions_per_active_user"])

    eligible_products = [p for p in products if not p["is_new_arrival"]]
    active_users = [u for u in users if not u["is_cold_start"]]
    pop_boost = [rng.uniform(0.85, 1.35) for _ in eligible_products]

    interactions: list[dict[str, Any]] = []
    interaction_counter = 1

    for user in active_users:
        user_styles = set(user["preferred_styles"].split("|"))
        user_cats = set(user["preferred_categories"].split("|"))
        budget_tier = user["budget_tier"]
        signup_dt = datetime.fromisoformat(user["signup_date"])
        active_span = max(7, (date_end - signup_dt).days)

        affinities: list[float] = []
        for p_idx, prod in enumerate(eligible_products):
            style_match = 2.6 if prod["primary_style"] in user_styles else 0.35
            cat_match = 1.6 if prod["category"] in user_cats else 0.45
            price_fit = _budget_score(float(prod["price"]), budget_tier)
            affinities.append((style_match * cat_match * price_fit) * pop_boost[p_idx])

        max_aff = max(affinities) if affinities else 1.0
        n_events = rng.randint(min_int, max_int)
        chosen_indices = rng.choices(range(len(eligible_products)), weights=affinities, k=n_events)

        for p_idx in chosen_indices:
            prod = eligible_products[p_idx]
            rel_aff = affinities[p_idx] / max_aff if max_aff > 0 else 0.5

            if rel_aff > 0.55:
                event_type = rng.choices(
                    ["view", "click", "add_to_cart", "purchase"],
                    weights=[0.20, 0.25, 0.25, 0.30],
                    k=1,
                )[0]
            elif rel_aff > 0.25:
                event_type = rng.choices(
                    ["view", "click", "add_to_cart", "purchase"],
                    weights=[0.40, 0.32, 0.18, 0.10],
                    k=1,
                )[0]
            else:
                event_type = rng.choices(
                    ["view", "click", "add_to_cart", "purchase"],
                    weights=[0.65, 0.25, 0.08, 0.02],
                    k=1,
                )[0]

            rating: Any = ""
            if event_type == "purchase":
                if rel_aff > 0.35:
                    rating = rng.choices([3.0, 4.0, 5.0], weights=[0.12, 0.38, 0.50], k=1)[0]
                else:
                    rating = rng.choices([2.0, 3.0, 4.0], weights=[0.25, 0.45, 0.30], k=1)[0]
            elif event_type == "add_to_cart" and rng.random() < 0.25:
                rating = rng.choices([3.0, 4.0, 5.0], weights=[0.25, 0.45, 0.30], k=1)[0]

            ts = signup_dt + timedelta(
                days=rng.randint(0, active_span),
                hours=rng.randint(0, 23),
                minutes=rng.randint(0, 59),
            )

            interactions.append(
                {
                    "interaction_id": f"INT-{interaction_counter:06d}",
                    "user_id": user["user_id"],
                    "product_id": prod["product_id"],
                    "event_type": event_type,
                    "weight": float(weights_cfg[event_type]),
                    "rating": rating,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            interaction_counter += 1

    interactions.sort(key=lambda row: row["timestamp"])
    return interactions


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of uniform dictionaries to a UTF-8 CSV file."""
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_generation(project_root: Path) -> dict[str, Any]:
    """Run full synthetic dataset generation and write CSV/JSON outputs."""
    cfg = load_config(project_root / "config.yaml")
    seed = int(cfg["project"]["random_seed"])
    rng = random.Random(seed)

    output_dir = project_root / cfg["dataset"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    products = generate_products(cfg, rng)
    users = generate_users(cfg, rng)
    interactions = generate_interactions(cfg, products, users, rng)

    _write_csv(output_dir / "products.csv", products)
    with (output_dir / "products.json").open("w", encoding="utf-8") as handle:
        json.dump(products, handle, indent=2)
    _write_csv(output_dir / "users.csv", users)
    _write_csv(output_dir / "interactions.csv", interactions)

    summary = {
        "random_seed": seed,
        "products_count": len(products),
        "in_stock_count": sum(1 for p in products if p["in_stock"]),
        "out_of_stock_count": sum(1 for p in products if not p["in_stock"]),
        "new_arrival_cold_start_count": sum(1 for p in products if p["is_new_arrival"]),
        "users_count": len(users),
        "cold_start_users_count": sum(1 for u in users if u["is_cold_start"]),
        "interactions_count": len(interactions),
        "categories": dict(Counter(p["category"] for p in products)),
        "event_types": dict(Counter(i["event_type"] for i in interactions)),
    }
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    stats = run_generation(root)
    print(json.dumps(stats, indent=2))
