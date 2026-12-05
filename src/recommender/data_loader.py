"""Shared data and configuration loading helpers for ShopGenius."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.data.generate_data import load_config


def get_project_root() -> Path:
    """Return the ShopGenius repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_project_config(project_root: Path | None = None) -> dict[str, Any]:
    """Load config.yaml from the project root."""
    root = project_root or get_project_root()
    return load_config(root / "config.yaml")


def load_products(data_dir: Path) -> list[dict[str, Any]]:
    """Load products from products.json with normalized Python types."""
    with (data_dir / "products.json").open("r", encoding="utf-8") as handle:
        products = json.load(handle)
    for item in products:
        item["price"] = float(item["price"])
        item["stock_count"] = int(item["stock_count"])
        item["in_stock"] = bool(item["in_stock"])
        item["is_new_arrival"] = bool(item["is_new_arrival"])
        item["rating_avg"] = float(item["rating_avg"])
        item["rating_count"] = int(item["rating_count"])
        item["sizes_list"] = (
            [] if item["sizes_available"] == "None" else item["sizes_available"].split("|")
        )
        item["tags_list"] = item["style_tags"].split("|")
    return products


def load_users(data_dir: Path) -> dict[str, dict[str, Any]]:
    """Load synthetic user profiles keyed by user_id."""
    users: dict[str, dict[str, Any]] = {}
    with (data_dir / "users.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            users[row["user_id"]] = {
                "user_id": row["user_id"],
                "preferred_styles": row["preferred_styles"].split("|"),
                "preferred_categories": row["preferred_categories"].split("|"),
                "budget_tier": row["budget_tier"],
                "preferred_size_apparel": row["preferred_size_apparel"],
                "preferred_size_footwear": row["preferred_size_footwear"],
                "is_cold_start": row["is_cold_start"] == "True",
                "signup_date": row["signup_date"],
            }
    return users


def load_interactions(data_dir: Path) -> list[dict[str, Any]]:
    """Load chronological user-item interactions with typed fields."""
    interactions: list[dict[str, Any]] = []
    with (data_dir / "interactions.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            interactions.append(
                {
                    "interaction_id": row["interaction_id"],
                    "user_id": row["user_id"],
                    "product_id": row["product_id"],
                    "event_type": row["event_type"],
                    "weight": float(row["weight"]),
                    "rating": float(row["rating"]) if row["rating"] else None,
                    "timestamp": row["timestamp"],
                }
            )
    return interactions
