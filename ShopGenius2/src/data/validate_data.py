"""Automated data quality and edge-case validator for ShopGenius synthetic datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


REQUIRED_PRODUCT_FIELDS = (
    "product_id",
    "title",
    "category",
    "subcategory",
    "brand",
    "price",
    "currency",
    "sizes_available",
    "color",
    "season",
    "material",
    "occasion",
    "primary_style",
    "style_tags",
    "stock_count",
    "in_stock",
    "is_new_arrival",
    "rating_avg",
    "rating_count",
    "description",
    "created_at",
)

REQUIRED_USER_FIELDS = (
    "user_id",
    "preferred_styles",
    "preferred_categories",
    "budget_tier",
    "preferred_size_apparel",
    "preferred_size_footwear",
    "is_cold_start",
    "signup_date",
)

REQUIRED_INTERACTION_FIELDS = (
    "interaction_id",
    "user_id",
    "product_id",
    "event_type",
    "weight",
    "rating",
    "timestamp",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_dataset(data_dir: Path) -> dict[str, Any]:
    """Validate schema, referential integrity, cold-start isolation, and out-of-stock fallbacks."""
    products = _read_csv(data_dir / "products.csv")
    users = _read_csv(data_dir / "users.csv")
    interactions = _read_csv(data_dir / "interactions.csv")

    errors: list[str] = []

    if len(products) < 200:
        errors.append(f"Expected >= 200 products, got {len(products)}")

    # 1. Schema and null checks
    for idx, row in enumerate(products):
        for field in REQUIRED_PRODUCT_FIELDS:
            if row.get(field, "") == "":
                errors.append(f"products.csv row {idx} missing {field}")
        if float(row["price"]) <= 0:
            errors.append(f"Invalid price in {row['product_id']}")
        stock = int(row["stock_count"])
        in_stock = row["in_stock"] == "True"
        if in_stock and stock <= 0:
            errors.append(f"In-stock item {row['product_id']} has stock_count={stock}")
        if (not in_stock) and stock != 0:
            errors.append(f"Out-of-stock item {row['product_id']} has stock_count={stock}")

    for idx, row in enumerate(users):
        for field in REQUIRED_USER_FIELDS:
            if row.get(field, "") == "":
                errors.append(f"users.csv row {idx} missing {field}")

    product_ids = {row["product_id"] for row in products}
    user_ids = {row["user_id"] for row in users}
    cold_product_ids = {row["product_id"] for row in products if row["is_new_arrival"] == "True"}
    cold_user_ids = {row["user_id"] for row in users if row["is_cold_start"] == "True"}

    if len(product_ids) != len(products):
        errors.append("Duplicate product_id values found")
    if len(user_ids) != len(users):
        errors.append("Duplicate user_id values found")

    # 2. Referential integrity & cold-start isolation
    interaction_users: set[str] = set()
    interaction_products: set[str] = set()
    prev_ts = ""
    for idx, row in enumerate(interactions):
        for field in REQUIRED_INTERACTION_FIELDS:
            if field != "rating" and row.get(field, "") == "":
                errors.append(f"interactions.csv row {idx} missing {field}")
        if row["user_id"] not in user_ids:
            errors.append(f"Orphan user_id {row['user_id']} in interactions")
        if row["product_id"] not in product_ids:
            errors.append(f"Orphan product_id {row['product_id']} in interactions")
        if row["user_id"] in cold_user_ids:
            errors.append(f"Cold-start user {row['user_id']} appeared in interactions")
        if row["product_id"] in cold_product_ids:
            errors.append(f"Cold-start product {row['product_id']} appeared in interactions")
        if row["timestamp"] < prev_ts:
            errors.append("interactions.csv is not sorted chronologically")
        prev_ts = row["timestamp"]
        interaction_users.add(row["user_id"])
        interaction_products.add(row["product_id"])

    # 3. Verify every out-of-stock item has >= 2 in-stock subcategory peers
    oos_without_peers = []
    for row in products:
        if row["in_stock"] == "False":
            peers = [
                p for p in products
                if p["in_stock"] == "True" and p["subcategory"] == row["subcategory"]
            ]
            if len(peers) < 2:
                oos_without_peers.append(row["product_id"])
    if oos_without_peers:
        errors.append(f"Out-of-stock items lacking >=2 in-stock peers: {oos_without_peers}")

    # 4. Budget coverage check
    budget_under_30 = sum(1 for p in products if float(p["price"]) <= 30.0 and p["in_stock"] == "True")
    if budget_under_30 < 10:
        errors.append(f"Expected >= 10 in-stock items <= $30, found {budget_under_30}")

    report = {
        "passed": len(errors) == 0,
        "errors": errors,
        "checks": {
            "products_count": len(products),
            "users_count": len(users),
            "interactions_count": len(interactions),
            "cold_start_users_verified": len(cold_user_ids),
            "cold_start_products_verified": len(cold_product_ids),
            "active_users_with_interactions": len(interaction_users),
            "products_with_interactions": len(interaction_products),
            "in_stock_budget_items_under_30_usd": budget_under_30,
        },
    }
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    result = validate_dataset(root / "data")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
