# ShopGenius — Data Dictionary & Knowledge Base Documentation

**Dataset Type:** 100% Synthetic Fashion E-Commerce Dataset (zero PII, zero sensitive personal attributes)  
**Generator Script:** `src/data/generate_data.py`  
**Validator Script:** `src/data/validate_data.py`  
**Configuration:** `config.yaml` (`RANDOM_SEED = 42`)

---

## 1. Dataset Summary

| Artifact | Path | Row Count | Description |
| :--- | :--- | :---: | :--- |
| Product Catalogue (CSV) | `data/products.csv` | 400 | Fashion items across 6 categories & 21 subcategories |
| Product Catalogue (JSON) | `data/products.json` | 400 | Identical JSON records for vector indexing & API responses |
| User Profiles | `data/users.csv` | 180 | Anonymous synthetic shopper profiles (`USR-0001`–`USR-0180`) |
| Interaction Logs | `data/interactions.csv` | 4,939 | Chronological views, clicks, cart adds, and purchases |
| Summary Metadata | `data/dataset_summary.json` | — | Reproducibility snapshot of counts and distributions |

### Built-In Testing & Cold-Start Slices
- **In-Stock Products:** 375 (`in_stock = True`, `stock_count` 5–84)
- **Out-of-Stock Products:** 25 (`in_stock = False`, `stock_count = 0`; every item verified to have $\ge 2$ in-stock peers in the same `subcategory`)
- **Item Cold-Start (New Arrivals):** 20 (`is_new_arrival = True`, `rating_count = 0`, **0** historical interactions)
- **User Cold-Start (New Shoppers):** 15 (`is_cold_start = True`, **0** historical interactions)
- **Budget Coverage:** 23 in-stock items priced $\le \$30.00$ USD

### Category & Event Distributions
- **Categories:** `Tops` (77), `Bottoms` (76), `Footwear` (76), `Outerwear` (57), `Dresses & Jumpsuits` (57), `Accessories` (57)
- **Interaction Events:** `view` (2,037), `click` (1,319), `add_to_cart` (851), `purchase` (732)

---

## 2. Table Schemas

### 2.1 `products.csv` / `products.json`

| Column | Type | Example | Notes / Constraints |
| :--- | :--- | :--- | :--- |
| `product_id` | string | `PROD-0001` | Unique primary key (`PROD-0001` to `PROD-0400`) |
| `title` | string | `EcoStitch Timeless White Boxy Graphic Tee` | Brand + style adjective + color + item noun |
| `category` | string | `Tops` | Top-level fashion category (6 values) |
| `subcategory` | string | `T-Shirts` | Fine-grained type (21 values) |
| `brand` | string | `EcoStitch` | Synthetic brand mapped to style cluster (12 brands) |
| `price` | float | `18.99` | Retail price in USD (`> 0`) |
| `currency` | string | `USD` | Fixed `USD` |
| `sizes_available` | string | `XS|S|L` | Pipe-delimited sizes (`XS–XL`, `7–11`, `One Size`, or `None` if out of stock) |
| `color` | string | `White` | Primary product color |
| `season` | string | `All-Season` | `Spring/Summer`, `Fall/Winter`, or `All-Season` |
| `material` | string | `Cotton-Modal Blend` | Fabric / material composition |
| `occasion` | string | `Weekend` | `Casual`, `Work`, `Weekend`, `Formal`, `Workout`, `Travel` |
| `primary_style` | string | `classic` | Latent style cluster (`minimalist`, `streetwear`, `athleisure`, `formal`, `bohemian`, `classic`) |
| `style_tags` | string | `classic|weekend|all-season|timeless` | Pipe-delimited tags used in text embeddings & explainability |
| `stock_count` | int | `59` | Inventory count (`0` when `in_stock = False`) |
| `in_stock` | bool | `True` | Availability flag |
| `is_new_arrival` | bool | `False` | `True` for the 20 item cold-start products |
| `rating_avg` | float | `3.98` | Mean rating (`0.0` for new arrivals with 0 ratings) |
| `rating_count` | int | `59` | Number of historical reviews (`0` for new arrivals) |
| `description` | string | — | Natural-language description used for dense vector embeddings |
| `created_at` | date | `2026-06-24` | ISO `YYYY-MM-DD` catalogue addition date |

---

### 2.2 `users.csv`

| Column | Type | Example | Notes / Constraints |
| :--- | :--- | :--- | :--- |
| `user_id` | string | `USR-0001` | Anonymous unique ID (`USR-0001` to `USR-0180`) |
| `preferred_styles` | string | `athleisure|bohemian` | 2 non-sensitive style affinities |
| `preferred_categories` | string | `Footwear|Bottoms|Dresses & Jumpsuits` | 2–3 preferred fashion categories |
| `budget_tier` | string | `premium` | `budget`, `mid`, or `premium` |
| `preferred_size_apparel` | string | `M` | `XS`, `S`, `M`, `L`, or `XL` |
| `preferred_size_footwear` | string | `10` | `7`, `8`, `9`, `10`, or `11` |
| `is_cold_start` | bool | `False` | `True` for the 15 new-user cold-start profiles |
| `signup_date` | date | `2026-03-16` | ISO `YYYY-MM-DD` registration date |

> **Privacy Note:** No names, emails, locations, demographics, age, gender, or financial identifiers exist in `users.csv`.

---

### 2.3 `interactions.csv`

| Column | Type | Example | Notes / Constraints |
| :--- | :--- | :--- | :--- |
| `interaction_id` | string | `INT-001797` | Unique event ID |
| `user_id` | string | `USR-0061` | Foreign key to `users.csv` (excludes cold-start users) |
| `product_id` | string | `PROD-0154` | Foreign key to `products.csv` (excludes new arrivals) |
| `event_type` | string | `add_to_cart` | Funnel event: `view`, `click`, `add_to_cart`, `purchase` |
| `weight` | float | `3.5` | Implicit signal strength (`1.0`, `2.0`, `3.5`, `5.0`) |
| `rating` | float / empty | `4.0` | Explicit rating (1–5 scale) recorded on purchases & selected cart adds |
| `timestamp` | datetime | `2026-01-05 03:02:00` | Chronologically sorted ISO timestamp (`2026-01-01` to `2026-11-30`) |

---

## 3. Synthetic Generation Rules & Reproducibility

1. **Affinity-Driven Sampling (Not Uniform Noise):** For each active user, product sampling weights combine `primary_style` match, `category` match, `budget_tier` price fit, and mild item popularity variation. High-affinity items progress more frequently from `view` to `add_to_cart` and `purchase`, creating realistic collaborative filtering patterns.
2. **Chronological Ordering:** Interactions are generated after each user's `signup_date` and sorted ascending by `timestamp` to support temporal train/test evaluation in Phase 6.
3. **Reproduce or Validate:**
   ```powershell
   python src/data/generate_data.py
   python src/data/validate_data.py
   ```
