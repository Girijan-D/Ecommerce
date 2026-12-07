# ShopGenius — Cold-Start Strategy & Hybrid Blending Documentation

**Implementation:** `src/recommender/hybrid.py`, `src/recommender/content_based.py`, `src/recommender/collaborative.py`

---

## 1. Hybrid Formulation (Adaptive Switching + Weighted Blend)

Following Burke’s hybrid taxonomy, ShopGenius uses an **adaptive weighted-switching hybrid** that combines:
- **Content-Based Score ($S_{\text{cb}}$):** Cosine similarity over sublinear TF-IDF product text vectors (with optional Gemini dense embeddings) built from `title`, `category`, `subcategory`, `brand`, `color`, `material`, `occasion`, `season`, `style_tags`, and `description`.
- **Collaborative Filtering Score ($S_{\text{cf}}$):** Blended regularized Matrix Factorization (SVD via SGD) and Item-Item Cosine Collaborative Filtering trained on weighted interaction events (`view=1.0`, `click=2.0`, `add_to_cart=3.5`, `purchase=5.0`).
- **Smoothed Popularity ($S_{\text{pop}}$) & Onboarding Profile Fit ($S_{\text{profile}}$):** Anchors cold-start stability and budget alignment.

$$S_{\text{hybrid}}(u, i) = (1 - w_{\text{pop}})\Big(\alpha(u, i)\cdot S_{\text{cf}}(u, i) + \big(1 - \alpha(u, i)\big)\cdot S_{\text{cb}}(u, i)\Big) + w_{\text{pop}}\cdot S_{\text{pop}}(i) + S_{\text{profile}}(u, i) + B_{\text{new}}(i)$$

---

## 2. New-User Cold-Start Strategy (`0` Historical Interactions)

1. **Switching Gate ($\alpha = 0$):** When `user_id` is anonymous or has `0` events in `interactions.csv` (e.g., `USR-0166`–`USR-0180`), `CollaborativeRecommender.has_user_history(user_id)` returns `False`, forcing $\alpha(u, i) = 0$.
2. **Onboarding Preference Vector:** If a non-sensitive profile exists in `users.csv` (`preferred_styles`, `preferred_categories`, `budget_tier`), `ContentBasedRecommender.score_all_for_user()` converts those preferences into a dense/sparse query vector so recommendations reflect the shopper's stated taste immediately.
3. **Conversational Query Dominance:** Any active chat query is weighted strongly ($2.0\times$) into the user vector, turning the first turn of conversation into an instant personalization signal.
4. **Gradual Ramp-Up:** Once a user accumulates interactions, $\alpha$ ramps linearly up to `hybrid_alpha_default` ($0.55$) over $3 \times \text{cold\_start\_user\_threshold}$ ($9$) interactions.

---

## 3. New-Product Cold-Start Strategy (`is_new_arrival = True`)

1. **Item-Level Switching Gate ($\alpha = 0$):** Newly added items (`PROD-0381`–`PROD-0400`) have `0` historical interactions, so `has_item_history(product_id)` is `False` and $\alpha(u, i)$ automatically drops to `0.0` for those items (preventing missing CF factors from zeroing out their score).
2. **Full Semantic & Attribute Indexing:** Every new arrival is indexed immediately in `ContentBasedRecommender` (`vector_index.json`), allowing it to match natural-language queries, user style vectors, and item-similarity searches right away.
3. **Controlled Exploration Boost ($B_{\text{new}} = 0.07$):** New arrivals receive a small, bounded discovery boost so they are not buried beneath older items with accumulated popularity bias.

---

## 4. Filter-Bubble Mitigation & Explainability

- **Subcategory Diversity Cap:** When browsing without an explicit subcategory filter, `_apply_diversity_rerank` caps repeated subcategories (`max_per_subcategory = 2`) in the top-$K$ feed.
- **Grounded Explanations:** Every recommendation returns 1–3 structured `reasons` explaining *why* it appeared (query match, budget adherence, user style/category fit, CF similar-item anchor, or new-arrival attribute match).
