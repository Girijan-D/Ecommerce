"""Collaborative filtering recommender (Matrix Factorization SVD + Item-Item CF) for ShopGenius."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


class CollaborativeRecommender:
    """Pure-Python regularized Matrix Factorization (SVD) + Item-Item Cosine CF."""

    def __init__(
        self,
        n_factors: int = 24,
        n_epochs: int = 35,
        lr: float = 0.025,
        reg: float = 0.06,
        seed: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.seed = seed

        self.user_factors: dict[str, list[float]] = {}
        self.item_factors: dict[str, list[float]] = {}
        self.user_bias: dict[str, float] = {}
        self.item_bias: dict[str, float] = {}
        self.global_mean: float = 0.0

        self.user_item_weights: dict[str, dict[str, float]] = defaultdict(dict)
        self.item_norms: dict[str, float] = {}
        self.item_user_weights: dict[str, dict[str, float]] = defaultdict(dict)
        self.popularity_scores: dict[str, float] = {}
        self.user_interaction_counts: dict[str, int] = defaultdict(int)
        self.item_interaction_counts: dict[str, int] = defaultdict(int)

    def fit(
        self,
        interactions: list[dict[str, Any]],
        all_product_ids: list[str],
    ) -> None:
        """Train SVD latent factors and item-item similarity tables from interaction logs."""
        rng = random.Random(self.seed)

        self.user_item_weights = defaultdict(dict)
        self.item_user_weights = defaultdict(dict)
        self.user_interaction_counts = defaultdict(int)
        self.item_interaction_counts = defaultdict(int)

        # Aggregate user-item signal strength (log-scaled cumulative weight + rating boost)
        raw_pair_weights: dict[tuple[str, str], float] = defaultdict(float)
        raw_pop: dict[str, float] = defaultdict(float)

        for event in interactions:
            uid = event["user_id"]
            pid = event["product_id"]
            weight = float(event["weight"])
            rating = event.get("rating")
            bonus = 1.0 if (rating is not None and float(rating) >= 4.0) else 0.0
            signal = weight + bonus

            raw_pair_weights[(uid, pid)] += signal
            raw_pop[pid] += signal
            self.user_interaction_counts[uid] += 1
            self.item_interaction_counts[pid] += 1

        max_pop = max(raw_pop.values()) if raw_pop else 1.0
        self.popularity_scores = {
            pid: round(math.log1p(raw_pop.get(pid, 0.0)) / math.log1p(max_pop), 6)
            for pid in all_product_ids
        }

        observations: list[tuple[str, str, float]] = []
        for (uid, pid), total_w in raw_pair_weights.items():
            # Compress cumulative weight into bounded preference target ~ [1.0, 5.0]
            target = min(5.0, 1.0 + math.log1p(total_w))
            self.user_item_weights[uid][pid] = target
            self.item_user_weights[pid][uid] = target
            observations.append((uid, pid, target))

        # Precompute item norms for item-item cosine CF
        self.item_norms = {}
        for pid, u_map in self.item_user_weights.items():
            self.item_norms[pid] = math.sqrt(sum(v * v for v in u_map.values()))

        if not observations:
            return

        users = sorted(self.user_item_weights.keys())
        items = sorted(self.item_user_weights.keys())
        self.global_mean = sum(val for _, _, val in observations) / len(observations)

        scale = 0.1 / math.sqrt(self.n_factors)
        self.user_factors = {
            u: [rng.uniform(-scale, scale) for _ in range(self.n_factors)] for u in users
        }
        self.item_factors = {
            i: [rng.uniform(-scale, scale) for _ in range(self.n_factors)] for i in items
        }
        self.user_bias = {u: 0.0 for u in users}
        self.item_bias = {i: 0.0 for i in items}

        # SGD matrix factorization
        for _ in range(self.n_epochs):
            rng.shuffle(observations)
            for uid, pid, target in observations:
                pu = self.user_factors[uid]
                qi = self.item_factors[pid]
                dot = sum(pu[f] * qi[f] for f in range(self.n_factors))
                pred = self.global_mean + self.user_bias[uid] + self.item_bias[pid] + dot
                err = target - pred

                self.user_bias[uid] += self.lr * (err - self.reg * self.user_bias[uid])
                self.item_bias[pid] += self.lr * (err - self.reg * self.item_bias[pid])

                for f in range(self.n_factors):
                    u_val = pu[f]
                    i_val = qi[f]
                    pu[f] += self.lr * (err * i_val - self.reg * u_val)
                    qi[f] += self.lr * (err * u_val - self.reg * i_val)

    def has_user_history(self, user_id: str) -> bool:
        """Return True if the user has historical interactions in the CF model."""
        return self.user_interaction_counts.get(user_id, 0) > 0

    def has_item_history(self, product_id: str) -> bool:
        """Return True if the product has historical interactions in the CF model."""
        return self.item_interaction_counts.get(product_id, 0) > 0

    def _svd_score(self, user_id: str, product_id: str) -> float:
        """Predict normalized preference in [0, 1] from Matrix Factorization."""
        if user_id not in self.user_factors or product_id not in self.item_factors:
            return 0.0
        pu = self.user_factors[user_id]
        qi = self.item_factors[product_id]
        dot = sum(a * b for a, b in zip(pu, qi))
        raw = self.global_mean + self.user_bias[user_id] + self.item_bias[product_id] + dot
        # Map [0.5, 5.0] smoothly into [0.0, 1.0]
        return max(0.0, min(1.0, (raw - 0.5) / 4.5))

    def _item_item_score(self, user_id: str, product_id: str) -> tuple[float, str | None]:
        """Compute item-item collaborative similarity and the strongest anchor product_id."""
        u_hist = self.user_item_weights.get(user_id)
        target_users = self.item_user_weights.get(product_id)
        target_norm = self.item_norms.get(product_id, 0.0)
        if not u_hist or not target_users or target_norm == 0.0:
            return 0.0, None

        weighted_sum = 0.0
        sim_sum = 0.0
        best_anchor: str | None = None
        best_contrib = 0.0

        for hist_pid, hist_w in u_hist.items():
            if hist_pid == product_id:
                continue
            hist_users = self.item_user_weights.get(hist_pid)
            hist_norm = self.item_norms.get(hist_pid, 0.0)
            if not hist_users or hist_norm == 0.0:
                continue

            # Sparse dot product over shared users
            if len(hist_users) < len(target_users):
                dot = sum(w * target_users[u] for u, w in hist_users.items() if u in target_users)
            else:
                dot = sum(w * hist_users[u] for u, w in target_users.items() if u in hist_users)
            if dot <= 0.0:
                continue

            sim = dot / (hist_norm * target_norm)
            contrib = sim * hist_w
            weighted_sum += contrib
            sim_sum += sim
            if contrib > best_contrib:
                best_contrib = contrib
                best_anchor = hist_pid

        if sim_sum == 0.0:
            return 0.0, None
        score = max(0.0, min(1.0, (weighted_sum / sim_sum) / 5.0))
        return score, best_anchor

    def score_all_for_user(
        self,
        user_id: str,
        all_product_ids: list[str],
    ) -> tuple[dict[str, float], dict[str, str | None]]:
        """Score all products for a user via blended SVD + Item-Item CF."""
        scores: dict[str, float] = {}
        anchors: dict[str, str | None] = {}

        if not self.has_user_history(user_id):
            return {pid: 0.0 for pid in all_product_ids}, {pid: None for pid in all_product_ids}

        for pid in all_product_ids:
            if not self.has_item_history(pid):
                scores[pid] = 0.0
                anchors[pid] = None
                continue
            svd_s = self._svd_score(user_id, pid)
            ii_s, anchor = self._item_item_score(user_id, pid)
            scores[pid] = round(0.65 * svd_s + 0.35 * ii_s, 6)
            anchors[pid] = anchor

        return scores, anchors

    def save(self, path: Path) -> None:
        """Persist trained CF model factors and metadata to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_factors": self.n_factors,
            "n_epochs": self.n_epochs,
            "lr": self.lr,
            "reg": self.reg,
            "seed": self.seed,
            "global_mean": self.global_mean,
            "user_factors": self.user_factors,
            "item_factors": self.item_factors,
            "user_bias": self.user_bias,
            "item_bias": self.item_bias,
            "popularity_scores": self.popularity_scores,
            "user_interaction_counts": dict(self.user_interaction_counts),
            "item_interaction_counts": dict(self.item_interaction_counts),
        }
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle)
