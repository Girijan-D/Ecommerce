"""Threaded REST API and static storefront server for ShopGenius."""

from __future__ import annotations

import json
import mimetypes
import sys
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import AgentState, ShopGeniusAgent
from src.recommender.content_based import matches_filters


UI_DIR = PROJECT_ROOT / "src" / "ui"


class ShopGeniusService:
    """Thread-safe service wrapping the hybrid recommender and multi-turn agent sessions."""

    def __init__(self) -> None:
        self.agent = ShopGeniusAgent(project_root=PROJECT_ROOT)
        self.recommender = self.agent.recommender
        self._sessions: dict[str, AgentState] = {}
        self._lock = threading.Lock()

    def get_health(self) -> dict[str, Any]:
        """Return runtime status, active LLM backend, and catalogue stats."""
        return {
            "status": "ok",
            "project": self.agent.cfg["project"]["name"],
            "version": self.agent.cfg["project"]["version"],
            "provider": self.agent.effective_provider(),
            "configured_provider": self.agent.provider_pref,
            "ollama": self.agent.ollama_status() if self.agent.provider_pref in {"ollama", "auto"} else None,
            "prompt_version": self.agent.cfg.get("agent", {}).get("prompt_version", "v1.0.0"),
            "products_count": len(self.recommender.products),
            "users_count": len(self.recommender.users),
            "embedding_backend": self.recommender.content_model.embedding_backend,
        }

    def list_demo_users(self) -> list[dict[str, Any]]:
        """Return curated sample personas (returning, cold-start, and guest) plus full user list."""
        users = list(self.recommender.users.values())
        returning = [u for u in users if not u["is_cold_start"]]
        cold = [u for u in users if u["is_cold_start"]]

        # Surface diverse personas first for easy live-demo switching
        featured_ids = ["USR-0001", "USR-0004", "USR-0009", "USR-0166", "USR-0170"]
        featured_map = {u["user_id"]: u for u in users if u["user_id"] in featured_ids}
        ordered = [featured_map[uid] for uid in featured_ids if uid in featured_map]
        seen = set(featured_ids)

        for group in (returning[:15], cold[:10]):
            for u in group:
                if u["user_id"] not in seen:
                    ordered.append(u)
                    seen.add(u["user_id"])

        enriched: list[dict[str, Any]] = []
        for u in ordered:
            uid = u["user_id"]
            n_hist = len(self.recommender.user_history.get(uid, []))
            enriched.append(
                {
                    **u,
                    "interaction_count": n_hist,
                    "label": (
                        f"{uid} • Cold-Start ({u['budget_tier']}, {', '.join(u['preferred_styles'])})"
                        if u["is_cold_start"]
                        else f"{uid} • Returning ({n_hist} events, {u['budget_tier']}, {', '.join(u['preferred_styles'])})"
                    ),
                }
            )
        return enriched

    def recommend(
        self,
        user_id: str | None = None,
        query: str | None = None,
        category: str | None = None,
        max_price: float | None = None,
        in_stock_only: bool = False,
        top_k: int = 12,
    ) -> dict[str, Any]:
        """Return personalized storefront recommendations."""
        uid = None if (not user_id or user_id == "GUEST") else user_id
        filters: dict[str, Any] = {"in_stock_only": in_stock_only}
        if category and category != "All":
            filters["category"] = category
        if max_price is not None:
            filters["max_price"] = max_price

        items = self.recommender.recommend(
            user_id=uid,
            query=query,
            filters=filters,
            top_k=top_k,
            exclude_seen=False,
            diversify=True,
        )
        return {
            "user_id": user_id or "GUEST",
            "count": len(items),
            "products": items,
        }

    def list_products(
        self,
        query: str | None = None,
        category: str | None = None,
        max_price: float | None = None,
        in_stock_only: bool = False,
        limit: int = 40,
    ) -> dict[str, Any]:
        """Browse or search catalogue products."""
        filters: dict[str, Any] = {"in_stock_only": in_stock_only}
        if category and category != "All":
            filters["category"] = category
        if max_price is not None:
            filters["max_price"] = max_price

        if query and query.strip():
            items = self.recommender.content_model.search(query=query.strip(), filters=filters, top_k=limit)
        else:
            items = [p for p in self.recommender.products if matches_filters(p, filters)][:limit]

        return {"count": len(items), "products": items}

    def get_product_with_alternatives(self, product_id: str) -> dict[str, Any] | None:
        """Fetch product specs and similar in-stock items."""
        prod = self.recommender.products_by_id.get(product_id.upper())
        if not prod:
            return None
        alts = self.recommender.find_alternatives(prod["product_id"], in_stock_only=True, top_k=4)
        return {"product": prod, "alternatives": alts}

    def chat(
        self,
        message: str,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Process one conversational shopping turn within a persistent session."""
        sid = session_id or str(uuid.uuid4())
        uid = None if (not user_id or user_id == "GUEST") else user_id

        with self._lock:
            state = self._sessions.get(sid)
            if state is None or state.user_id != uid:
                state = AgentState(user_id=uid)
            response, updated_state = self.agent.chat(message, state)
            self._sessions[sid] = updated_state

        return {
            "session_id": sid,
            "user_id": user_id or "GUEST",
            "reply": response.reply,
            "products": response.products,
            "tool_trace": response.tool_trace,
            "constraints": response.constraints,
            "provider_used": response.provider_used,
            "prompt_version": response.prompt_version,
            "clarification_asked": response.clarification_asked,
            "guardrail_triggered": response.guardrail_triggered,
            "fallback_reason": response.fallback_reason,
            "latency_ms": response.latency_ms,
            "history": updated_state.messages,
        }

    def reset_session(self, session_id: str | None, user_id: str | None = None) -> dict[str, Any]:
        """Clear conversation history and constraints for a session."""
        sid = session_id or str(uuid.uuid4())
        uid = None if (not user_id or user_id == "GUEST") else user_id
        with self._lock:
            self._sessions[sid] = AgentState(user_id=uid)
        return {"session_id": sid, "reset": True}


class ShopGeniusHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving JSON API routes and storefront static files."""

    service: ShopGeniusService

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal logs concise
        return

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(file_path))
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(self.service.get_health())
            return

        if path == "/api/users":
            self._send_json({"users": self.service.list_demo_users()})
            return

        if path == "/api/recommend":
            user_id = qs.get("user_id", [None])[0]
            query = qs.get("query", [None])[0]
            category = qs.get("category", [None])[0]
            max_price_raw = qs.get("max_price", [None])[0]
            max_price = float(max_price_raw) if max_price_raw else None
            in_stock_only = qs.get("in_stock_only", ["false"])[0].lower() == "true"
            top_k = int(qs.get("top_k", ["12"])[0])
            self._send_json(
                self.service.recommend(
                    user_id=user_id,
                    query=query,
                    category=category,
                    max_price=max_price,
                    in_stock_only=in_stock_only,
                    top_k=top_k,
                )
            )
            return

        if path == "/api/products":
            query = qs.get("query", [None])[0]
            category = qs.get("category", [None])[0]
            max_price_raw = qs.get("max_price", [None])[0]
            max_price = float(max_price_raw) if max_price_raw else None
            in_stock_only = qs.get("in_stock_only", ["false"])[0].lower() == "true"
            limit = int(qs.get("limit", ["40"])[0])
            self._send_json(
                self.service.list_products(
                    query=query,
                    category=category,
                    max_price=max_price,
                    in_stock_only=in_stock_only,
                    limit=limit,
                )
            )
            return

        if path.startswith("/api/products/"):
            pid = path.removeprefix("/api/products/").strip("/")
            detail = self.service.get_product_with_alternatives(pid)
            if not detail:
                self._send_json({"error": f"Product '{pid}' not found"}, HTTPStatus.NOT_FOUND)
            else:
                self._send_json(detail)
            return

        # Static storefront assets
        if path in {"/", "/index.html"}:
            self._send_file(UI_DIR / "index.html")
            return

        safe_rel = path.lstrip("/")
        candidate = (UI_DIR / safe_rel).resolve()
        if str(candidate).startswith(str(UI_DIR.resolve())) and candidate.exists():
            self._send_file(candidate)
            return

        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/chat":
            message = str(body.get("message", "")).strip()
            if not message:
                self._send_json({"error": "'message' is required"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                result = self.service.chat(
                    message=message,
                    user_id=body.get("user_id"),
                    session_id=body.get("session_id"),
                )
            except Exception as exc:  # surface a clean JSON error to the UI instead of a dropped connection
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json(result)
            return

        if path == "/api/chat/reset":
            result = self.service.reset_session(
                session_id=body.get("session_id"),
                user_id=body.get("user_id"),
            )
            self._send_json(result)
            return

        self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    service = ShopGeniusService()

    class BoundHandler(ShopGeniusHTTPHandler):
        pass

    BoundHandler.service = service
    return ThreadingHTTPServer((host, port), BoundHandler)


def main() -> None:
    host = "127.0.0.1"
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = create_server(host=host, port=port)
    agent = server.RequestHandlerClass.service.agent
    if agent.provider_pref in {"ollama", "auto"}:
        threading.Thread(target=agent.warmup, daemon=True).start()
    print(f"ShopGenius Storefront & API running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ShopGenius server.")
        server.server_close()


if __name__ == "__main__":
    main()
