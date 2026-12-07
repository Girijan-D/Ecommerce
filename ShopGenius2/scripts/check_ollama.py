"""Step-by-step verification that Ollama is correctly connected to the ShopGenius chatbot.

Run from the project root:   python scripts/check_ollama.py
Exit code 0 = every check passed, 1 = at least one failed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.graph import AgentState, ShopGeniusAgent  # noqa: E402
from src.agent.tools import TOOL_SCHEMAS  # noqa: E402

OK, BAD = "[PASS]", "[FAIL]"
failures = 0


def report(ok: bool, label: str, detail: str = "") -> bool:
    global failures
    failures += 0 if ok else 1
    print(f"{OK if ok else BAD} {label}" + (f"  ->  {detail}" if detail else ""))
    return ok


def main() -> int:
    agent = ShopGeniusAgent()
    print(f"Config: provider={agent.provider_pref} | model={agent.ollama_model} | url={agent.ollama_base_url}\n")

    # 1. Server + model
    st = agent.ollama_status()
    if not report(st["reachable"], "Ollama server reachable", st["error"] or ""):
        print("\nStart it with:  ollama serve")
        return 1
    if not report(st["model_available"], f"Model '{agent.ollama_model}' is pulled",
                  st["error"] or f"installed: {', '.join(st['installed_models'])}"):
        return 1

    # 2. Raw chat round-trip
    t0 = time.perf_counter()
    try:
        r = requests.post(f"{agent.ollama_base_url}/api/chat", timeout=180, json={
            "model": agent.ollama_model, "stream": False,
            "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
            "options": {"temperature": 0},
        })
        r.raise_for_status()
        text = r.json()["message"]["content"].strip()
        report(bool(text), "Plain chat round-trip", f"{text[:40]!r} in {time.perf_counter() - t0:.1f}s (first call loads the model)")
    except Exception as exc:
        report(False, "Plain chat round-trip", f"{type(exc).__name__}: {exc}")
        return 1

    # 3. Native tool-calling support
    try:
        r = requests.post(f"{agent.ollama_base_url}/api/chat", timeout=180, json={
            "model": agent.ollama_model, "stream": False, "tools": TOOL_SCHEMAS,
            "messages": [{"role": "user", "content": "Find me black sneakers under $100"}],
            "options": {"temperature": 0},
        })
        r.raise_for_status()
        calls = r.json()["message"].get("tool_calls") or []
        report(bool(calls), "Model emits structured tool calls",
               json.dumps(calls[0]["function"]) if calls else "no tool_calls returned (model may not support tools)")
    except Exception as exc:
        report(False, "Model emits structured tool calls", f"{type(exc).__name__}: {exc}")

    # 4. End-to-end through the real agent
    queries = ["Show me black sneakers under $120", "Is PROD-0013 in stock?"]
    for q in queries:
        resp, _ = agent.chat(q, AgentState(user_id="USR-0001"))
        used_ollama = resp.provider_used == "ollama"
        report(used_ollama, f"Agent end-to-end: {q!r}",
               f"provider={resp.provider_used}, tools={[t['tool'] for t in resp.tool_trace]}, {resp.latency_ms} ms"
               + (f", fell back because: {resp.fallback_reason}" if resp.fallback_reason else ""))

    print(f"\n{'All checks passed - Ollama is connected.' if not failures else f'{failures} check(s) failed.'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
