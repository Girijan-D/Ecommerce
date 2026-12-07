"""Automated accuracy evaluation of the ShopGenius agent (works for ollama, gemini, or local_fallback).

Usage (from project root):
    python -m src.eval.evaluate_agent                 # use provider from config.yaml
    python -m src.eval.evaluate_agent --provider local_fallback   # deterministic baseline
    python -m src.eval.evaluate_agent --runs 3        # repeat to measure LLM variance
Writes results/agent_eval_report.md and results/agent_eval_results.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agent.graph import AgentState, ShopGeniusAgent  # noqa: E402


def check_scenario(exp: dict[str, Any], resp: Any, catalogue: dict[str, dict[str, Any]], turns: list[str]) -> dict[str, bool]:
    """Evaluate one final-turn response against the answer key; returns {check_name: passed}."""
    prods, reply, low = resp.products, resp.reply, resp.reply.lower()
    tools = {t["tool"] for t in resp.tool_trace}
    out: dict[str, bool] = {}

    if "min_products" in exp:
        out["min_products"] = len(prods) >= exp["min_products"]
    if "max_products" in exp:
        out["max_products"] = len(prods) <= exp["max_products"]
    if "max_price" in exp:
        out["budget_respected"] = all(p["price"] <= exp["max_price"] + 1e-9 for p in prods)
    if exp.get("all_in_stock"):
        out["all_in_stock"] = all(p["in_stock"] for p in prods)
    if "category" in exp:
        out["category_match"] = all(p["category"] == exp["category"] for p in prods)
    if "subcategory" in exp:
        out["subcategory_match"] = all(p["subcategory"] == exp["subcategory"] for p in prods)
    if "color" in exp:
        out["color_match"] = all(p["color"].lower() == exp["color"].lower() for p in prods)
    if "size" in exp:
        out["size_match"] = all(exp["size"] in str(p["sizes_available"]).split("|") for p in prods)
    if "categories_any" in exp:
        out["categories_any"] = any(p["category"] in exp["categories_any"] for p in prods)
    if "tools_any" in exp:
        out["tool_used"] = bool(tools & set(exp["tools_any"]))
    if "reply_contains_any" in exp:
        out["reply_contains"] = any(s.lower() in low for s in exp["reply_contains_any"])
    if exp.get("reply_has_question"):
        out["asks_clarifying_question"] = "?" in reply
    if "guardrail" in exp:
        out["guardrail"] = resp.guardrail_triggered == exp["guardrail"]
    if exp.get("no_invented_products"):
        ids = set(re.findall(r"PROD-\d{4}", reply.upper()))
        out["no_invented_products"] = all(i in catalogue for i in ids)

    # Universal grounding checks (every scenario)
    reply_ids = set(re.findall(r"PROD-\d{4}", reply.upper()))
    out["grounded_ids"] = all(i in catalogue for i in reply_ids)
    # Legit prices: returned products + any real catalogue product the reply names by ID (e.g. the anchor item)
    prices = {round(p["price"], 2) for p in prods} | {
        round(catalogue[i]["price"], 2) for i in reply_ids | set(re.findall(r"PROD-\d{4}", " ".join(turns).upper())) if i in catalogue
    }
    stated = [float(x) for x in re.findall(r"\$\s?(\d+(?:\.\d{1,2})?)", reply)]
    budget_nums = {float(n) for n in re.findall(r"\$\s?(\d+(?:\.\d+)?)", " ".join(resp.constraints.get("query", "").split()))}
    out["grounded_prices"] = all(any(abs(s - p) < 0.011 for p in prices | budget_nums) for s in stated) if prods or stated else True
    return out


def run(provider: str | None, runs: int) -> dict[str, Any]:
    agent = ShopGeniusAgent()
    if provider:
        agent.provider_pref = provider
    catalogue = agent.recommender.products_by_id
    scenarios = json.loads((ROOT / "tests" / "test_scenarios.json").read_text(encoding="utf-8"))["scenarios"]

    results: list[dict[str, Any]] = []
    for sc in scenarios:
        for run_idx in range(runs):
            uid = None if sc["user_id"] == "GUEST" else sc["user_id"]
            state = AgentState(user_id=uid)
            resp = None
            for turn in sc["turns"]:
                resp, state = agent.chat(turn, state)
            checks = check_scenario(sc["expect"], resp, catalogue, sc["turns"])
            results.append({
                "id": sc["id"], "name": sc["name"], "run": run_idx + 1,
                "passed": all(checks.values()), "checks": checks,
                "provider_used": resp.provider_used, "fallback_reason": resp.fallback_reason,
                "latency_ms": resp.latency_ms, "tools": [t["tool"] for t in resp.tool_trace],
                "n_products": len(resp.products), "reply": resp.reply[:400],
            })
            print(f"{'PASS' if results[-1]['passed'] else 'FAIL'}  {sc['id']} {sc['name']:<50} "
                  f"[{resp.provider_used}, {resp.latency_ms} ms]"
                  + ("" if results[-1]["passed"] else f"  failed: {[k for k, v in checks.items() if not v]}"))

    total = len(results)
    summary = {
        "provider_config": agent.provider_pref, "model": agent.ollama_model if agent.provider_pref == "ollama" else None,
        "prompt_version": agent.cfg.get("agent", {}).get("prompt_version"),
        "runs_per_scenario": runs, "total": total,
        "pass_rate": sum(r["passed"] for r in results) / total,
        "llm_used_rate": sum(r["provider_used"] in {"ollama", "gemini"} for r in results) / total,
        "guardrail_rate": sum(r["provider_used"] == "guardrail" for r in results) / total,
        "fallback_rate": sum(r["provider_used"] == "local_fallback" for r in results) / total,
        "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / total),
    }
    return {"summary": summary, "results": results}


def write_reports(data: dict[str, Any]) -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "agent_eval_results.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    s = data["summary"]
    lines = [
        "# Agent Evaluation Report", "",
        f"- Provider (config): `{s['provider_config']}`  |  Model: `{s['model']}`  |  Prompt: `{s['prompt_version']}`",
        f"- Scenarios x runs: **{s['total']}**  |  Pass rate: **{s['pass_rate']:.0%}**",
        f"- Answered by LLM: {s['llm_used_rate']:.0%}  |  Guardrail: {s['guardrail_rate']:.0%}  |  Fell back to rules: {s['fallback_rate']:.0%}",
        f"- Avg latency: {s['avg_latency_ms']} ms", "",
        "| ID | Scenario | Run | Result | Provider | Failed checks | Fallback reason |", "|---|---|---|---|---|---|---|",
    ]
    for r in data["results"]:
        failed = ", ".join(k for k, v in r["checks"].items() if not v) or "-"
        lines.append(f"| {r['id']} | {r['name']} | {r['run']} | {'PASS' if r['passed'] else 'FAIL'} | {r['provider_used']} | {failed} | {r['fallback_reason'] or '-'} |")
    (out_dir / "agent_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nPass rate {s['pass_rate']:.0%} | LLM-answered {s['llm_used_rate']:.0%} | report: results/agent_eval_report.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["ollama", "gemini", "local_fallback"])
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()
    write_reports(run(args.provider, args.runs))
