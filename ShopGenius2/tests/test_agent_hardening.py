"""Regression tests for LLM-robustness fixes (argument coercion, grounding audit)."""

from pathlib import Path

import pytest

from src.agent.graph import ShopGeniusAgent
from src.agent.tools import ShoppingToolset


@pytest.fixture(scope="module")
def agent():
    return ShopGeniusAgent(project_root=Path(__file__).resolve().parents[1])


def test_string_numbers_from_small_llms_do_not_crash(agent):
    res = agent.toolset.invoke("search_catalogue", {"query": "trousers", "max_price": "$120", "top_k": "3", "junk": 1})
    assert "error" not in res
    assert all(p["price"] <= 120 for p in res["products"])


def test_bad_tool_call_returns_error_not_exception(agent):
    res = agent.toolset.invoke("search_catalogue", {"query": 123, "max_price": "abc"})
    assert isinstance(res, dict)
    assert agent.toolset.invoke("nonexistent_tool", {})["error"]


def test_grounding_rejects_invented_product_id(agent):
    reason = agent._validate_llm_reply("Try PROD-9999 for $10", "show shoes", [{"tool": "x"}], {"PROD-0001"}, {50.0}, {})
    assert reason and reason.startswith("ungrounded_product_id")


def test_grounding_rejects_invented_price_but_allows_budget_echo(agent):
    assert agent._validate_llm_reply("Boots at $42.00", "boots", [{"tool": "x"}], set(), {50.0}, {}).startswith("ungrounded_price")
    assert agent._validate_llm_reply("Under your $120 budget: boots $50", "boots", [{"tool": "x"}], set(), {50.0}, {"max_price": 120}) is None


def test_shopping_request_without_tool_call_is_rejected(agent):
    assert agent._validate_llm_reply("Sure, here are some great sneakers!", "black sneakers", [], set(), set(), {"category": "Footwear"}) == "no_tool_call"
