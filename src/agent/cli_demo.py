"""Interactive CLI test harness for chatting with the ShopGenius agent."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.agent.graph import AgentState, ShopGeniusAgent


def main() -> None:
    agent = ShopGeniusAgent()
    user_id = sys.argv[1] if len(sys.argv) > 1 else "USR-0001"
    state = AgentState(user_id=user_id)
    print(f"ShopGenius CLI (user_id={user_id}, provider={agent._resolve_provider()})")
    print("Type 'exit' to quit or 'reset' to clear constraints.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        response, state = agent.chat(user_input, state)
        print(f"\nShopGenius [{response.provider_used} | {response.prompt_version}]:\n{response.reply}\n")
        if response.tool_trace:
            print(f"[Tools called: {[t['tool'] for t in response.tool_trace]}]\n")


if __name__ == "__main__":
    main()
