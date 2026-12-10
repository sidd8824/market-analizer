"""Multi-agent debate engine and bounded LLM client."""

from signal_desk.agents.debate import DebateResult, run_debate_for_symbol
from signal_desk.agents.llm_client import DeskLLMClient

__all__ = [
    "DebateResult",
    "DeskLLMClient",
    "run_debate_for_symbol",
]
