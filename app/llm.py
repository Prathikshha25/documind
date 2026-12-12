"""Answer generation. Uses the Anthropic API; falls back to an extractive
answer (top passages, no generation) when no API key is configured so the
rest of the pipeline can still be demoed offline."""
from typing import List

from . import config

SYSTEM_PROMPT = (
    "You are DocuMind, a careful research assistant. Answer ONLY from the numbered "
    "passages provided. Cite every claim with the passage number in square brackets, "
    "e.g. [1] or [2][3]. If the passages do not contain the answer, reply exactly: "
    "\"I couldn't find this in the uploaded papers.\" Never use outside knowledge, "
    "never invent citations, and keep the answer concise and precise."
)


def build_user_prompt(question: str, passages: List[dict]) -> str:
    blocks = [
        f"[{i}] (source: {p['doc']}, page {p['page']})\n{p['text']}"
        for i, p in enumerate(passages, start=1)
    ]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


class AnthropicLLM:
    def __init__(self, model: str = None, api_key: str = None):
        self.model = model or config.LLM_MODEL
        self.api_key = api_key or config.ANTHROPIC_API_KEY
        self._client = None

    def generate(self, question: str, passages: List[dict]) -> str:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key)
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=700,
            temperature=0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(question, passages)}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


class ExtractiveFallback:
    """No-LLM mode: returns the best passages verbatim, numbered for citation."""

    def generate(self, question: str, passages: List[dict]) -> str:
        top = passages[:2]
        body = " ".join(f"{p['text']} [{i}]" for i, p in enumerate(top, start=1))
        return "(No LLM key configured - showing top retrieved passages.) " + body


def get_llm():
    return AnthropicLLM() if config.ANTHROPIC_API_KEY else ExtractiveFallback()
