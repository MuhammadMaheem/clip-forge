"""Structured LLM calls: pydantic schema in, validated pydantic object out (retry on invalid)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from clipforge.config import Secrets

if TYPE_CHECKING:
    from clipforge.llm.agent import AgentContext

T = TypeVar("T", bound=BaseModel)

PLAYBOOK = Path(__file__).resolve().parents[3] / "RULES_PLAYBOOK.md"


class LlmError(RuntimeError):
    pass


class LlmClient(Protocol):
    def complete(self, *, model: str, system: str, user: str, schema: type[T],
                 max_tokens: int = 8000) -> T: ...


@dataclass(frozen=True)
class LlmRequest:
    """One question for the LLM. `key` is stable within a step (e.g. "win_0003")."""

    key: str
    system: str
    user: str
    schema: type[BaseModel]
    model: str = ""
    # Extra validation of a parsed answer (raise ValueError to reject it); only the agent client applies it.
    check: Callable[[BaseModel], None] | None = field(default=None, compare=False)


def complete_many(client: LlmClient, reqs: Sequence[LlmRequest],
                  on_answer: Callable[[str, BaseModel], None] | None = None) -> dict[str, BaseModel]:
    """All requests at once: the agent client batches them into task files; others answer one by one.
    `on_answer(key, result)` is called as each answer is final, so callers can checkpoint it: a plain
    provider that fails on request 37 has already handed over answers 1-36."""
    many = getattr(client, "complete_many", None)
    if many is not None:
        out = many(reqs)
        for key, res in out.items():
            if on_answer:
                on_answer(key, res)
        return out
    out = {}
    for r in reqs:
        out[r.key] = client.complete(model=r.model, system=r.system, user=r.user, schema=r.schema)
        if on_answer:
            on_answer(r.key, out[r.key])
    return out


def load_playbook(path: Path | None = None) -> str:
    p = path or PLAYBOOK
    if not p.exists():
        raise LlmError(f"rules playbook not found: {p}")
    return p.read_text()


class AnthropicClient:
    """Forced tool call == guaranteed JSON shape; we still validate and retry with the error."""

    def __init__(self, api_key: str, *, retries: int = 2):
        import anthropic

        self._c = anthropic.Anthropic(api_key=api_key, max_retries=4)
        self._retries = retries

    def complete(self, *, model: str, system: str, user: str, schema: type[T], max_tokens: int = 8000) -> T:
        tool = {"name": "answer", "description": f"Return the {schema.__name__}.",
                "input_schema": schema.model_json_schema()}
        messages: list[dict] = [{"role": "user", "content": user}]
        last: ValidationError | None = None
        for _ in range(self._retries + 1):
            resp = self._c.messages.create(
                model=model, max_tokens=max_tokens, messages=messages,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=[tool], tool_choice={"type": "tool", "name": "answer"})
            block = next((b for b in resp.content if b.type == "tool_use"), None)
            if block is None:
                raise LlmError("model returned no tool call")
            try:
                return schema.model_validate(block.input)
            except ValidationError as exc:
                last = exc
                messages += [
                    {"role": "assistant", "content": resp.content},
                    {"role": "user", "content": [{
                        "type": "tool_result", "tool_use_id": block.id, "is_error": True,
                        "content": f"Invalid output, fix and call answer again:\n{exc}"[:3000]}]}]
        raise LlmError(f"output failed validation after {self._retries + 1} tries: {last}")


def make_client(secrets: Secrets | None = None, provider: str = "auto", cli_model: str | None = None,
                agent: AgentContext | None = None) -> LlmClient:
    """provider: agent | auto | anthropic | claude | codex.

    agent = the coding agent in this session answers task files (D-21, the default in config).
    auto = Anthropic API if a key is set, else your logged-in Claude Code, else Codex."""
    from clipforge.llm.cli import CliClient, CliUnavailable, FallbackClient

    if provider == "agent":
        if agent is None:
            raise LlmError("llm.provider=agent needs an agent context (work dir + step)")
        from clipforge.llm.agent import AgentClient
        return AgentClient(agent)
    secrets = secrets or Secrets()
    key = secrets.anthropic_api_key.get_secret_value() if secrets.anthropic_api_key else None
    if provider == "anthropic":
        if not key:
            raise LlmError("llm.provider=anthropic needs ANTHROPIC_API_KEY in .env")
        return AnthropicClient(key)
    if provider in ("claude", "codex"):
        return CliClient(provider, model=cli_model)
    if provider != "auto":
        raise LlmError(f"unknown llm.provider {provider!r}")
    chain: list[tuple[str, LlmClient]] = []
    if key:
        chain.append(("anthropic", AnthropicClient(key)))
    for kind in ("claude", "codex"):
        try:
            chain.append((kind, CliClient(kind, model=cli_model)))
        except CliUnavailable:
            pass
    if not chain:
        raise LlmError("no LLM available: set ANTHROPIC_API_KEY, or install/sign in to `claude` or `codex`")
    return FallbackClient(chain)
