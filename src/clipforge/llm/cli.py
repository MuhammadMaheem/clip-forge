"""LLM through an agentic CLI you are already logged into (no API key).

claude   `claude -p --json-schema ...`      uses your Claude Code login
codex    `codex exec --output-schema ...`   uses your Codex login

Each call runs in an empty temp directory with tools off / read-only sandbox, so the agent only
answers the prompt and cannot touch the project. Output is validated against the pydantic schema
and retried with the validation error, same as the API client.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from clipforge.llm.client import LlmClient, LlmError

T = TypeVar("T", bound=BaseModel)

_DROP = {"title", "default", "minimum", "maximum", "minItems", "maxItems", "minLength", "maxLength",
         "exclusiveMinimum", "exclusiveMaximum"}


class CliUnavailable(LlmError):
    """CLI missing or not logged in: the fallback chain moves on to the next provider."""


def strict_schema(node):
    """OpenAI-style strict schema: every property required, no extra keys, no validation keywords
    (pydantic re-validates the reply, so nothing is lost)."""
    if isinstance(node, dict):
        out = {k: strict_schema(v) for k, v in node.items() if k not in _DROP or k == "properties"}
        if out.get("type") == "object" and "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [strict_schema(v) for v in node]
    return node


def extract_json(text: str) -> dict:
    """The reply as a JSON object, tolerating code fences / chatter around it."""
    text = text.strip()
    for cand in (text, *re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(text[a:b + 1])
        except json.JSONDecodeError:
            pass
    raise LlmError(f"no JSON object in reply: {text[:200]!r}")


class CliClient:
    def __init__(self, kind: str, *, model: str | None = None, timeout: int = 900, retries: int = 2):
        if kind not in ("claude", "codex"):
            raise LlmError(f"unknown CLI provider {kind!r}")
        if not shutil.which(kind):
            raise CliUnavailable(f"`{kind}` is not installed / not on PATH")
        self.kind, self.model, self.timeout, self.retries = kind, model, timeout, retries

    # -- one raw call -------------------------------------------------------------------------
    def _run(self, system: str, prompt: str, schema: dict) -> str:
        with tempfile.TemporaryDirectory(prefix="clipforge-llm-") as tmp:
            t = Path(tmp)
            if self.kind == "claude":
                cmd = ["claude", "-p", "--output-format", "json", "--json-schema", json.dumps(schema),
                       "--system-prompt", system, "--tools", "", "--no-session-persistence"]
                if self.model:
                    cmd += ["--model", self.model]
                stdin = prompt
            else:
                (t / "schema.json").write_text(json.dumps(strict_schema(schema)))
                cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
                       "-C", tmp, "--output-schema", str(t / "schema.json"),
                       "-o", str(t / "out.txt")]
                if self.model:
                    cmd += ["-m", self.model]
                cmd.append("-")
                stdin = f"{system}\n\n---\n\n{prompt}"  # codex has no separate system prompt flag
            try:
                proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True,
                                      timeout=self.timeout, cwd=tmp)
            except subprocess.TimeoutExpired as exc:
                raise LlmError(f"{self.kind} timed out after {self.timeout}s") from exc

            if self.kind == "codex":
                out = (t / "out.txt")
                if proc.returncode != 0 or not out.exists():
                    self._fail(proc.stderr + proc.stdout)
                return out.read_text()
            try:
                data = json.loads(proc.stdout)
            except json.JSONDecodeError:
                self._fail(proc.stderr + proc.stdout)
            if data.get("is_error"):
                self._fail(str(data.get("result")))
            so = data.get("structured_output")
            return json.dumps(so) if so is not None else str(data.get("result", ""))

    def _fail(self, detail: str):
        low = detail.lower()
        if any(k in low for k in ("authenticate", "log in", "login", "oauth", "unauthorized", "401", "not logged")):
            raise CliUnavailable(f"{self.kind} is not logged in ({detail.strip()[:160]}); run `{self.kind}` once to sign in")
        raise LlmError(f"{self.kind} failed: {detail.strip()[:400]}")

    # -- LlmClient ----------------------------------------------------------------------------
    def complete(self, *, model: str, system: str, user: str, schema: type[T], max_tokens: int = 8000) -> T:
        js = schema.model_json_schema()
        prompt = (f"{user}\n\nReply with ONLY one JSON object matching this JSON Schema, no prose, "
                  f"no code fences:\n{json.dumps(js)}")
        last = ""
        for _ in range(self.retries + 1):
            reply = self._run(system, prompt + (f"\n\nYour previous reply was invalid: {last}" if last else ""), js)
            try:
                return schema.model_validate(extract_json(reply))
            except (ValidationError, LlmError) as exc:
                last = str(exc)[:1500]
        raise LlmError(f"{self.kind} output failed validation after {self.retries + 1} tries: {last}")


class FallbackClient:
    """First provider that works wins; one that is unavailable (not logged in) is skipped for good."""

    def __init__(self, clients: list[tuple[str, LlmClient]]):
        self.clients = clients
        self.dead: dict[str, str] = {}

    def complete(self, **kw):
        for name, c in self.clients:
            if name in self.dead:
                continue
            try:
                return c.complete(**kw)
            except CliUnavailable as exc:
                self.dead[name] = str(exc)
        raise LlmError("no LLM provider available: " + "; ".join(f"{k}: {v}" for k, v in self.dead.items()))
