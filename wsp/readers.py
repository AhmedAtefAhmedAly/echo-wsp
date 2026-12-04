"""LLM providers behind one interface, so the harness never touches a provider's API. A reader answers
`respond(system, messages)` with a Turn; messages are {"role": "user" | "assistant", "content": ...} where user
content is plain text and assistant content is whatever the same reader returned in Turn.message.

API keys are read from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or custom `api_key_env`),
with automatic fallback loading from a gitignored `.env` file at the repository root if present.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from wsp.config import load_yaml
from wsp.paths import ROOT, RUN_CONFIG


@dataclass
class Turn:
    text: str        # the reply's visible text
    stop: str        # "end", "max_tokens" or "refusal"
    message: dict    # the assistant message to append to the conversation
    raw: dict        # the full provider response, for the log

    def as_message(self) -> dict:
        """The message to append to the conversation (a plain text one if the reader gave none)."""
        return self.message or {"role": "assistant", "content": self.text}


def _is_placeholder(val: str) -> bool:
    low = val.lower()
    return not val or "your-" in low or "your_" in low or low.endswith("here") or "..." in low


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Populate unset/empty environment variables from `.env`, skipping empty or template placeholder lines."""
    p = Path(path)
    if not p.is_file():
        return
    for raw_line in p.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k and not _is_placeholder(v) and not os.environ.get(k, "").strip():
            os.environ[k] = v


def _require_key(env_name: str) -> str:
    load_dotenv()
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise RuntimeError(
            f"Missing {env_name}: export {env_name}=... in your shell or add `{env_name}=...` to {ROOT / '.env'}"
        )
    return key


class AnthropicReader:
    STOPS = {"max_tokens": "max_tokens", "refusal": "refusal"}

    def __init__(self, model, effort, max_tokens, api_key_env="ANTHROPIC_API_KEY"):
        import anthropic
        key = _require_key(api_key_env)
        self.client = anthropic.Anthropic(api_key=key, max_retries=5)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.cache = True                   # off for a lone request: a cache write costs 25% more than plain input

    def respond(self, system, messages):
        cache = {"cache_control": {"type": "ephemeral"}} if self.cache else {}
        with self.client.messages.stream(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort}, **cache,
        ) as stream:
            r = stream.get_final_message()
        return _parse_anthropic_response(r.to_dict())


def _parse_anthropic_response(raw: dict) -> Turn:
    """A Messages API response (as a dict) as a Turn. The content blocks go back unchanged: thinking blocks carry
    signatures that must be returned exactly."""
    content = raw.get("content") or []
    return Turn(text="".join(b.get("text", "") for b in content if b.get("type") == "text"),
                stop=AnthropicReader.STOPS.get(raw.get("stop_reason"), "end"),
                message={"role": "assistant", "content": content}, raw=raw)


def _parse_openai_response(raw: dict) -> Turn:
    """Parse an OpenAI `/v1/responses` JSON payload into a canonical Turn."""
    texts = []
    has_refusal = False
    for item in raw.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                ctype = c.get("type")
                if ctype in ("output_text", "text"):
                    texts.append(c.get("text", ""))
                elif ctype == "refusal":
                    has_refusal = True
    if not texts and isinstance(raw.get("output_text"), str):
        texts.append(raw["output_text"])
    text = "".join(texts)

    status = raw.get("status")
    inc_reason = (raw.get("incomplete_details") or {}).get("reason", "")
    if status == "incomplete" and "max_output_tokens" in inc_reason:
        stop = "max_tokens"
    elif has_refusal and not text:
        stop = "refusal"
    else:
        stop = "end"
    return Turn(
        text=text,
        stop=stop,
        message={"role": "assistant", "content": text},
        raw=raw,
    )


class OpenAIReader:
    """OpenAI Responses API reader (`gpt-5*`, `o3*`, `o4*`, `gpt-4.1*`). Uses the `openai` SDK if installed,
    falling back seamlessly to stdlib HTTPS (`urllib.request`) so no extra package is required."""

    def __init__(self, model, effort="high", max_tokens=32000, api_key_env="OPENAI_API_KEY",
                 base_url="https://api.openai.com/v1"):
        self.api_key = _require_key(api_key_env)
        self.model = model
        self.effort = effort
        self.max_tokens = int(max_tokens)
        self.base_url = base_url.rstrip("/")
        try:
            import openai
            self._sdk = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=4, timeout=1800)   # high-effort replies can exceed the 600 s default
        except ImportError:
            self._sdk = None

    def _build_payload(self, system: str, messages: list[dict], include_reasoning: bool) -> dict:
        inp = []
        for m in messages:
            content = m["content"]
            if not isinstance(content, str):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            inp.append({"role": m["role"], "content": content})
        payload = {
            "model": self.model,
            "instructions": system,
            "input": inp,
            "max_output_tokens": self.max_tokens,
        }
        if include_reasoning and self.effort and self.effort != "none":
            payload["reasoning"] = {"effort": self.effort, "summary": "auto"}   # summary: readable trace in the log
        return payload

    def _post_urllib(self, payload: dict) -> dict:
        url = f"{self.base_url}/responses"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_err = None
        for attempt in range(5):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if e.code == 400 and "reasoning" in body and "reasoning" in payload:
                    raise ValueError(f"unsupported_reasoning: {body}") from e
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    last_err = RuntimeError(f"OpenAI HTTP {e.code}: {body[:500]}")
                    continue
                raise RuntimeError(f"OpenAI HTTP {e.code}: {body[:1000]}") from e
            except urllib.error.URLError as e:
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    last_err = e
                    continue
                raise
        raise RuntimeError(f"OpenAI request failed after retries: {last_err}")

    def _call_raw(self, payload: dict) -> dict:
        if self._sdk is not None:
            try:
                resp = self._sdk.responses.create(**payload)
                return resp.model_dump()
            except Exception as e:
                if "reasoning" in str(e).lower() and "reasoning" in payload:
                    raise ValueError(f"unsupported_reasoning: {e}") from e
                raise
        return self._post_urllib(payload)

    def respond(self, system, messages):
        payload = self._build_payload(system, messages, include_reasoning=True)
        try:
            raw = self._call_raw(payload)
        except ValueError as e:
            if "unsupported_reasoning" not in str(e):
                raise
            raw = self._call_raw(self._build_payload(system, messages, include_reasoning=False))
        return _parse_openai_response(raw)


def _parse_chat_response(raw: dict) -> Turn:
    """Parse an OpenAI-compatible `/v1/chat/completions` JSON payload into a canonical Turn."""
    choice = (raw.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    if isinstance(text, list):
        text = "".join(c.get("text", "") for c in text if isinstance(c, dict))
    reason = choice.get("finish_reason")
    stop = "max_tokens" if reason == "length" else "refusal" if (msg.get("refusal") and not text) else "end"
    message = {"role": "assistant", "content": text}
    if msg.get("reasoning"):          # some reasoning models require it back in multi-turn history
        message["reasoning"] = msg["reasoning"]
    return Turn(text=text, stop=stop, message=message, raw=raw)


class ChatCompletionsReader:
    """Any OpenAI-compatible `/v1/chat/completions` endpoint, over stdlib HTTPS.
    `effort` is sent as `reasoning_effort` only when set; endpoints that reject it are retried without it."""

    def __init__(self, model, base_url, api_key_env, effort=None, max_tokens=32000):
        self.api_key = _require_key(api_key_env)
        self.model, self.effort, self.max_tokens = model, effort, int(max_tokens)
        self.base_url = base_url.rstrip("/")

    def _payload(self, system, messages, with_effort):
        msgs = [{"role": "system", "content": system}] if system else []
        for m in messages:
            content = m["content"]
            if not isinstance(content, str):
                content = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            msgs.append({"role": m["role"], "content": content,
                         **({"reasoning": m["reasoning"]} if m.get("reasoning") else {})})
        payload = {"model": self.model, "messages": msgs, "max_tokens": self.max_tokens}
        if with_effort and self.effort:
            payload["reasoning_effort"] = self.effort
        return payload

    def _post(self, payload):
        data = json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for attempt in range(5):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if e.code == 400 and "reasoning_effort" in payload:
                    raise ValueError(f"unsupported_reasoning: {body[:500]}") from e
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"chat completions HTTP {e.code}: {body[:1000]}") from e
            except urllib.error.URLError:
                if attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise

    def respond(self, system, messages):
        try:
            raw = self._post(self._payload(system, messages, with_effort=True))
        except ValueError as e:
            if "unsupported_reasoning" not in str(e):
                raise
            raw = self._post(self._payload(system, messages, with_effort=False))
        return _parse_chat_response(raw)


PROVIDERS = {"anthropic": AnthropicReader, "openai": OpenAIReader, "openai_chat": ChatCompletionsReader}
PARSERS = {"anthropic": _parse_anthropic_response, "openai": _parse_openai_response, "openai_chat": _parse_chat_response}


def turn_from_raw(provider: str, raw: dict) -> Turn:
    """Rebuild the Turn a reader returned from the raw response it logged (used to resume a session)."""
    return PARSERS[provider](raw)


def usd(raw: dict, price: dict | None) -> float:
    """What one response cost, from its usage block and the reader's `price` ($ per million tokens: input, output,
    cache_write, cache_read). 0 when no price is configured. OpenAI counts cached tokens inside input_tokens."""
    if not price:
        return 0.0
    u = raw.get("usage") or {}
    cached = u.get("cache_read_input_tokens") or (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
    fresh = u.get("input_tokens", 0) - (cached if "input_tokens_details" in u else 0)
    return (fresh * price["input"] + u.get("output_tokens", 0) * price["output"]
            + (u.get("cache_creation_input_tokens") or 0) * price.get("cache_write", price["input"])
            + cached * price.get("cache_read", price["input"])) / 1e6


def make(reader_cfg, max_tokens):
    """reader_cfg is one entry under readers: in configs/run.yaml. Its optional `price` is kept on the reader."""
    cfg = dict(reader_cfg)
    provider = cfg.pop("provider")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; known: {sorted(PROVIDERS)}")
    max_tokens = cfg.pop("max_tokens", max_tokens)   # a reader may need more room (e.g. long hidden reasoning)
    price = cfg.pop("price", None)
    reader = PROVIDERS[provider](**cfg, max_tokens=max_tokens)
    reader.price = price
    return reader


def known() -> dict[str, dict]:
    """The readers configured under readers: in configs/run.yaml, by name."""
    return load_yaml(RUN_CONFIG)["readers"]


def resolve(name: str, max_tokens: int, model: str | None = None, reader=None):
    """(reader, info) for the reader called `name`, with an optional model override. `info` is what a run's meta
    records. A ready-made `reader` (a test double or a scripted author) is passed through with a "custom" info."""
    if reader is not None:
        return reader, {"provider": "custom", "model": model or name, "effort": "custom"}
    table = known()
    if name not in table:
        raise ValueError(f"unknown reader {name!r}; known: {sorted(table)}")
    info = dict(table[name])
    if model:
        info["model"] = model
    return make(info, max_tokens=max_tokens), info
