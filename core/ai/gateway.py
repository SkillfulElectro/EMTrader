"""Provider-agnostic AI Gateway supporting OpenAI-, Anthropic-, and Gemini-compatible APIs."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Type, TypeVar
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

from core.config_schema import AIProviderProfile, sanitize_secret_token
from core.vault import SecretVault

T = TypeVar("T", bound=BaseModel)

AI_PROTOCOL_DEFAULTS: dict[str, dict[str, str]] = {
    "openai_compat": {
        "base_url": "https://api.openai.com/v1",
        "auth_header_mode": "bearer",
        "env_var_hint": "OPENAI_API_KEY",
    },
    "anthropic_compat": {
        "base_url": "https://api.anthropic.com",
        "auth_header_mode": "x_api_key",
        "env_var_hint": "ANTHROPIC_API_KEY",
    },
    "gemini_compat": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "auth_header_mode": "x_goog_api_key",
        "env_var_hint": "GEMINI_API_KEY",
    },
}


class ConnectionPingSchema(BaseModel):
    ok: bool = Field(..., description="Must be true")


class GatewayResponse(BaseModel):
    ok: bool
    profile_id: str
    protocol: str
    model: str
    latency_ms: float
    raw_text: str = ""
    parsed: dict[str, Any] | None = None
    error: str | None = None
    schema_mode: str = "json_schema"


class ModelInfo(BaseModel):
    """Normalized metadata for a model discovered from an AI provider API."""

    id: str
    display_name: str = ""
    provider: str = ""
    description: str = ""
    context_window: int | None = None
    max_output_tokens: int | None = None
    created: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class ModelDiscoveryResult(BaseModel):
    ok: bool
    protocol: str
    models: list[ModelInfo] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None


def redact_secret(text: str, token: str) -> str:
    """Prevent accidental API token leakage in error messages or logs."""
    if not text or not token:
        return text
    return text.replace(token, "[REDACTED]")


def build_lcd_json_schema(model_cls: Type[BaseModel]) -> dict[str, Any]:
    """Build a cross-provider Lowest-Common-Denominator (LCD) JSON Schema.

    Rules enforced for OpenAI / Anthropic / Gemini strict compatibility:
    * Root is always an object.
    * ``additionalProperties: false`` on every object.
    * Every property key is included in ``required`` (optional fields use nullable types).
    * Numeric range keywords (``minimum``, ``maximum``, ``exclusiveMinimum``,
      ``exclusiveMaximum``) and ``$defs`` refs are stripped/inlined so wire schemas
      never get rejected; local Pydantic validation enforces exact numeric bounds.
    """
    raw = model_cls.model_json_schema()
    defs = raw.pop("$defs", {})

    def _clean(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = node["$ref"].split("/")[-1]
            resolved = defs.get(ref_name, {})
            return _clean(dict(resolved))

        out: dict[str, Any] = {}
        strip_keys = {
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "default",
            "title",
            "$defs",
        }
        for k, v in node.items():
            if k in strip_keys:
                continue
            if k == "anyOf" and isinstance(v, list):
                cleaned_variants = [_clean(item) for item in v]
                non_null = [c for c in cleaned_variants if c.get("type") != "null"]
                has_null = any(c.get("type") == "null" for c in cleaned_variants)
                if len(non_null) == 1 and has_null and "type" in non_null[0]:
                    base = dict(non_null[0])
                    base["type"] = [base["type"], "null"] if isinstance(base["type"], str) else base["type"]
                    out.update(base)
                else:
                    out["anyOf"] = cleaned_variants
            elif k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: _clean(pv) for pk, pv in v.items()}
            elif k == "items":
                out["items"] = _clean(v)
            else:
                out[k] = v

        if out.get("type") == "object" or "properties" in out:
            out["type"] = "object"
            out["additionalProperties"] = False
            props = out.get("properties", {})
            out["required"] = list(props.keys())
        return out

    return _clean(raw)


def _build_auth_headers(profile: AIProviderProfile, token: str) -> dict[str, str]:
    """Construct protocol-compliant auth headers sending strictly ONE auth header."""
    if profile.protocol == "openai_compat":
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    if profile.protocol == "anthropic_compat":
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": profile.anthropic_version or "2026-10-21",
        }
        if token:
            if profile.auth_header_mode == "x_api_key":
                headers["x-api-key"] = token
            else:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    if profile.protocol == "gemini_compat":
        headers = {"Content-Type": "application/json"}
        if token:
            headers["x-goog-api-key"] = token
        return headers

    raise ValueError(f"Unsupported AI protocol: {profile.protocol}")


def build_models_list_request(profile: AIProviderProfile, token: str) -> tuple[str, dict[str, str]]:
    """Build `(url, headers)` for listing available models from the provider API."""
    base = profile.base_url.rstrip("/")
    headers = _build_auth_headers(profile, token)

    if profile.protocol == "openai_compat":
        return f"{base}/models", headers
    if profile.protocol == "anthropic_compat":
        url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
        return url, headers
    if profile.protocol == "gemini_compat":
        return f"{base}/models", headers
    raise ValueError(f"Unsupported AI protocol: {profile.protocol}")


def build_model_info_request(profile: AIProviderProfile, model_id: str, token: str) -> tuple[str, dict[str, str]]:
    """Build `(url, headers)` for fetching detailed metadata for a single model ID."""
    base = profile.base_url.rstrip("/")
    headers = _build_auth_headers(profile, token)
    clean_id = (model_id or "").strip()
    if clean_id.startswith("models/"):
        clean_id = clean_id[len("models/") :]
    encoded_id = quote(clean_id, safe=":-._/")

    if profile.protocol == "openai_compat":
        return f"{base}/models/{encoded_id}", headers
    if profile.protocol == "anthropic_compat":
        url = f"{base}/models/{encoded_id}" if base.endswith("/v1") else f"{base}/v1/models/{encoded_id}"
        return url, headers
    if profile.protocol == "gemini_compat":
        return f"{base}/models/{encoded_id}", headers
    raise ValueError(f"Unsupported AI protocol: {profile.protocol}")


def _to_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _format_created(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (int, float)) and val > 0:
        try:
            return datetime.fromtimestamp(float(val), tz=timezone.utc).strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return str(val)
    text = str(val).strip()
    return text or None


def _parse_model_item(protocol: str, item: dict[str, Any]) -> ModelInfo:
    """Normalize an OpenAI-, Anthropic-, or Gemini-compatible model object into ModelInfo."""
    if protocol == "gemini_compat":
        raw_name = str(item.get("name") or item.get("id") or "").strip()
        model_id = raw_name[len("models/") :] if raw_name.startswith("models/") else raw_name
        methods = item.get("supportedGenerationMethods") or []
        caps = [str(m) for m in methods if isinstance(m, str)]
        return ModelInfo(
            id=model_id,
            display_name=str(item.get("displayName") or model_id),
            provider="google",
            description=str(item.get("description") or ""),
            context_window=_to_int_or_none(item.get("inputTokenLimit")),
            max_output_tokens=_to_int_or_none(item.get("outputTokenLimit")),
            created=_format_created(item.get("version")),
            capabilities=caps,
            raw=item,
        )

    if protocol == "anthropic_compat":
        model_id = str(item.get("id") or "").strip()
        return ModelInfo(
            id=model_id,
            display_name=str(item.get("display_name") or model_id),
            provider="anthropic",
            description=str(item.get("description") or ""),
            context_window=_to_int_or_none(item.get("max_input_tokens") or item.get("context_window")),
            max_output_tokens=_to_int_or_none(item.get("max_tokens") or item.get("max_output_tokens")),
            created=_format_created(item.get("created_at") or item.get("created")),
            capabilities=[str(c) for c in (item.get("capabilities") or []) if isinstance(c, str)],
            raw=item,
        )

    # openai_compat (OpenAI, OpenRouter, Groq, Together, DeepSeek, Ollama, vLLM, etc.)
    model_id = str(item.get("id") or "").strip()
    top_provider = item.get("top_provider") if isinstance(item.get("top_provider"), dict) else {}
    context_window = _to_int_or_none(
        item.get("context_length")
        or item.get("context_window")
        or item.get("max_context_length")
        or top_provider.get("context_length")
    )
    max_output = _to_int_or_none(
        item.get("max_output_tokens")
        or item.get("max_completion_tokens")
        or top_provider.get("max_completion_tokens")
    )
    caps: list[str] = []
    if isinstance(item.get("supported_parameters"), list):
        caps.extend(str(c) for c in item["supported_parameters"][:8] if isinstance(c, str))
    elif isinstance(item.get("capabilities"), list):
        caps.extend(str(c) for c in item["capabilities"][:8] if isinstance(c, str))

    return ModelInfo(
        id=model_id,
        display_name=str(item.get("name") or item.get("display_name") or model_id),
        provider=str(item.get("owned_by") or "openai_compat"),
        description=str(item.get("description") or ""),
        context_window=context_window,
        max_output_tokens=max_output,
        created=_format_created(item.get("created")),
        capabilities=caps,
        raw=item,
    )


def build_provider_request(
    profile: AIProviderProfile,
    token: str,
    system_prompt: str,
    user_prompt: str,
    schema_name: str,
    schema_dict: dict[str, Any],
    temperature: float | None = 0.2,
) -> tuple[str, dict[str, str], dict[str, Any], str]:
    """Construct `(url, headers, json_body, schema_mode)` for any supported protocol."""
    base = profile.base_url.rstrip("/")

    if profile.protocol == "openai_compat":
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        if profile.strict_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema_dict,
                },
            }
            schema_mode = "json_schema"
        else:
            response_format = {"type": "json_object"}
            schema_mode = "json_object"

        body: dict[str, Any] = {
            "model": profile.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": response_format,
        }
        if temperature is not None:
            body["temperature"] = temperature
        return url, headers, body, schema_mode

    if profile.protocol == "anthropic_compat":
        url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": profile.anthropic_version or "2026-10-21",
        }
        # Send strictly ONE auth header based on configured mode
        if profile.auth_header_mode == "x_api_key":
            headers["x-api-key"] = token
        else:
            headers["Authorization"] = f"Bearer {token}"

        body = {
            "model": profile.model,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        # Do NOT send temperature/top_p/top_k on anthropic-version 2026-10-21
        if (profile.anthropic_version or "2026-10-21") != "2026-10-21" and temperature is not None:
            body["temperature"] = temperature

        if profile.strict_json_schema:
            body["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": schema_dict,
                }
            }
            schema_mode = "json_schema"
        else:
            schema_mode = "prompt_json"
        return url, headers, body, schema_mode

    if profile.protocol == "gemini_compat":
        clean_model = profile.model[len("models/") :] if profile.model.startswith("models/") else profile.model
        url = f"{base}/models/{clean_model}:generateContent"
        headers = {
            "x-goog-api-key": token,
            "Content-Type": "application/json",
        }
        gen_cfg: dict[str, Any] = {
            "responseMimeType": "application/json",
        }
        if profile.strict_json_schema:
            gen_cfg["responseJsonSchema"] = schema_dict
            schema_mode = "json_schema"
        else:
            schema_mode = "json_object"
        if temperature is not None:
            gen_cfg["temperature"] = temperature

        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        return url, headers, body, schema_mode

    raise ValueError(f"Unsupported AI protocol: {profile.protocol}")


def _extract_text_from_response(protocol: str, data: dict[str, Any]) -> str:
    if protocol == "openai_compat":
        choices = data.get("choices", [])
        if choices:
            return str(choices[0].get("message", {}).get("content", "")).strip()
        return ""
    if protocol == "anthropic_compat":
        blocks = data.get("content", [])
        texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts).strip()
    if protocol == "gemini_compat":
        cands = data.get("candidates", [])
        if cands:
            parts = cands[0].get("content", {}).get("parts", [])
            return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        return ""
    return ""


class AIGateway:
    """Async structured-JSON gateway over OpenAI, Anthropic, and Gemini-compatible endpoints."""

    def __init__(self, vault: SecretVault | None = None, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.vault = vault
        self._transport = transport

    def _resolve_token(self, profile: AIProviderProfile, explicit_token: str | None = None) -> str:
        if explicit_token:
            return sanitize_secret_token(explicit_token)
        if profile.secret_source == "env" and profile.secret_env_var:
            return sanitize_secret_token(os.environ.get(profile.secret_env_var, ""))
        if self.vault is not None and self.vault.is_unlocked and profile.secret_key:
            return sanitize_secret_token(self.vault.get_secret(profile.secret_key, "") or "")
        return ""

    async def list_models(
        self,
        profile: AIProviderProfile,
        explicit_token: str | None = None,
    ) -> ModelDiscoveryResult:
        """Fetch available models and metadata from the configured provider API."""
        token = self._resolve_token(profile, explicit_token=explicit_token)
        url, headers = build_models_list_request(profile, token)
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=profile.timeout_seconds, transport=self._transport) as client:
                resp = await client.get(url, headers=headers)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                return ModelDiscoveryResult(
                    ok=False,
                    protocol=profile.protocol,
                    latency_ms=latency_ms,
                    error=redact_secret(f"HTTP {resp.status_code}: {resp.text[:300]}", token),
                )
            payload = resp.json()
            raw_items: list[Any]
            if profile.protocol == "gemini_compat":
                raw_items = payload.get("models", []) if isinstance(payload, dict) else []
            elif isinstance(payload, dict):
                raw_items = payload.get("data", payload.get("models", []))
            elif isinstance(payload, list):
                raw_items = payload
            else:
                raw_items = []

            models = [
                _parse_model_item(profile.protocol, item)
                for item in raw_items
                if isinstance(item, dict) and (item.get("id") or item.get("name"))
            ]
            models.sort(key=lambda m: m.id.lower())
            return ModelDiscoveryResult(
                ok=True,
                protocol=profile.protocol,
                models=models,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ModelDiscoveryResult(
                ok=False,
                protocol=profile.protocol,
                latency_ms=latency_ms,
                error=redact_secret(str(exc), token),
            )

    async def get_model_info(
        self,
        profile: AIProviderProfile,
        model_id: str | None = None,
        explicit_token: str | None = None,
    ) -> tuple[ModelInfo | None, str | None]:
        """Fetch detailed metadata for a specific model ID, with fallback to list_models."""
        target_id = (model_id or profile.model or "").strip()
        if not target_id:
            return None, "Model ID is required."
        token = self._resolve_token(profile, explicit_token=explicit_token)
        url, headers = build_model_info_request(profile, target_id, token)
        try:
            async with httpx.AsyncClient(timeout=profile.timeout_seconds, transport=self._transport) as client:
                resp = await client.get(url, headers=headers)
            if resp.status_code < 400:
                payload = resp.json()
                if isinstance(payload, dict) and (payload.get("id") or payload.get("name")):
                    return _parse_model_item(profile.protocol, payload), None
            # Some OpenAI-compatible gateways only implement /models (list) and not /models/{id}
            listed = await self.list_models(profile, explicit_token=explicit_token)
            if listed.ok:
                clean_target = target_id[len("models/") :] if target_id.startswith("models/") else target_id
                for m in listed.models:
                    if m.id == clean_target:
                        return m, None
            return None, redact_secret(f"HTTP {resp.status_code}: {resp.text[:300]}", token)
        except Exception as exc:
            return None, redact_secret(str(exc), token)

    async def complete_structured(
        self,
        profile: AIProviderProfile,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        schema_name: str = "structured_response",
        explicit_token: str | None = None,
    ) -> tuple[T | None, GatewayResponse]:
        token = self._resolve_token(profile, explicit_token=explicit_token)
        schema_dict = build_lcd_json_schema(response_model)
        url, headers, body, schema_mode = build_provider_request(
            profile=profile,
            token=token,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema_name=schema_name,
            schema_dict=schema_dict,
        )

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=profile.timeout_seconds, transport=self._transport) as client:
                resp = await client.post(url, headers=headers, json=body)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code >= 400:
                return None, GatewayResponse(
                    ok=False,
                    profile_id=profile.profile_id,
                    protocol=profile.protocol,
                    model=profile.model,
                    latency_ms=latency_ms,
                    error=redact_secret(f"HTTP {resp.status_code}: {resp.text[:300]}", token),
                    schema_mode=schema_mode,
                )
            payload = resp.json()
            raw_text = _extract_text_from_response(profile.protocol, payload)
            parsed_json = json.loads(raw_text)
            validated = response_model.model_validate(parsed_json)
            return validated, GatewayResponse(
                ok=True,
                profile_id=profile.profile_id,
                protocol=profile.protocol,
                model=profile.model,
                latency_ms=latency_ms,
                raw_text=raw_text,
                parsed=validated.model_dump(mode="json"),
                schema_mode=schema_mode,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return None, GatewayResponse(
                ok=False,
                profile_id=profile.profile_id,
                protocol=profile.protocol,
                model=profile.model,
                latency_ms=latency_ms,
                error=redact_secret(str(exc), token),
                schema_mode=schema_mode,
            )

    async def test_connection(
        self,
        profile: AIProviderProfile,
        explicit_token: str | None = None,
    ) -> GatewayResponse:
        """Send a minimal structured JSON ping ({"ok": true}) and report latency + compatibility."""
        parsed, gw_resp = await self.complete_structured(
            profile=profile,
            system_prompt="Return strictly valid JSON matching the schema.",
            user_prompt='Reply with {"ok": true}.',
            response_model=ConnectionPingSchema,
            schema_name="connection_ping",
            explicit_token=explicit_token,
        )
        if parsed is not None and parsed.ok is True:
            gw_resp.ok = True
        elif gw_resp.ok:
            gw_resp.ok = False
            gw_resp.error = "Model did not return ok=true."
        return gw_resp
