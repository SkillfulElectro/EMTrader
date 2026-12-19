"""Provider-agnostic AI Gateway supporting OpenAI-, Anthropic-, and Gemini-compatible APIs."""

from __future__ import annotations

import json
import time
from typing import Any, Type, TypeVar

import httpx
from pydantic import BaseModel, Field

from core.config_schema import AIProviderProfile
from core.vault import SecretVault

T = TypeVar("T", bound=BaseModel)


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
        url = f"{base}/v1/messages"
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
        url = f"{base}/models/{profile.model}:generateContent"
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
            return explicit_token
        if self.vault is not None and self.vault.is_unlocked and profile.secret_key:
            return self.vault.get_secret(profile.secret_key, "") or ""
        return ""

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
                    error=f"HTTP {resp.status_code}: {resp.text[:300]}",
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
                error=str(exc),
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
