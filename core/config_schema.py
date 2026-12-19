"""3-tier flexible strategy configuration, local settings, and safe export/import."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from core.paths import get_safety_path, get_settings_path, get_strategy_path

SCHEMA_VERSION = "1.0.0"

_LOCAL_HTTP_HOSTS = {"localhost", "127.0.0.1", "::1"}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_ENV_VAR_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")


def sanitize_profile_id(raw: str) -> str:
    """Validate and normalize a profile identifier for safe vault key scoping."""
    pid = (raw or "").strip()
    if not pid or not _SAFE_ID_RE.match(pid):
        raise ValueError(
            "Profile ID must be 1–64 characters using only letters, digits, '.', '_', or '-'."
        )
    return pid


def sanitize_secret_token(raw: str | None) -> str:
    """Strip whitespace, accidental auth prefixes, and control characters from a secret."""
    if not raw:
        return ""
    cleaned = raw.strip()
    for prefix in ("Bearer ", "bearer ", "Token ", "token "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("API secret contains invalid control characters or newlines.")
    return cleaned


def validate_env_var_name(raw: str) -> str:
    """Validate an environment variable name (POSIX uppercase convention)."""
    name = (raw or "").strip()
    if not name or not _SAFE_ENV_VAR_RE.match(name):
        raise ValueError(
            "Environment variable name must match ^[A-Z_][A-Z0-9_]{0,63}$ (e.g. OPENAI_API_KEY)."
        )
    return name


def validate_provider_base_url(url: str) -> str:
    """Enforce HTTPS for remote AI endpoints; allow plain HTTP only on loopback hosts."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("Base URL is required.")
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Base URL must include a valid host.")
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOCAL_HTTP_HOSTS:
        return cleaned
    raise ValueError(
        "Base URL must use https:// for remote hosts (http:// is only permitted for localhost/127.0.0.1/::1)."
    )


class AIAuthorityLevel(IntEnum):
    OFF = 0
    ADVISORY = 1
    SIGNAL_SUPERVISOR = 2
    BOUNDED_SELF_TUNER = 3
    HIGH_AUTONOMY = 4
    FULL_CONTROL = 5


AI_LEVEL_META: dict[int, dict[str, str]] = {
    0: {"name": "Off (Quant Only)", "summary": "Pure deterministic quant engine runs alone."},
    1: {"name": "Advisory Only", "summary": "Notes, Bull/Bear analysis & confidence only; cannot block or edit."},
    2: {"name": "Signal Supervisor (Meta-Labeler)", "summary": "Approves, vetoes, or resizes candidate trades."},
    3: {"name": "Bounded Self-Tuner (Safe Default)", "summary": "Supervises signals + proposes bounded edits via Shadow/DSR + manual promote."},
    4: {"name": "High Autonomy (Auto-Promote)", "summary": "Modifies strategies/weights and auto-promotes edits beating Control + DSR."},
    5: {"name": "Full Control", "summary": "Full autonomous trading, symbol/TF selection, and immediate config promotion."},
}


class TimeframeConfig(BaseModel):
    regime: str = "4h"
    setup: str = "1h"
    entry: str = "15m"
    regime_lookback: int = Field(default=120, ge=20, le=2000)
    setup_lookback: int = Field(default=100, ge=20, le=2000)
    entry_lookback: int = Field(default=80, ge=10, le=2000)


class SignalWeightsConfig(BaseModel):
    ts_momentum: float = Field(default=0.45, ge=0.0, le=1.0)
    mean_reversion: float = Field(default=0.25, ge=0.0, le=1.0)
    regime_alignment: float = Field(default=0.30, ge=0.0, le=1.0)


class QuantParamsConfig(BaseModel):
    ts_lookbacks: list[int] = Field(default_factory=lambda: [12, 24, 48])
    vol_target_annual: float = Field(default=0.20, ge=0.02, le=2.0)
    vol_scalar_cap: float = Field(default=2.0, ge=0.2, le=5.0)
    kelly_fraction: float = Field(default=0.25, ge=0.05, le=1.0)
    hrp_enabled: bool = True
    triple_barrier_pt_mult: float = Field(default=2.0, ge=0.5, le=10.0)
    triple_barrier_sl_mult: float = Field(default=1.0, ge=0.25, le=5.0)
    triple_barrier_max_bars: int = Field(default=24, ge=2, le=500)
    dsr_threshold: float = Field(default=0.95, ge=0.5, le=0.999)
    entry_threshold: float = Field(default=0.25, ge=0.05, le=0.95)


class ExecutionParamsConfig(BaseModel):
    maker_fee_bps: float = Field(default=10.0, ge=0.0, le=200.0)
    taker_fee_bps: float = Field(default=15.0, ge=0.0, le=200.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=200.0)
    default_market_type: Literal["spot", "futures_perp", "margin"] = "spot"
    default_leverage: float = Field(default=1.0, ge=1.0, le=50.0)
    margin_mode: Literal["isolated", "cross"] = "isolated"
    risk_per_trade_pct: float = Field(default=1.0, ge=0.1, le=25.0)


class NumericBound(BaseModel):
    min: float
    max: float


class AISupervisorMutationRules(BaseModel):
    allowed_mutation_paths: list[str] = Field(
        default_factory=lambda: [
            "defaults.quant.vol_target_annual",
            "defaults.quant.kelly_fraction",
            "defaults.quant.entry_threshold",
            "defaults.quant.triple_barrier_pt_mult",
            "defaults.quant.triple_barrier_sl_mult",
            "defaults.signal_weights.ts_momentum",
            "defaults.signal_weights.mean_reversion",
            "defaults.signal_weights.regime_alignment",
        ]
    )
    bounds: dict[str, NumericBound] = Field(
        default_factory=lambda: {
            "defaults.quant.vol_target_annual": NumericBound(min=0.05, max=0.60),
            "defaults.quant.kelly_fraction": NumericBound(min=0.05, max=0.50),
            "defaults.quant.entry_threshold": NumericBound(min=0.10, max=0.70),
            "defaults.quant.triple_barrier_pt_mult": NumericBound(min=1.0, max=5.0),
            "defaults.quant.triple_barrier_sl_mult": NumericBound(min=0.5, max=3.0),
            "defaults.signal_weights.ts_momentum": NumericBound(min=0.05, max=0.90),
            "defaults.signal_weights.mean_reversion": NumericBound(min=0.05, max=0.90),
            "defaults.signal_weights.regime_alignment": NumericBound(min=0.05, max=0.90),
        }
    )
    max_delta_per_edit_pct: float = Field(default=25.0, ge=1.0, le=100.0)
    min_cooldown_minutes: int = Field(default=60, ge=0, le=10080)
    min_eval_trades: int = Field(default=20, ge=1, le=500)


class TierConfig(BaseModel):
    timeframes: TimeframeConfig = Field(default_factory=TimeframeConfig)
    signal_weights: SignalWeightsConfig = Field(default_factory=SignalWeightsConfig)
    quant: QuantParamsConfig = Field(default_factory=QuantParamsConfig)
    execution: ExecutionParamsConfig = Field(default_factory=ExecutionParamsConfig)
    correlation_group: str = "default"
    enabled: bool = True


class StrategyConfig(BaseModel):
    schema_version: str = SCHEMA_VERSION
    name: str = "EMTrader Default Strategy"
    description: str = "Multi-timeframe quant strategy with AI supervision."
    defaults: TierConfig = Field(default_factory=TierConfig)
    asset_classes: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "crypto": {
                "correlation_group": "crypto_major",
                "execution": {"maker_fee_bps": 10.0, "taker_fee_bps": 15.0},
            },
            "nobitex_irt": {
                "correlation_group": "nobitex_irt",
                "execution": {"maker_fee_bps": 20.0, "taker_fee_bps": 25.0, "default_market_type": "spot"},
            },
            "equities": {
                "correlation_group": "equities",
                "timeframes": {"regime": "1d", "setup": "4h", "entry": "1h"},
            },
            "forex": {
                "correlation_group": "fx",
                "quant": {"vol_target_annual": 0.12},
            },
        }
    )
    symbols: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "BTC/USDT": {"asset_class": "crypto", "correlation_group": "btc_beta"},
            "ETH/USDT": {"asset_class": "crypto", "correlation_group": "btc_beta"},
            "BTCIRT": {"asset_class": "nobitex_irt", "correlation_group": "nobitex_irt"},
        }
    )
    ai_supervisor: AISupervisorMutationRules = Field(default_factory=AISupervisorMutationRules)
    ai_profile_refs: dict[str, str] = Field(
        default_factory=lambda: {
            "signal_supervisor": "default_openai",
            "config_tuner": "default_openai",
            "market_analyst": "default_openai",
            "fallback_profile": "",
        }
    )

    def resolve_symbol(self, symbol: str, asset_class: str | None = None) -> TierConfig:
        """Resolve 3-tier inheritance: defaults -> asset_classes -> symbols."""
        base = self.defaults.model_dump()
        sym_override = copy.deepcopy(self.symbols.get(symbol, {}))
        resolved_ac = asset_class or sym_override.pop("asset_class", None)
        if resolved_ac and resolved_ac in self.asset_classes:
            _deep_merge(base, self.asset_classes[resolved_ac])
        if sym_override:
            _deep_merge(base, sym_override)
        return TierConfig.model_validate(base)


class HardSafetyConfig(BaseModel):
    """Local non-exportable hard risk firewall settings."""

    max_daily_loss_pct: float = Field(default=3.0, ge=0.1, le=50.0)
    max_drawdown_pct: float = Field(default=12.0, ge=1.0, le=80.0)
    max_open_positions: int = Field(default=5, ge=1, le=100)
    max_per_correlation_group: int = Field(default=2, ge=1, le=50)
    max_leverage: float = Field(default=5.0, ge=1.0, le=125.0)
    max_risk_per_trade_pct: float = Field(default=2.0, ge=0.1, le=25.0)
    enforce_spot_no_short: bool = True
    force_shadow_on_import: bool = True
    keep_firewall_under_full_control: bool = True
    emergency_kill_switch: bool = False


class AIProviderProfile(BaseModel):
    """Named LLM model profile (secrets live in SecretVault under secret_key or an env var)."""

    profile_id: str
    name: str
    protocol: Literal["openai_compat", "anthropic_compat", "gemini_compat"] = "openai_compat"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    auth_header_mode: Literal["bearer", "x_api_key", "x_goog_api_key"] = "bearer"
    anthropic_version: str = "2026-10-21"
    strict_json_schema: bool = True
    timeout_seconds: float = Field(default=30.0, ge=3.0, le=180.0)
    secret_key: str = ""  # vault key name, never raw token
    secret_source: Literal["vault", "env"] = "vault"
    secret_env_var: str = ""  # optional env var name when secret_source == "env"
    secret_updated_at: str = ""  # ISO UTC timestamp of last secret rotation
    model_info: dict[str, Any] = Field(default_factory=dict)  # cached API metadata


class TradingPairSelection(BaseModel):
    """User-selected trading pair discovered from an exchange API with optional TF overrides."""

    symbol: str
    source: str = "nobitex"  # "nobitex" or "ccxt:<account_id>"
    market_type: Literal["spot", "futures_perp", "margin"] = "spot"
    enabled: bool = True
    regime_tf: str = ""  # blank inherits LocalSettings.active_timeframes.regime
    setup_tf: str = ""  # blank inherits LocalSettings.active_timeframes.setup
    entry_tf: str = ""  # blank inherits LocalSettings.active_timeframes.entry
    asset_class: str = ""
    from_api: bool = True


class NobitexAccountConfig(BaseModel):
    enabled: bool = False
    environment: Literal["mainnet", "testnet", "custom"] = "mainnet"
    custom_rest_url: str = ""
    custom_ws_url: str = ""
    proxy_url: str = ""
    auth_mode: Literal["none", "token", "ed25519"] = "none"
    read_only: bool = True
    display_rial_unit: Literal["IRT", "RLS"] = "IRT"
    token_secret_key: str = "nobitex_user_token"
    public_key_secret_key: str = "nobitex_public_key"
    private_key_secret_key: str = "nobitex_private_key"


class CCXTAccountConfig(BaseModel):
    account_id: str = "binance_main"
    exchange_id: str = "binance"
    enabled: bool = False
    sandbox: bool = True
    read_only: bool = True
    default_type: Literal["spot", "swap", "future"] = "spot"
    proxy_url: str = ""
    api_key_secret_key: str = "ccxt_binance_api_key"
    secret_secret_key: str = "ccxt_binance_secret"
    password_secret_key: str = "ccxt_binance_password"


class TelegramBotChannelConfig(BaseModel):
    id: str
    name: str
    enabled: bool = True
    base_url: str = "https://api.telegram.org"
    bot_token_secret_key: str = ""
    channel_usernames: list[str] = Field(default_factory=list)
    thread_id: int | None = None
    # Optional filters
    markets: list[str] = Field(default_factory=list)
    exchanges: list[str] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    levels: list[str] = Field(default_factory=list)


class TelegramHubConfig(BaseModel):
    signal_bots: list[TelegramBotChannelConfig] = Field(default_factory=list)
    log_bots: list[TelegramBotChannelConfig] = Field(default_factory=list)
    stale_signal_ttl_seconds: int = Field(default=120, ge=10, le=3600)


class LocalSettings(BaseModel):
    """Local non-secret application settings stored in data/settings.json."""

    execution_mode: Literal["paper", "shadow", "live"] = "paper"
    ai_authority_level: int = Field(default=int(AIAuthorityLevel.BOUNDED_SELF_TUNER), ge=0, le=5)
    ai_profiles: dict[str, AIProviderProfile] = Field(default_factory=dict)
    ai_role_assignments: dict[str, str] = Field(
        default_factory=lambda: {
            "signal_supervisor": "",
            "config_tuner": "",
            "market_analyst": "",
            "fallback_profile": "",
        }
    )
    nobitex: NobitexAccountConfig = Field(default_factory=NobitexAccountConfig)
    ccxt_accounts: dict[str, CCXTAccountConfig] = Field(default_factory=dict)
    telegram: TelegramHubConfig = Field(default_factory=TelegramHubConfig)
    active_pairs: list[TradingPairSelection] = Field(default_factory=list)
    active_timeframes: TimeframeConfig = Field(default_factory=TimeframeConfig)
    use_only_configured_pairs: bool = True
    paper_initial_usdt: float = Field(default=10_000.0, ge=10.0)
    paper_initial_irt: float = Field(default=500_000_000.0, ge=0.0)
    dark_mode: bool = True


# ---- Forbidden secret key patterns for export sanitization ----
FORBIDDEN_EXPORT_KEYS = {
    "api_key",
    "secret",
    "token",
    "bot_token",
    "private_key",
    "password",
    "vault",
    "hard_safety",
    "max_daily_loss_pct",
    "max_drawdown_pct",
    "emergency_kill_switch",
    "ai_authority_level",
}


def _deep_merge(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def _strip_sensitive_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = k.lower()
            if kl in FORBIDDEN_EXPORT_KEYS or any(
                bad in kl for bad in ("secret", "token", "password", "private_key", "vault")
            ):
                continue
            cleaned[k] = _strip_sensitive_keys(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_sensitive_keys(item) for item in obj]
    return obj


def export_strategy_bundle(strategy: StrategyConfig) -> dict[str, Any]:
    """Export a clean, secret-free JSON bundle with schema_version, metadata, and SHA-256."""
    sanitized_strategy = _strip_sensitive_keys(strategy.model_dump(mode="json"))
    canonical = json.dumps(sanitized_strategy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "sha256": digest,
        "strategy": sanitized_strategy,
    }


def compute_config_diff(current: dict[str, Any], incoming: dict[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    """Compute a flat list of changed/added/removed paths between two config dicts."""
    diffs: list[dict[str, Any]] = []
    all_keys = sorted(set(current.keys()) | set(incoming.keys()))
    for key in all_keys:
        path = f"{prefix}.{key}" if prefix else key
        in_cur = key in current
        in_new = key in incoming
        if not in_cur:
            diffs.append({"path": path, "change": "added", "old": None, "new": incoming[key]})
        elif not in_new:
            diffs.append({"path": path, "change": "removed", "old": current[key], "new": None})
        else:
            v_cur, v_new = current[key], incoming[key]
            if isinstance(v_cur, dict) and isinstance(v_new, dict):
                diffs.extend(compute_config_diff(v_cur, v_new, prefix=path))
            elif v_cur != v_new:
                diffs.append({"path": path, "change": "modified", "old": v_cur, "new": v_new})
    return diffs


def migrate_strategy_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Run forward schema migrations on imported strategy dictionaries."""
    data = copy.deepcopy(raw)
    if "strategy" in data and isinstance(data["strategy"], dict):
        data = data["strategy"]
    data.setdefault("schema_version", SCHEMA_VERSION)
    return data


def preview_and_validate_import(
    raw_bundle: dict[str, Any],
    current_strategy: StrategyConfig,
    local_safety: HardSafetyConfig,
    local_profile_ids: set[str],
    allow_full_control_override: bool = False,
) -> dict[str, Any]:
    """Validate imported bundle, clamp risk hints to local hard caps, and build diff preview."""
    if "sha256" in raw_bundle and "strategy" in raw_bundle:
        canonical = json.dumps(raw_bundle["strategy"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        expected = hashlib.sha256(canonical).hexdigest()
        if expected != raw_bundle["sha256"]:
            raise ValueError("Imported config SHA-256 checksum mismatch.")

    migrated = _strip_sensitive_keys(migrate_strategy_dict(raw_bundle))
    candidate = StrategyConfig.model_validate(migrated)

    clamped_notes: list[str] = []
    if not allow_full_control_override:
        if candidate.defaults.execution.default_leverage > local_safety.max_leverage:
            clamped_notes.append(
                f"defaults.execution.default_leverage clamped from "
                f"{candidate.defaults.execution.default_leverage} to {local_safety.max_leverage}"
            )
            candidate.defaults.execution.default_leverage = local_safety.max_leverage
        if candidate.defaults.execution.risk_per_trade_pct > local_safety.max_risk_per_trade_pct:
            clamped_notes.append(
                f"defaults.execution.risk_per_trade_pct clamped from "
                f"{candidate.defaults.execution.risk_per_trade_pct} to {local_safety.max_risk_per_trade_pct}"
            )
            candidate.defaults.execution.risk_per_trade_pct = local_safety.max_risk_per_trade_pct

        for sym, sym_cfg in candidate.symbols.items():
            exec_cfg = sym_cfg.get("execution")
            if isinstance(exec_cfg, dict):
                if "default_leverage" in exec_cfg and exec_cfg["default_leverage"] > local_safety.max_leverage:
                    clamped_notes.append(f"symbols.{sym}.execution.default_leverage clamped to {local_safety.max_leverage}")
                    exec_cfg["default_leverage"] = local_safety.max_leverage
                if "risk_per_trade_pct" in exec_cfg and exec_cfg["risk_per_trade_pct"] > local_safety.max_risk_per_trade_pct:
                    clamped_notes.append(f"symbols.{sym}.execution.risk_per_trade_pct clamped to {local_safety.max_risk_per_trade_pct}")
                    exec_cfg["risk_per_trade_pct"] = local_safety.max_risk_per_trade_pct

    unknown_profiles = sorted(
        {ref for ref in candidate.ai_profile_refs.values() if ref and ref not in local_profile_ids}
    )
    diffs = compute_config_diff(current_strategy.model_dump(mode="json"), candidate.model_dump(mode="json"))

    return {
        "strategy": candidate,
        "diffs": diffs,
        "clamped_notes": clamped_notes,
        "unknown_profiles": unknown_profiles,
        "forced_execution_mode": "shadow" if local_safety.force_shadow_on_import else None,
    }


def apply_profile_mapping(strategy: StrategyConfig, mapping: dict[str, str]) -> StrategyConfig:
    updated = strategy.model_copy(deep=True)
    for role, ref in list(updated.ai_profile_refs.items()):
        if ref in mapping:
            updated.ai_profile_refs[role] = mapping[ref]
    return updated


def load_strategy(path: Path | None = None) -> StrategyConfig:
    p = path or get_strategy_path()
    if not p.exists():
        cfg = StrategyConfig()
        save_strategy(cfg, p)
        return cfg
    return StrategyConfig.model_validate_json(p.read_text(encoding="utf-8"))


def save_strategy(cfg: StrategyConfig, path: Path | None = None) -> None:
    p = path or get_strategy_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


def load_settings(path: Path | None = None) -> LocalSettings:
    p = path or get_settings_path()
    if not p.exists():
        cfg = LocalSettings()
        save_settings(cfg, p)
        return cfg
    return LocalSettings.model_validate_json(p.read_text(encoding="utf-8"))


def save_settings(cfg: LocalSettings, path: Path | None = None) -> None:
    p = path or get_settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


def load_safety(path: Path | None = None) -> HardSafetyConfig:
    p = path or get_safety_path()
    if not p.exists():
        cfg = HardSafetyConfig()
        save_safety(cfg, p)
        return cfg
    return HardSafetyConfig.model_validate_json(p.read_text(encoding="utf-8"))


def save_safety(cfg: HardSafetyConfig, path: Path | None = None) -> None:
    p = path or get_safety_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
