"""Central EMTrader async orchestrator connecting all 5 decoupled layers."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.ai.gateway import AIGateway
from core.ai.memory import FinMemStore
from core.ai.mutation_ledger import MutationLedger
from core.ai.supervisor import AISupervisor
from core.config_schema import (
    AIAuthorityLevel,
    HardSafetyConfig,
    LocalSettings,
    StrategyConfig,
    TimeframeConfig,
    TradingPairSelection,
    load_safety,
    load_settings,
    load_strategy,
    save_safety,
    save_settings,
    save_strategy,
)
from core.data.mtf_router import MTFRouter
from core.database import Database
from core.execution.base import MarketPairInfo
from core.execution.ccxt_adapter import CCXTAdapter
from core.execution.nobitex import NobitexAdapter
from core.execution.paper_broker import PaperBroker
from core.models.signal import (
    FuturesOrMarginSpec,
    MarketType,
    SignalAction,
    SignalContext,
    SignalSizing,
    TakeProfitTarget,
    UnifiedSignal,
)
from core.paths import get_data_dir, get_db_path, get_safety_path, get_settings_path, get_strategy_path, get_vault_path
from core.quant.regime import detect_market_regime
from core.quant.sizing import compute_position_size
from core.quant.ts_momentum import compute_ts_momentum
from core.risk.firewall import HardRiskFirewall, PortfolioRiskState
from core.vault import SecretVault
from integrations.telegram_hub import TelegramHub


class EMTraderEngine:
    """Single-event-loop coordinator for Data, Quant, AI, Risk, Execution, and Telegram."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_data_dir()
        self.vault = SecretVault(get_vault_path(self.data_dir))
        self.db = Database(get_db_path(self.data_dir))
        self.strategy: StrategyConfig = load_strategy(get_strategy_path(self.data_dir))
        self.settings: LocalSettings = load_settings(get_settings_path(self.data_dir))
        self.safety: HardSafetyConfig = load_safety(get_safety_path(self.data_dir))

        self.mtf_router = MTFRouter()
        self.gateway = AIGateway(vault=self.vault)
        self.memory = FinMemStore(db=self.db)
        self.ledger = MutationLedger(db=self.db)
        self.supervisor = AISupervisor(gateway=self.gateway, memory=self.memory, ledger=self.ledger)
        self.firewall = HardRiskFirewall(safety=self.safety)

        self.paper_broker = PaperBroker(
            db=self.db,
            account_id="control",
            initial_balances={
                "USDT": self.settings.paper_initial_usdt,
                "IRT": self.settings.paper_initial_irt,
            },
            maker_fee_bps=self.strategy.defaults.execution.maker_fee_bps,
            taker_fee_bps=self.strategy.defaults.execution.taker_fee_bps,
            slippage_bps=self.strategy.defaults.execution.slippage_bps,
        )
        self.shadow_broker = PaperBroker(
            db=self.db,
            account_id="shadow_candidate",
            initial_balances={
                "USDT": self.settings.paper_initial_usdt,
                "IRT": self.settings.paper_initial_irt,
            },
        )
        self.nobitex = NobitexAdapter(config=self.settings.nobitex, vault=self.vault)
        self._ccxt_adapters: dict[str, CCXTAdapter] = {}
        self.telegram = TelegramHub(config=self.settings.telegram, vault=self.vault)

        self._started: bool = False
        self._peak_equity: float = self.settings.paper_initial_usdt
        self._daily_start_equity: float = self.settings.paper_initial_usdt

    @property
    def is_trading_active(self) -> bool:
        """Trading remains paused until the vault is unlocked and Kill Switch is OFF."""
        return self.vault.is_unlocked and not self.safety.emergency_kill_switch

    async def start(self) -> None:
        if self._started:
            return
        await self.db.connect()
        await self.paper_broker.initialize_wallet(reset=False)
        await self.shadow_broker.initialize_wallet(reset=False)
        eq = await self.paper_broker.compute_total_equity("USDT")
        self._peak_equity = max(self._peak_equity, eq)
        self._daily_start_equity = eq if eq > 0 else self.settings.paper_initial_usdt
        await self.db.record_equity_snapshot("control", equity=eq, spot_value=eq)
        await self.db.log_event("INFO", "ENGINE", "EMTrader engine initialized (trading paused until vault unlocked).")
        self._started = True

    async def shutdown(self) -> None:
        for adapter in list(self._ccxt_adapters.values()):
            try:
                await adapter.close()
            except Exception:
                pass
        self._ccxt_adapters.clear()
        await self.telegram.stop()
        await self.db.close()
        self._started = False

    async def on_vault_unlocked(self) -> None:
        await self.telegram.reload(self.settings.telegram)
        await self.db.log_event("INFO", "VAULT", "Vault unlocked; trading engine ready.")
        self.telegram.publish_log("INFO", "VAULT", "EMTrader vault unlocked and ready.")

    def save_all_configs(self) -> None:
        save_strategy(self.strategy, get_strategy_path(self.data_dir))
        save_settings(self.settings, get_settings_path(self.data_dir))
        save_safety(self.safety, get_safety_path(self.data_dir))
        self.firewall.safety = self.safety
        self.nobitex.config = self.settings.nobitex

    def delete_ai_profile(self, profile_id: str) -> bool:
        """Delete an AI profile, clear dangling role assignments, and purge its vault secret."""
        prof = self.settings.ai_profiles.pop(profile_id, None)
        if prof is None:
            return False
        if prof.secret_key and self.vault.is_unlocked:
            self.vault.delete_secret(prof.secret_key)
        for role, assigned in list(self.settings.ai_role_assignments.items()):
            if assigned == profile_id:
                self.settings.ai_role_assignments[role] = ""
        self.save_all_configs()
        return True

    def get_ccxt_adapter(self, account_id: str) -> CCXTAdapter:
        cfg = self.settings.ccxt_accounts.get(account_id)
        if cfg is None:
            raise ValueError(f"Unknown CCXT account_id: {account_id}")
        adapter = self._ccxt_adapters.get(account_id)
        if adapter is None:
            adapter = CCXTAdapter(config=cfg, vault=self.vault)
            self._ccxt_adapters[account_id] = adapter
        else:
            adapter.config = cfg
        return adapter

    def list_exchange_sources(self) -> list[tuple[str, str]]:
        """Return selectable exchange API sources for fetching pairs & OHLCV data."""
        sources: list[tuple[str, str]] = [
            ("nobitex", f"Nobitex ({self.settings.nobitex.environment})"),
        ]
        for aid, cfg in sorted(self.settings.ccxt_accounts.items()):
            sources.append((f"ccxt:{aid}", f"CCXT: {aid} ({cfg.exchange_id}/{cfg.default_type})"))
        return sources

    async def fetch_exchange_pairs(self, source: str) -> tuple[list[MarketPairInfo], list[str]]:
        """Fetch live tradable pairs and supported timeframes directly from the chosen exchange API."""
        if source == "nobitex":
            pairs = await self.nobitex.fetch_available_pairs(include_margin=True)
            timeframes = self.nobitex.get_supported_timeframes()
            return pairs, timeframes
        if source.startswith("ccxt:"):
            aid = source.split(":", 1)[1]
            adapter = self.get_ccxt_adapter(aid)
            pairs = await adapter.fetch_available_pairs(active_only=True)
            timeframes = await adapter.fetch_supported_timeframes()
            return pairs, timeframes
        raise ValueError(f"Unsupported exchange source: {source}")

    def get_active_pairs(self) -> list[TradingPairSelection]:
        """Return user-configured active API pairs (never falls back to hardcoded defaults)."""
        return [p for p in self.settings.active_pairs if p.enabled]

    def resolve_pair_timeframes(self, pair: TradingPairSelection) -> TimeframeConfig:
        """Resolve effective Regime/Setup/Entry timeframes for a configured trading pair."""
        base_tf = self.settings.active_timeframes
        return TimeframeConfig(
            regime=(pair.regime_tf or base_tf.regime or self.strategy.defaults.timeframes.regime).strip(),
            setup=(pair.setup_tf or base_tf.setup or self.strategy.defaults.timeframes.setup).strip(),
            entry=(pair.entry_tf or base_tf.entry or self.strategy.defaults.timeframes.entry).strip(),
            regime_lookback=base_tf.regime_lookback,
            setup_lookback=base_tf.setup_lookback,
            entry_lookback=base_tf.entry_lookback,
        )

    async def fetch_pair_ohlcv(self, pair: TradingPairSelection, timeframe: str, limit: int = 120) -> pd.DataFrame:
        """Fetch real OHLCV candles for a pair from its configured exchange API."""
        if pair.source == "nobitex":
            return await self.nobitex.fetch_ohlcv(pair.symbol, timeframe=timeframe, limit=limit)
        if pair.source.startswith("ccxt:"):
            aid = pair.source.split(":", 1)[1]
            adapter = self.get_ccxt_adapter(aid)
            return await adapter.fetch_ohlcv(pair.symbol, timeframe=timeframe, limit=limit)
        raise ValueError(f"Unsupported pair source: {pair.source}")

    async def trigger_kill_switch(self, active: bool) -> None:
        self.safety.emergency_kill_switch = active
        save_safety(self.safety, get_safety_path(self.data_dir))
        self.firewall.safety = self.safety
        state_str = "ACTIVATED" if active else "CLEARED"
        await self.db.log_event("WARN" if active else "INFO", "RISK", f"Emergency Kill Switch {state_str}.")
        self.telegram.publish_log("WARN" if active else "INFO", "RISK", f"Emergency Kill Switch {state_str}.")

    async def reset_paper_wallet(self) -> None:
        self.paper_broker.initial_balances = {
            "USDT": self.settings.paper_initial_usdt,
            "IRT": self.settings.paper_initial_irt,
        }
        await self.paper_broker.initialize_wallet(reset=True)
        eq = await self.paper_broker.compute_total_equity("USDT")
        self._peak_equity = eq
        self._daily_start_equity = eq
        await self.db.record_equity_snapshot("control", equity=eq, spot_value=eq)
        await self.db.log_event("INFO", "PAPER", f"Paper wallet reset to {self.settings.paper_initial_usdt} USDT.")

    def _get_role_profile(self, role: str) -> Any:
        pid = self.settings.ai_role_assignments.get(role) or ""
        if pid and pid in self.settings.ai_profiles:
            return self.settings.ai_profiles[pid]
        fb = self.settings.ai_role_assignments.get("fallback_profile") or ""
        if fb and fb in self.settings.ai_profiles:
            return self.settings.ai_profiles[fb]
        return None

    async def evaluate_and_execute_symbol(
        self,
        symbol: str,
        df_entry: pd.DataFrame,
        df_setup: pd.DataFrame | None = None,
        df_regime: pd.DataFrame | None = None,
        timeframes: TimeframeConfig | None = None,
        market_type_override: str | None = None,
    ) -> dict[str, Any]:
        """Run one full MTF -> Quant -> AI Supervisor -> Hard Risk Firewall -> Execution pass."""
        if not self.is_trading_active:
            return {"executed": False, "reason": "Trading paused (vault locked or kill switch active)."}

        tier = self.strategy.resolve_symbol(symbol)
        eff_tf = timeframes or tier.timeframes
        self.mtf_router.update_candles(symbol, eff_tf.entry, df_entry)
        self.mtf_router.update_candles(symbol, eff_tf.setup, df_setup if df_setup is not None else df_entry)
        self.mtf_router.update_candles(symbol, eff_tf.regime, df_regime if df_regime is not None else df_entry)

        entry_norm = self.mtf_router.get_frame(symbol, eff_tf.entry)
        if entry_norm is None or entry_norm.empty:
            return {"executed": False, "symbol": symbol, "reason": f"No candle data available for {symbol} ({eff_tf.entry})."}

        close_series = entry_norm["close"]
        last_price = float(close_series.iloc[-1])
        atr_pct = max(0.005, float(entry_norm["atr_pct"].iloc[-1]))

        ts_res = compute_ts_momentum(
            close_series,
            lookbacks=tier.quant.ts_lookbacks,
            target_vol_annual=tier.quant.vol_target_annual,
        )
        regime_res = detect_market_regime(entry_norm["log_return"])

        # Combine weighted score
        mean_rev = float(-np.clip(entry_norm["return_zscore"].iloc[-1] / 3.0, -1.0, 1.0))
        w = regime_res.strategy_weights
        composite = (
            w["ts_momentum"] * ts_res.signal
            + w["mean_reversion"] * mean_rev
            + w["regime_alignment"] * (ts_res.signal if regime_res.regime == "calm_trend" else mean_rev)
        )

        mtype = MarketType(market_type_override or tier.execution.default_market_type)
        if composite >= tier.quant.entry_threshold:
            action = SignalAction.BUY_SPOT if mtype == MarketType.SPOT else SignalAction.OPEN_LONG
            sl = last_price * (1.0 - tier.quant.triple_barrier_sl_mult * atr_pct)
            tp = last_price * (1.0 + tier.quant.triple_barrier_pt_mult * atr_pct)
        elif composite <= -tier.quant.entry_threshold and mtype != MarketType.SPOT:
            action = SignalAction.OPEN_SHORT
            sl = last_price * (1.0 + tier.quant.triple_barrier_sl_mult * atr_pct)
            tp = last_price * (1.0 - tier.quant.triple_barrier_pt_mult * atr_pct)
        else:
            action = SignalAction.HOLD
            sl = None
            tp = None

        equity = await self.paper_broker.compute_total_equity("USDT")
        self._peak_equity = max(self._peak_equity, equity)
        win_prob = float(np.clip(0.5 + abs(composite) * 0.25, 0.45, 0.80))
        payoff = tier.quant.triple_barrier_pt_mult / max(0.25, tier.quant.triple_barrier_sl_mult)

        sizing = compute_position_size(
            equity=equity,
            entry_price=last_price,
            win_prob=win_prob,
            payoff_ratio=payoff,
            realized_vol_annual=ts_res.realized_vol_annual,
            target_vol_annual=tier.quant.vol_target_annual,
            vol_cap=tier.quant.vol_scalar_cap,
            kelly_fraction=tier.quant.kelly_fraction,
            max_risk_pct=tier.execution.risk_per_trade_pct,
            stop_loss=sl,
            leverage=tier.execution.default_leverage,
        )

        signal = UnifiedSignal(
            exchange=self.paper_broker.name if self.settings.execution_mode != "live" else self.nobitex.name,
            symbol=symbol,
            market_type=mtype,
            action=action,
            order_type="market",
            entry_price=last_price,
            stop_loss=sl,
            take_profits=[TakeProfitTarget(price=tp, close_pct=100.0)] if tp else [],
            sizing=SignalSizing(
                mode="kelly_vol",
                risk_pct=tier.execution.risk_per_trade_pct,
                kelly_multiplier=sizing.fractional_kelly,
                vol_scalar=sizing.vol_scalar,
                computed_notional=sizing.target_notional,
                computed_quantity=sizing.quantity,
            ),
            futures_or_margin=(
                FuturesOrMarginSpec(
                    margin_mode=tier.execution.margin_mode,
                    leverage=tier.execution.default_leverage,
                )
                if mtype != MarketType.SPOT
                else None
            ),
            context=SignalContext(
                regime_tf=eff_tf.regime,
                setup_tf=eff_tf.setup,
                entry_tf=eff_tf.entry,
                regime_state=regime_res.regime,
                confidence=win_prob,
                ai_power_level=self.settings.ai_authority_level,
                reason=f"Composite={composite:.3f}, TS-Mom={ts_res.signal:.3f}, Regime={regime_res.regime}",
            ),
        )

        # AI Supervision
        sup_profile = self._get_role_profile("signal_supervisor")
        sup_res = await self.supervisor.supervise_signal(
            signal=signal,
            ai_level=self.settings.ai_authority_level,
            profile=sup_profile,
            market_snapshot={"last_price": last_price, "atr_pct": atr_pct, "regime": regime_res.regime},
        )
        final_signal = sup_res.signal
        if sup_res.vetoed:
            await self.db.record_signal(final_signal.model_dump(mode="json"), status="ai_vetoed")
            await self.db.log_event("INFO", "AI_VETO", sup_res.note)
            self.telegram.publish_log("INFO", "AI_VETO", sup_res.note)
            return {"executed": False, "symbol": symbol, "signal": final_signal, "reason": sup_res.note}

        # Hard Risk Firewall
        open_positions = await self.paper_broker.fetch_open_positions()
        daily_pnl_pct = ((equity - self._daily_start_equity) / max(1.0, self._daily_start_equity)) * 100.0
        dd_pct = ((self._peak_equity - equity) / max(1.0, self._peak_equity)) * 100.0
        risk_state = PortfolioRiskState(
            equity=equity,
            daily_pnl_pct=daily_pnl_pct,
            drawdown_pct=max(0.0, dd_pct),
            open_positions_count=len(open_positions),
            correlation_group_counts={tier.correlation_group: sum(1 for p in open_positions if p.symbol == symbol)},
        )
        fw = self.firewall.evaluate(
            signal=final_signal,
            state=risk_state,
            ai_level=self.settings.ai_authority_level,
            correlation_group=tier.correlation_group,
        )
        if not fw.allowed:
            msg = f"Risk Firewall blocked {symbol}: {', '.join(fw.reasons)}"
            await self.db.record_signal(final_signal.model_dump(mode="json"), status="risk_vetoed")
            await self.db.log_event("RISK_VETO", "FIREWALL", msg)
            self.telegram.publish_log("RISK_VETO", "FIREWALL", msg)
            return {"executed": False, "symbol": symbol, "signal": final_signal, "reason": msg}

        # Execute on Paper / Shadow / Live
        order_res = await self.paper_broker.execute_signal(final_signal)
        if self.settings.execution_mode == "shadow":
            await self.shadow_broker.execute_signal(final_signal)

        await self.db.record_signal(
            final_signal.model_dump(mode="json"),
            status="executed" if order_res.ok else "failed",
        )
        if final_signal.action != SignalAction.HOLD:
            self.telegram.publish_signal(final_signal)
            new_eq = await self.paper_broker.compute_total_equity("USDT")
            await self.db.record_equity_snapshot("control", equity=new_eq, spot_value=new_eq)

        return {"executed": order_res.ok, "symbol": symbol, "signal": final_signal, "order": order_res}

    async def run_active_pairs_cycle(self) -> list[dict[str, Any]]:
        """Evaluate every user-selected active API pair using its configured timeframes."""
        if not self.is_trading_active:
            return [{"executed": False, "reason": "Trading paused (vault locked or kill switch active)."}]

        active_pairs = self.get_active_pairs()
        if not active_pairs:
            return [
                {
                    "executed": False,
                    "reason": "No active API pairs configured. Fetch and select pairs from an exchange API in Strategy & MTF first.",
                }
            ]

        results: list[dict[str, Any]] = []
        for pair in active_pairs:
            tf = self.resolve_pair_timeframes(pair)
            try:
                df_entry = await self.fetch_pair_ohlcv(pair, tf.entry, limit=tf.entry_lookback)
                df_setup = (
                    df_entry
                    if tf.setup == tf.entry
                    else await self.fetch_pair_ohlcv(pair, tf.setup, limit=tf.setup_lookback)
                )
                df_regime = (
                    df_setup
                    if tf.regime == tf.setup
                    else (
                        df_entry
                        if tf.regime == tf.entry
                        else await self.fetch_pair_ohlcv(pair, tf.regime, limit=tf.regime_lookback)
                    )
                )
                if df_entry.empty:
                    results.append(
                        {
                            "executed": False,
                            "symbol": pair.symbol,
                            "source": pair.source,
                            "reason": f"Exchange API ({pair.source}) returned no candles for {pair.symbol} ({tf.entry}).",
                        }
                    )
                    continue
                res = await self.evaluate_and_execute_symbol(
                    symbol=pair.symbol,
                    df_entry=df_entry,
                    df_setup=df_setup if not df_setup.empty else df_entry,
                    df_regime=df_regime if not df_regime.empty else df_entry,
                    timeframes=tf,
                    market_type_override=pair.market_type,
                )
                res["source"] = pair.source
                res["timeframes"] = {"regime": tf.regime, "setup": tf.setup, "entry": tf.entry}
                results.append(res)
            except Exception as exc:
                results.append(
                    {
                        "executed": False,
                        "symbol": pair.symbol,
                        "source": pair.source,
                        "reason": f"Failed to fetch/evaluate {pair.symbol} from {pair.source}: {exc}",
                    }
                )
        return results
