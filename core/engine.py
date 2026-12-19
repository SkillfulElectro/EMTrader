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
    load_safety,
    load_settings,
    load_strategy,
    save_safety,
    save_settings,
    save_strategy,
)
from core.data.mtf_router import MTFRouter
from core.database import Database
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
    ) -> dict[str, Any]:
        """Run one full MTF -> Quant -> AI Supervisor -> Hard Risk Firewall -> Execution pass."""
        if not self.is_trading_active:
            return {"executed": False, "reason": "Trading paused (vault locked or kill switch active)."}

        tier = self.strategy.resolve_symbol(symbol)
        self.mtf_router.update_candles(symbol, tier.timeframes.entry, df_entry)
        self.mtf_router.update_candles(symbol, tier.timeframes.setup, df_setup if df_setup is not None else df_entry)
        self.mtf_router.update_candles(symbol, tier.timeframes.regime, df_regime if df_regime is not None else df_entry)

        entry_norm = self.mtf_router.get_frame(symbol, tier.timeframes.entry)
        assert entry_norm is not None and not entry_norm.empty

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

        mtype = MarketType(tier.execution.default_market_type)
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
                regime_tf=tier.timeframes.regime,
                setup_tf=tier.timeframes.setup,
                entry_tf=tier.timeframes.entry,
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
            return {"executed": False, "signal": final_signal, "reason": sup_res.note}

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
            return {"executed": False, "signal": final_signal, "reason": msg}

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

        return {"executed": order_res.ok, "signal": final_signal, "order": order_res}
