# EMTrader

**EMTrader** is an AI-supervised quantitative trading application built in pure Python with zero CLI arguments, an encrypted local secret vault (`Scrypt` + `Fernet`), peer-reviewed quantitative models, full native **Nobitex** (Spot + Margin Long/Short) and **CCXT** support, realistic Paper/Shadow trading, optional multi-bot Telegram publishing, and a responsive **FastAPI + NiceGUI** Web UI.

## Quick Start (Zero CLI Arguments)

```bash
pip install -r requirements.txt
python main.py
```

EMTrader starts locally on `http://127.0.0.1:8000`, creates a persistent `data/` folder (executable-safe when frozen via PyInstaller), and opens your browser automatically:
1. On first run, visit `/setup` to set your **Master Password** and create `data/vault.enc`.
2. On subsequent runs, visit `/unlock` to unlock the vault (trading remains paused until unlocked).
3. Configure AI model profiles, AI Authority Level (0–5), Nobitex/CCXT accounts, strategies, and optional Telegram bots entirely through the Web UI.

## Architecture (5 Decoupled Async Layers)

1. **Data & Multi-Timeframe Sync (`core/data/mtf_router.py`)**: Strict bar-close alignment (`available_at = open_time + tf_duration`, backward `merge_asof`) preventing look-ahead bias, `(symbol, timeframe)` Readiness Matrix, and cross-asset scale normalization.
2. **Research-Backed Quant Engine (`core/quant/`)**:
   * Time-Series Momentum (*Moskowitz, Ooi & Pedersen, 2012*)
   * Markov Regime Switching (*Hamilton, 1989*) with fast rolling fallback
   * Volatility-Managed Scaling (*Moreira & Muir, 2017*) & Fractional Kelly (*MacLean, Thorp & Ziemba, 2010*)
   * Hierarchical Risk Parity (*López de Prado, 2016*)
   * Triple-Barrier Labeling, Meta-Labeling & Purged/Embargoed CV (*López de Prado, 2018*)
   * Deflated Sharpe Ratio overfit gate (*Bailey & López de Prado, 2014*)
3. **AI Supervisor & Self-Learning (`core/ai/`)**:
   * Provider-agnostic gateway (`openai_compat`, `anthropic_compat`, `gemini_compat`) with Lowest-Common-Denominator strict JSON schemas
   * Selectable AI Authority Levels **0–5** (Off, Advisory, Signal Supervisor, Bounded Self-Tuner, High Autonomy, Full Control with confirmation modal)
   * Immutable SQLite Mutation Ledger + FinMem layered memory (*Yu et al., 2023*) + TradingAgents-style structured reviews
4. **Hard Risk Firewall (`core/risk/firewall.py`)**: Deterministic checks for daily loss limit, max drawdown, max open positions, correlation-group caps, leverage ceiling, spot-no-short rule, and always-available **Emergency Kill Switch**.
5. **Execution & Publishing (`core/execution/`, `integrations/`)**:
   * Realistic Paper Broker & Shadow A/B engine (Spot + Futures/Margin, liquidation math, funding/borrow fees, conservative SL-before-TP candle order)
   * Native **Nobitex** adapter (Mainnet/Testnet/Custom URL/Proxy, User Token + Ed25519 signing, Spot & Margin Long/Short, RLS/IRT unit conversion, Read-Only mode)
   * Global **CCXT** adapter
   * Optional non-blocking Multi-Bot Telegram Hub (`python-telegram-bot[rate-limiter]`) with Signal & Log lanes and live hot-reload

## Testing & Standalone Build

```bash
# Run full test suite
pytest -v

# Build single-file standalone executable (dist/EMTrader or dist/EMTrader.exe)
python build_standalone.py
```
