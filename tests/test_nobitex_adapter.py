"""Tests for NobitexAdapter (Ed25519 signing, Token auth, Spot & Margin payloads, Read-Only, Rate-limit)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

from core.config_schema import NobitexAccountConfig
from core.execution.nobitex import (
    NobitexAdapter,
    NobitexReadOnlyError,
    irt_to_rls,
    rls_to_irt,
    sign_nobitex_ed25519,
)
from core.vault import SecretVault


def test_ed25519_signature_matches_nobitex_spec() -> None:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()

    ts = 1766000000
    method = "POST"
    path = "/margin/orders/add"
    body = b'{"side":"sell","srcCurrency":"btc","dstCurrency":"usdt","amount":"0.01"}'

    sig_b64 = sign_nobitex_ed25519(priv, ts, method, path, body)
    sig_bytes = base64.urlsafe_b64decode(sig_b64.encode("ascii"))
    expected_msg = f"{ts}{method}{path}".encode("utf-8") + body

    # Raises InvalidSignature if wrong
    pub.verify(sig_bytes, expected_msg)
    assert rls_to_irt(100_000) == 10_000.0
    assert irt_to_rls(10_000) == 100_000.0


@pytest.mark.asyncio
async def test_nobitex_spot_margin_readonly_and_backoff(tmp_path: Path) -> None:
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode("utf-8")

    vault = SecretVault(tmp_path / "vault.enc")
    vault.initialize("NobitexPass123")
    vault.set_secret("nobitex_public_key", "pub-key-demo")
    vault.set_secret("nobitex_private_key", priv_pem)

    captured_requests: list[httpx.Request] = []
    call_counter = {"stats": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/market/stats":
            call_counter["stats"] += 1
            if call_counter["stats"] == 1:
                return httpx.Response(429, json={"status": "failed", "code": "throttled", "backOff": 0.01})
            return httpx.Response(200, json={"status": "ok", "stats": {"btc-usdt": {"latest": "95000"}}})
        if request.url.path == "/market/orders/add":
            return httpx.Response(200, json={"status": "ok", "order": {"id": 101, "status": "Active"}})
        if request.url.path == "/margin/orders/add":
            return httpx.Response(200, json={"status": "ok", "order": {"id": 202, "status": "Active"}})
        if request.url.path == "/positions/55/close":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/positions/55/edit-collateral":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404, json={"status": "failed"})

    transport = httpx.MockTransport(handler)

    # Read-only blocks mutations
    ro_cfg = NobitexAccountConfig(enabled=True, environment="testnet", auth_mode="ed25519", read_only=True)
    ro_adapter = NobitexAdapter(ro_cfg, vault=vault, transport=transport)
    with pytest.raises(NobitexReadOnlyError):
        await ro_adapter.add_spot_order("BTC/USDT", "buy", 0.01, price=90_000.0)

    # Writable mode + automatic backoff retry on 429
    rw_cfg = NobitexAccountConfig(enabled=True, environment="testnet", auth_mode="ed25519", read_only=False)
    adapter = NobitexAdapter(rw_cfg, vault=vault, transport=transport)
    stats = await adapter.get_market_stats("btc", "usdt")
    assert stats["status"] == "ok"
    assert call_counter["stats"] == 2

    # Spot order payload & Ed25519 headers
    spot_res = await adapter.add_spot_order("BTCIRT", "buy", 0.005, price=5_000_000_000.0, execution="limit")
    assert spot_res["status"] == "ok"
    spot_req = [r for r in captured_requests if r.url.path == "/market/orders/add"][0]
    assert spot_req.headers["Nobitex-Key"] == "pub-key-demo"
    assert "Nobitex-Signature" in spot_req.headers
    assert "Nobitex-Timestamp" in spot_req.headers
    spot_body = json.loads(spot_req.content.decode("utf-8"))
    assert spot_body["srcCurrency"] == "btc" and spot_body["dstCurrency"] == "rls"

    # Margin short order payload + position close + edit collateral
    margin_res = await adapter.add_margin_order("BTC/USDT", "sell", 0.02, leverage=3.0, stop_loss=98_000.0, take_profit=88_000.0)
    assert margin_res["status"] == "ok"
    m_req = [r for r in captured_requests if r.url.path == "/margin/orders/add"][0]
    m_body = json.loads(m_req.content.decode("utf-8"))
    assert m_body["side"] == "sell" and m_body["leverage"] == "3.0"
    assert m_body["stopLossPrice"] == "98000.0"

    close_res = await adapter.close_margin_position(55, amount=0.02)
    assert close_res["status"] == "ok"
    col_res = await adapter.edit_margin_collateral(55, collateral=500.0)
    assert col_res["status"] == "ok"
