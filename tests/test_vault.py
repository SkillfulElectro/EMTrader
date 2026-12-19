"""Tests for encrypted SecretVault (Scrypt + Fernet + atomic persistence + masked hints)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.vault import SecretVault, VaultAuthError, VaultError, VaultLockedError, mask_secret


def test_vault_initialize_unlock_and_no_plaintext(tmp_path: Path) -> None:
    vault_file = tmp_path / "vault.enc"
    vault = SecretVault(vault_path=vault_file)
    assert not vault.exists
    assert not vault.is_unlocked

    vault.initialize("StrongMasterPass123!")
    assert vault.exists
    assert vault.is_unlocked

    vault.set_secret("openai_api_key", "sk-super-secret-value-998877")
    vault.set_secret("nobitex_token", "nbx-token-1234567890")

    # Verify disk file contains no plaintext secrets
    raw_disk = vault_file.read_text(encoding="utf-8")
    assert "sk-super-secret-value-998877" not in raw_disk
    assert "nbx-token-1234567890" not in raw_disk
    parsed = json.loads(raw_disk)
    assert parsed["version"] == 1
    assert "ciphertext" in parsed and "salt" in parsed

    # Masked hints never leak full secret
    hint = vault.get_masked_hint("openai_api_key")
    assert "super-secret" not in hint
    assert hint.startswith("sk-s") and hint.endswith("8877")

    # Lock clears memory
    vault.lock()
    assert not vault.is_unlocked
    with pytest.raises(VaultLockedError):
        vault.get_secret("openai_api_key")

    # Wrong password rejected
    with pytest.raises(VaultAuthError):
        vault.unlock("WrongPassword999")

    # Correct password unlocks and restores secrets
    assert vault.unlock("StrongMasterPass123!") is True
    assert vault.get_secret("openai_api_key") == "sk-super-secret-value-998877"
    assert vault.get_secret("nobitex_token") == "nbx-token-1234567890"


def test_vault_password_rotation_and_short_password(tmp_path: Path) -> None:
    vault = SecretVault(vault_path=tmp_path / "vault.enc")
    with pytest.raises(VaultError):
        vault.initialize("123")

    vault.initialize("InitialPass99")
    vault.set_secret("tg_bot", "123456:ABCDEF_SECRET_TOKEN")
    vault.change_master_password("InitialPass99", "RotatedPass88!")

    vault.lock()
    with pytest.raises(VaultAuthError):
        vault.unlock("InitialPass99")
    assert vault.unlock("RotatedPass88!") is True
    assert vault.get_secret("tg_bot") == "123456:ABCDEF_SECRET_TOKEN"
    assert mask_secret("abcd") == "****"
