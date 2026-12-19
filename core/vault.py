"""Encrypted local secret vault using Scrypt KDF + Fernet with atomic writes."""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from core.paths import get_vault_path

VAULT_VERSION = 1
SCRYPT_N = 2**15  # 32768 - strong yet responsive in interactive login
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_LEN = 32


class VaultError(Exception):
    """Base error for vault operations."""


class VaultLockedError(VaultError):
    """Raised when accessing secrets while vault is locked."""


class VaultAuthError(VaultError):
    """Raised when unlocking with an invalid master password."""


def mask_secret(value: str | None) -> str:
    """Return a non-reversible masked hint suitable for UI display."""
    if not value:
        return ""
    length = len(value)
    if length <= 4:
        return "*" * length
    if length <= 10:
        return f"{value[:2]}{'*' * (length - 4)}{value[-2:]}"
    return f"{value[:4]}...{value[-4:]}"


def _derive_fernet_key(password: str, salt: bytes, n: int = SCRYPT_N, r: int = SCRYPT_R, p: int = SCRYPT_P) -> bytes:
    kdf = Scrypt(salt=salt, length=SCRYPT_LEN, n=n, r=r, p=p)
    raw_key = kdf.derive(password.encode("utf-8"))
    return base64.urlsafe_b64encode(raw_key)


class SecretVault:
    """Encrypted key-value secret store backed by ``data/vault.enc``."""

    def __init__(self, vault_path: Path | None = None) -> None:
        self.vault_path: Path = vault_path or get_vault_path()
        self._fernet: Fernet | None = None
        self._salt: bytes | None = None
        self._kdf_params: dict[str, int] = {"n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P}
        self._secrets: dict[str, str] = {}
        self._unlocked: bool = False

    @property
    def exists(self) -> bool:
        return self.vault_path.exists()

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    def initialize(self, master_password: str, initial_secrets: dict[str, str] | None = None) -> None:
        """Create a brand new encrypted vault protected by ``master_password``."""
        if not master_password or len(master_password) < 6:
            raise VaultError("Master password must be at least 6 characters long.")
        self._salt = os.urandom(16)
        self._kdf_params = {"n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P}
        key = _derive_fernet_key(master_password, self._salt, **self._kdf_params)
        self._fernet = Fernet(key)
        self._secrets = dict(initial_secrets or {})
        self._unlocked = True
        self._persist()

    def unlock(self, master_password: str) -> bool:
        """Unlock an existing vault using ``master_password``."""
        if not self.exists:
            raise VaultError("Vault file does not exist. Run setup first.")
        try:
            envelope = json.loads(self.vault_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise VaultError(f"Corrupted vault file: {exc}") from exc

        salt = base64.urlsafe_b64decode(envelope["salt"].encode("ascii"))
        params = envelope.get("kdf", {"n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P})
        token = envelope["ciphertext"].encode("ascii")

        key = _derive_fernet_key(
            master_password,
            salt,
            n=int(params["n"]),
            r=int(params["r"]),
            p=int(params["p"]),
        )
        fernet = Fernet(key)
        try:
            plaintext = fernet.decrypt(token)
        except InvalidToken as exc:
            raise VaultAuthError("Invalid master password.") from exc

        data = json.loads(plaintext.decode("utf-8"))
        if not isinstance(data, dict):
            raise VaultError("Invalid decrypted vault payload.")

        self._salt = salt
        self._kdf_params = {"n": int(params["n"]), "r": int(params["r"]), "p": int(params["p"])}
        self._fernet = fernet
        self._secrets = {str(k): str(v) for k, v in data.items()}
        self._unlocked = True
        return True

    def lock(self) -> None:
        """Clear decrypted secrets from memory and lock the vault."""
        self._secrets.clear()
        self._fernet = None
        self._unlocked = False

    def _require_unlocked(self) -> None:
        if not self._unlocked or self._fernet is None:
            raise VaultLockedError("Vault is locked. Unlock with Master Password first.")

    def set_secret(self, key: str, value: str) -> None:
        self._require_unlocked()
        if not key:
            raise VaultError("Secret key must be non-empty.")
        self._secrets[key] = value
        self._persist()

    def set_many(self, items: dict[str, str]) -> None:
        self._require_unlocked()
        for k, v in items.items():
            if v is not None:
                self._secrets[str(k)] = str(v)
        self._persist()

    def get_secret(self, key: str, default: str | None = None) -> str | None:
        self._require_unlocked()
        return self._secrets.get(key, default)

    def delete_secret(self, key: str) -> bool:
        self._require_unlocked()
        existed = key in self._secrets
        if existed:
            del self._secrets[key]
            self._persist()
        return existed

    def has_secret(self, key: str) -> bool:
        self._require_unlocked()
        return bool(self._secrets.get(key))

    def get_masked_hint(self, key: str) -> str:
        """Return only a masked hint for UI display; never raw secret text."""
        self._require_unlocked()
        return mask_secret(self._secrets.get(key, ""))

    def list_masked_hints(self) -> dict[str, str]:
        self._require_unlocked()
        return {k: mask_secret(v) for k, v in self._secrets.items()}

    def change_master_password(self, old_password: str, new_password: str) -> None:
        if not new_password or len(new_password) < 6:
            raise VaultError("New master password must be at least 6 characters long.")
        self.unlock(old_password)
        snapshot = dict(self._secrets)
        self.initialize(new_password, initial_secrets=snapshot)

    def _persist(self) -> None:
        self._require_unlocked()
        assert self._fernet is not None and self._salt is not None
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        payload_bytes = json.dumps(self._secrets, sort_keys=True).encode("utf-8")
        ciphertext = self._fernet.encrypt(payload_bytes).decode("ascii")
        envelope: dict[str, Any] = {
            "version": VAULT_VERSION,
            "kdf": self._kdf_params,
            "salt": base64.urlsafe_b64encode(self._salt).decode("ascii"),
            "ciphertext": ciphertext,
        }
        serialized = json.dumps(envelope, indent=2).encode("utf-8")

        # Atomic temp-file write + replace
        fd, tmp_name = tempfile.mkstemp(prefix=".vault_", suffix=".tmp", dir=str(self.vault_path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.vault_path)
            try:
                os.chmod(self.vault_path, 0o600)
            except OSError:
                pass
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
