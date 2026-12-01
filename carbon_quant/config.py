from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
SETTINGS_FILE = CONFIG_DIR / "settings.yaml"
LOCAL_PROFILES_FILE = CONFIG_DIR / "llm_profiles.local.json"


@dataclass
class LLMProfile:
    name: str
    base_url: str
    api_key: str
    model: str = "gpt-6.2-sol"
    wire_api: str = "auto"  # 'auto' | 'chat_completions' | 'responses'
    source: str = "custom"
    provider_label: str = ""
    enabled: bool = True

    def masked_dict(self) -> Dict[str, Any]:
        k = self.api_key or ""
        if len(k) > 10:
            masked = f"{k[:6]}...{k[-4:]}"
        elif k:
            masked = "***"
        else:
            masked = "(empty)"
        return {
            "name": self.name,
            "base_url": self.base_url,
            "api_key_masked": masked,
            "has_api_key": bool(k),
            "model": self.model,
            "wire_api": self.wire_api,
            "source": self.source,
            "provider_label": self.provider_label,
            "enabled": self.enabled,
        }


def _load_dotenv_if_exists(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def discover_cc_switch_default_profile(default_model: str = "gpt-6.2-sol") -> Optional[LLMProfile]:
    """
    Extract the currently selected ChatGPT / Codex provider key & base_url from
    ~/.cc-switch/cc-switch.db (with fallback to ~/.codex/config.toml + auth.json).
    Never writes raw keys into tracked repository files.
    """
    home = Path.home()
    cc_db = home / ".cc-switch" / "cc-switch.db"
    if cc_db.exists():
        try:
            conn = sqlite3.connect(f"file:{cc_db.as_posix()}?mode=ro", uri=True)
            cur = conn.cursor()
            row = cur.execute(
                "SELECT id, name, settings_config, website_url "
                "FROM providers WHERE app_type='codex' AND is_current=1 LIMIT 1"
            ).fetchone()
            if not row:
                row = cur.execute(
                    "SELECT id, name, settings_config, website_url "
                    "FROM providers WHERE app_type='codex' AND settings_config LIKE '%OPENAI_API_KEY%' "
                    "ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
            conn.close()
            if row:
                prov_id, prov_name, raw_cfg, website_url = row
                cfg = json.loads(raw_cfg or "{}")
                api_key = (cfg.get("auth") or {}).get("OPENAI_API_KEY") or ""
                toml_str = cfg.get("config") or ""
                m_url = re.search(r'base_url\s*=\s*"([^"]+)"', toml_str)
                base_url = (m_url.group(1) if m_url else (website_url or "https://api.openai.com")).rstrip("/")
                m_wire = re.search(r'wire_api\s*=\s*"([^"]+)"', toml_str)
                wire_api = m_wire.group(1) if m_wire else "auto"
                if api_key and base_url:
                    return LLMProfile(
                        name="default",
                        base_url=base_url,
                        api_key=api_key,
                        model=default_model,
                        wire_api="auto" if wire_api in ("responses", "chat_completions", "auto") else "auto",
                        source=f"cc-switch:{prov_id}",
                        provider_label=str(prov_name or prov_id),
                        enabled=True,
                    )
        except Exception:
            pass

    # Fallback: ~/.codex/auth.json + ~/.codex/config.toml
    codex_auth = home / ".codex" / "auth.json"
    codex_cfg = home / ".codex" / "config.toml"
    if codex_auth.exists() and codex_cfg.exists():
        try:
            auth_obj = json.loads(codex_auth.read_text(encoding="utf-8", errors="ignore"))
            api_key = auth_obj.get("OPENAI_API_KEY") or ""
            cfg_txt = codex_cfg.read_text(encoding="utf-8", errors="ignore")
            m_url = re.search(r'base_url\s*=\s*"([^"]+)"', cfg_txt)
            base_url = (m_url.group(1) if m_url else "https://api.openai.com").rstrip("/")
            if api_key:
                return LLMProfile(
                    name="default",
                    base_url=base_url,
                    api_key=api_key,
                    model=default_model,
                    wire_api="auto",
                    source="codex-config",
                    provider_label="codex",
                    enabled=True,
                )
        except Exception:
            pass
    return None


@dataclass
class AppSettings:
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def data_dir(self) -> Path:
        rel = self.raw.get("system", {}).get("data_dir", "data_store")
        p = Path(rel)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def db_path(self) -> Path:
        env_db = os.environ.get("CARBON_QUANT_DB_PATH", "").strip()
        if env_db:
            p = Path(env_db)
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
        return self.data_dir / "carbon_quant.db"

    @property
    def host(self) -> str:
        return os.environ.get("CARBON_HOST", self.raw.get("system", {}).get("host", "127.0.0.1"))

    @property
    def port(self) -> int:
        return int(os.environ.get("CARBON_PORT", self.raw.get("system", {}).get("port", 8688)))

    @property
    def default_model(self) -> str:
        return os.environ.get(
            "CARBON_LLM_MODEL",
            self.raw.get("llm", {}).get("default_model", "gpt-6.2-sol"),
        )

    @property
    def enable_web_llm(self) -> bool:
        env_v = os.environ.get("CARBON_ENABLE_WEB_LLM", "").strip().lower()
        if env_v in ("1", "true", "yes", "on"):
            return True
        if env_v in ("0", "false", "no", "off"):
            return False
        return bool(self.raw.get("llm", {}).get("enable_web_llm", False))

    @property
    def admin_token(self) -> str:
        return os.environ.get("CARBON_ADMIN_TOKEN", "").strip()

    @staticmethod
    def mask_public_llm_status(enable_web_llm: bool) -> Dict[str, Any]:
        return {
            "enabled": bool(enable_web_llm),
            "mode": "internal_only" if not enable_web_llm else "web_enabled",
            "profiles": [],
        }

    def load_llm_profiles(self) -> Dict[str, LLMProfile]:
        profiles: Dict[str, LLMProfile] = {}

        # 1. Auto-discover cc-switch active ChatGPT/Codex provider as 'default'
        if self.raw.get("llm", {}).get("cc_switch_db_auto_discover", True):
            cc_prof = discover_cc_switch_default_profile(default_model=self.default_model)
            if cc_prof:
                profiles["default"] = cc_prof

        # 2. Merge gitignored local custom profiles if user saved any via API/Web/file
        if LOCAL_PROFILES_FILE.exists():
            try:
                items = json.loads(LOCAL_PROFILES_FILE.read_text(encoding="utf-8"))
                if isinstance(items, dict):
                    for k, v in items.items():
                        if isinstance(v, dict):
                            # Allow updating model/base_url while inheriting cc-switch key if api_key omitted
                            existing = profiles.get(k)
                            api_key = v.get("api_key") or (existing.api_key if existing else "")
                            base_url = (v.get("base_url") or (existing.base_url if existing else "")).rstrip("/")
                            model = v.get("model") or (existing.model if existing else self.default_model)
                            profiles[k] = LLMProfile(
                                name=k,
                                base_url=base_url,
                                api_key=api_key,
                                model=model,
                                wire_api=v.get("wire_api", "auto"),
                                source=v.get("source", "local_override"),
                                provider_label=v.get("provider_label", k),
                                enabled=bool(v.get("enabled", True)),
                            )
            except Exception:
                pass

        # 3. Environment variable highest-priority override (for user's own external key arrangement)
        env_key = os.environ.get("CARBON_LLM_API_KEY", "").strip()
        env_url = os.environ.get("CARBON_LLM_BASE_URL", "").strip()
        env_model = os.environ.get("CARBON_LLM_MODEL", "").strip()
        if env_key:
            base = (env_url or (profiles["default"].base_url if "default" in profiles else "https://api.openai.com")).rstrip("/")
            profiles["default"] = LLMProfile(
                name="default",
                base_url=base,
                api_key=env_key,
                model=env_model or self.default_model,
                wire_api="auto",
                source="env:CARBON_LLM_API_KEY",
                provider_label="custom-env",
                enabled=True,
            )

        return profiles

    def save_local_profile(self, profile: LLMProfile) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        current: Dict[str, Any] = {}
        if LOCAL_PROFILES_FILE.exists():
            try:
                current = json.loads(LOCAL_PROFILES_FILE.read_text(encoding="utf-8"))
            except Exception:
                current = {}
        current[profile.name] = {
            "name": profile.name,
            "base_url": profile.base_url,
            "api_key": profile.api_key,
            "model": profile.model,
            "wire_api": profile.wire_api,
            "source": "user_custom",
            "provider_label": profile.provider_label or profile.name,
            "enabled": profile.enabled,
        }
        LOCAL_PROFILES_FILE.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


_SETTINGS_SINGLETON: Optional[AppSettings] = None


def get_settings(reload: bool = False) -> AppSettings:
    global _SETTINGS_SINGLETON
    if _SETTINGS_SINGLETON is None or reload:
        _load_dotenv_if_exists(PROJECT_ROOT / ".env")
        raw = {}
        if SETTINGS_FILE.exists():
            raw = yaml.safe_load(SETTINGS_FILE.read_text(encoding="utf-8")) or {}
        _SETTINGS_SINGLETON = AppSettings(raw=raw)
    return _SETTINGS_SINGLETON
