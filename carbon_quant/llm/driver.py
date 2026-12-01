from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from carbon_quant.config import AppSettings, LLMProfile, get_settings
from carbon_quant.data.hub import DataHub, get_data_hub
from carbon_quant.llm.prompts import PromptTemplateRegistry


def _validate_safe_llm_base_url(base_url: str) -> str:
    """Validates LLM endpoint URL to prevent SSRF to internal/loopback/metadata hosts."""
    raw = str(base_url or "").strip().rstrip("/")
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("LLM base_url 缺少有效主机名")

    allow_local_http = os.environ.get("CARBON_ALLOW_LOCAL_LLM_HTTP", "").strip() == "1"
    is_local_host = host in ("localhost", "127.0.0.1", "::1")
    if scheme != "https" and not (scheme == "http" and is_local_host and allow_local_http):
        raise ValueError("LLM base_url 仅允许使用 https:// 协议")

    if is_local_host and not allow_local_http:
        raise ValueError("禁止将 LLM base_url 指向本地回环地址")

    def _check_ip(ip_str: str) -> None:
        ip_obj = ipaddress.ip_address(ip_str)
        if ip_obj.is_loopback and allow_local_http and is_local_host:
            return
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"禁止将 LLM base_url 指向内网或保留地址 ({ip_str})")

    try:
        _check_ip(host)
    except ValueError as exc:
        if "禁止将 LLM base_url" in str(exc):
            raise
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0]
                if addr:
                    _check_ip(addr.split("%")[0])
        except socket.gaierror:
            pass
    return raw


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    txt = (raw_text or "").strip()
    if not txt:
        raise ValueError("LLM 返回空内容，无法解析 JSON")
    # Strip markdown code fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost braces
    first, last = txt.find("{"), txt.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(txt[first : last + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"无法从 LLM 输出提取合法 JSON 对象: {txt[:240]}")


class LLMDriver:
    """
    Universal LLM Driver for CarbonQuant.
    - Auto-loads active ChatGPT/Codex key from ~/.cc-switch/cc-switch.db as `default`
      with default model `gpt-6.2-sol`.
    - Supports user-provided custom keys/endpoints/models via .env, local config, or REST API.
    - Supports both OpenAI `/v1/chat/completions` and `/v1/responses` wire formats with auto-fallback.
    - Powers both Web-deployed prompt tasks and Point-in-Time Quant Semantic Analysis.
    """

    def __init__(self, settings: Optional[AppSettings] = None, hub: Optional[DataHub] = None) -> None:
        self.settings = settings or get_settings()
        self.hub = hub or get_data_hub()
        self._custom_templates: Dict[str, Dict[str, Any]] = {}

    def list_profiles(self) -> List[Dict[str, Any]]:
        profiles = self.settings.load_llm_profiles()
        return [p.masked_dict() for p in profiles.values()]

    def upsert_profile(
        self,
        name: str,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-6.2-sol",
        wire_api: str = "auto",
        provider_label: str = "",
    ) -> Dict[str, Any]:
        existing = self.settings.load_llm_profiles().get(name)
        raw_url = base_url.strip().rstrip("/") or (existing.base_url.rstrip("/") if existing else "https://api.openai.com")
        effective_url = _validate_safe_llm_base_url(raw_url)
        if existing and effective_url != existing.base_url.rstrip("/") and not api_key.strip():
            raise ValueError("Changing base_url requires providing a new explicit api_key")
        effective_key = api_key.strip() or (existing.api_key if existing else "")
        prof = LLMProfile(
            name=name.strip(),
            base_url=effective_url,
            api_key=effective_key,
            model=model.strip() or self.settings.default_model,
            wire_api=wire_api,
            source="user_custom",
            provider_label=provider_label or name,
            enabled=True,
        )
        self.settings.save_local_profile(prof)
        return prof.masked_dict()

    def _resolve_profile(self, profile_name: Optional[str] = None, model_override: Optional[str] = None) -> LLMProfile:
        profiles = self.settings.load_llm_profiles()
        target = profile_name or self.settings.raw.get("llm", {}).get("default_profile", "default")
        prof = profiles.get(target) or profiles.get("default")
        if not prof or not prof.api_key:
            raise RuntimeError(
                f"未找到可用的 LLM Key 配置 (profile={target})。"
                "请在网页端『LLM驱动中心』填入自定义 Key，或在环境变量设置 CARBON_LLM_API_KEY，或检查 cc-switch 当前选中的 Codex 供应商。"
            )
        if model_override:
            return LLMProfile(
                name=prof.name,
                base_url=prof.base_url,
                api_key=prof.api_key,
                model=model_override.strip(),
                wire_api=prof.wire_api,
                source=prof.source,
                provider_label=prof.provider_label,
                enabled=prof.enabled,
            )
        return prof

    @staticmethod
    def _build_api_root(base_url: str) -> str:
        b = base_url.rstrip("/")
        if b.endswith("/v1"):
            return b
        return b + "/v1"

    def _call_chat_completions(
        self,
        prof: LLMProfile,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        url = self._build_api_root(prof.base_url) + "/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload: Dict[str, Any] = {
            "model": prof.model,
            "messages": messages,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {prof.api_key}", "Content-Type": "application/json"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = msg.get("content") or ""
        return {
            "text": text,
            "model": data.get("model") or prof.model,
            "usage": data.get("usage") or {},
            "wire_used": "chat_completions",
        }

    def _call_responses_api(
        self,
        prof: LLMProfile,
        system_prompt: str,
        user_prompt: str,
        timeout_sec: float,
    ) -> Dict[str, Any]:
        url = self._build_api_root(prof.base_url) + "/responses"
        input_items = []
        if system_prompt:
            input_items.append({"role": "developer", "content": system_prompt})
        input_items.append({"role": "user", "content": user_prompt})
        payload: Dict[str, Any] = {
            "model": prof.model,
            "input": input_items,
        }
        headers = {"Authorization": f"Bearer {prof.api_key}", "Content-Type": "application/json"}
        resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        # Extract output_text across OpenAI Responses format
        text_parts: List[str] = []
        if isinstance(data.get("output_text"), str) and data["output_text"]:
            text_parts.append(data["output_text"])
        else:
            for item in data.get("output") or []:
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text") and c.get("text"):
                        text_parts.append(str(c["text"]))
        return {
            "text": "\n".join(text_parts).strip(),
            "model": data.get("model") or prof.model,
            "usage": data.get("usage") or {},
            "wire_used": "responses",
        }

    def invoke(
        self,
        user_prompt: str,
        system_prompt: str = "",
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
        expect_json: bool = False,
        temperature: float = 0.2,
        task_type: str = "generic",
    ) -> Dict[str, Any]:
        prof = self._resolve_profile(profile_name=profile_name, model_override=model)
        timeout_sec = float(self.settings.raw.get("llm", {}).get("timeout_seconds", 60))
        max_retries = int(self.settings.raw.get("llm", {}).get("max_retries", 2))
        task_id = f"llm_{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()

        last_err: Optional[Exception] = None
        raw_res: Optional[Dict[str, Any]] = None

        wire_order = (
            ["responses", "chat_completions"]
            if prof.wire_api == "responses"
            else (["chat_completions"] if prof.wire_api == "chat_completions" else ["chat_completions", "responses"])
        )

        for attempt in range(max_retries + 1):
            for wire in wire_order:
                try:
                    if wire == "chat_completions":
                        raw_res = self._call_chat_completions(prof, system_prompt, user_prompt, temperature, timeout_sec)
                    else:
                        raw_res = self._call_responses_api(prof, system_prompt, user_prompt, timeout_sec)
                    if raw_res and raw_res.get("text"):
                        break
                except Exception as exc:
                    last_err = exc
                    continue
            if raw_res and raw_res.get("text"):
                break
            time.sleep(0.6 * (attempt + 1))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not raw_res or not raw_res.get("text"):
            err_msg = f"LLM 调用失败 ({prof.base_url} / {prof.model}): {last_err}"
            self._log_task(task_id, task_type, prof.name, prof.model, user_prompt[:300], {"error": err_msg}, latency_ms, "ERROR")
            raise RuntimeError(err_msg)

        parsed_json: Optional[Dict[str, Any]] = None
        if expect_json:
            parsed_json = _extract_json_object(raw_res["text"])

        result_payload = {
            "task_id": task_id,
            "status": "OK",
            "profile": prof.name,
            "provider_source": prof.source,
            "model": raw_res["model"],
            "wire_used": raw_res["wire_used"],
            "latency_ms": latency_ms,
            "usage": raw_res["usage"],
            "text": raw_res["text"],
            "json": parsed_json,
        }
        self._log_task(
            task_id,
            task_type,
            prof.name,
            raw_res["model"],
            user_prompt[:300],
            {"text": raw_res["text"][:2000], "json": parsed_json},
            latency_ms,
            "OK",
        )
        return result_payload

    def invoke_template(
        self,
        template_id: str,
        variables: Dict[str, Any],
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
        expect_json_override: Optional[bool] = None,
    ) -> Dict[str, Any]:
        rendered = PromptTemplateRegistry.render(template_id, variables)
        expect_json = rendered["expect_json"] if expect_json_override is None else expect_json_override
        return self.invoke(
            user_prompt=rendered["user_prompt"],
            system_prompt=rendered["system_prompt"],
            profile_name=profile_name,
            model=model,
            expect_json=expect_json,
            task_type=f"template:{template_id}",
        )

    def execute_web_task(
        self,
        task_goal: str,
        context_data: Any = "",
        constraints: str = "",
        expect_json: bool = False,
        auto_synthesize_prompt: bool = False,
        profile_name: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generic Web Task Executor: optionally synthesizes an optimized prompt first,
        then executes the user's deployed task and logs full trace.
        """
        synthesized_meta: Optional[Dict[str, Any]] = None
        if auto_synthesize_prompt:
            syn = self.invoke_template(
                "prompt_synthesizer",
                {"raw_intent": task_goal, "scenario": constraints or "Web自动化与分析任务"},
                profile_name=profile_name,
                model=model,
            )
            synthesized_meta = syn.get("json")
            if synthesized_meta and synthesized_meta.get("system_prompt"):
                ctx_str = (
                    json.dumps(context_data, ensure_ascii=False, indent=2)
                    if isinstance(context_data, (dict, list))
                    else str(context_data)
                )
                up = f"{synthesized_meta.get('user_prompt_template', task_goal)}\n\n【输入数据】\n{ctx_str}\n{constraints}"
                res = self.invoke(
                    user_prompt=up,
                    system_prompt=str(synthesized_meta["system_prompt"]),
                    profile_name=profile_name,
                    model=model,
                    expect_json=expect_json,
                    task_type="web_synthesized_task",
                )
                res["synthesized_prompt"] = synthesized_meta
                return res

        return self.invoke_template(
            "web_generic_task",
            {"task_goal": task_goal, "context_data": context_data, "constraints": constraints},
            profile_name=profile_name,
            model=model,
            expect_json_override=expect_json,
        )

    def _log_task(
        self,
        task_id: str,
        task_type: str,
        profile_name: str,
        model_used: str,
        prompt_preview: str,
        response_obj: Dict[str, Any],
        latency_ms: float,
        status: str,
    ) -> None:
        conn = self.hub._connect()
        try:
            conn.execute(
                """
                INSERT INTO llm_tasks (task_id, created_at, task_type, profile_name, model_used, prompt_preview, response_json, latency_ms, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    datetime.now(timezone.utc).isoformat(),
                    task_type,
                    profile_name,
                    model_used,
                    prompt_preview,
                    json.dumps(response_obj, ensure_ascii=False),
                    latency_ms,
                    status,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_recent_tasks(self, limit: int = 30) -> List[Dict[str, Any]]:
        conn = self.hub._connect()
        try:
            rows = conn.execute("SELECT * FROM llm_tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["response"] = json.loads(d.pop("response_json") or "{}")
                except Exception:
                    d["response"] = {}
                out.append(d)
            return out
        finally:
            conn.close()


_DRIVER_SINGLETON: Optional[LLMDriver] = None


def get_llm_driver() -> LLMDriver:
    global _DRIVER_SINGLETON
    if _DRIVER_SINGLETON is None:
        _DRIVER_SINGLETON = LLMDriver()
    return _DRIVER_SINGLETON
