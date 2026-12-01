from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carbon_quant.config import discover_cc_switch_default_profile

SSH_HOST = "portfolio-server"


def run_remote_bash(script: str, timeout: int = 180) -> str:
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", SSH_HOST, "tr -d '\\r' | bash -s"],
        input=script.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    out = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Remote bash failed (code={proc.returncode}):\n{out}")
    return out


def stream_tar_to_remote(local_root: Path, include_items: list[str], remote_dest: str, timeout: int = 600) -> None:
    """
    Streams an UNCOMPRESSED tar archive directly into `ssh portfolio-server tar -xf - -C <remote_dest>`
    so the local Windows PC uses near-zero CPU!
    """
    ssh_proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", SSH_HOST, f"mkdir -p {remote_dest} && tar -xf - -C {remote_dest}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert ssh_proc.stdin is not None
    with tarfile.open(mode="w|", fileobj=ssh_proc.stdin) as tf:
        for rel in include_items:
            p = local_root / rel
            if not p.exists():
                continue
            tf.add(str(p), arcname=rel, filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc") or "llm_profiles.local.json" in ti.name) else ti)
    ssh_proc.stdin.close()
    out, _ = ssh_proc.communicate(timeout=timeout)
    if ssh_proc.returncode != 0:
        raise RuntimeError(f"Tar stream to {remote_dest} failed:\n{out.decode('utf-8', errors='replace')}")


def main() -> None:
    bootstrap_data_store = ("--bootstrap-data-store" in sys.argv) and ("--confirm-overwrite-remote-db" in sys.argv)
    if "--bootstrap-data-store" in sys.argv and not bootstrap_data_store:
        raise RuntimeError(
            "Refusing to overwrite remote /srv/quant/data_store without explicit --confirm-overwrite-remote-db flag!"
        )
    code_only = not bootstrap_data_store
    sync_llm_profile = "--sync-llm-profile" in sys.argv
    t0 = time.time()
    if not code_only:
        print("=== [1/6] FULL BOOTSTRAP: Installing packages & overwriting remote /srv/quant/data_store ===", flush=True)
        prep_sh = """
set -euo pipefail
/home/richard/.local/bin/uv pip install --python /srv/quant/.venv/bin/python requests lightgbm

echo "== Stopping & disabling old quant services =="
for svc in quant-api quant-worker quant-agent quant-explore quant-event-search quant-cloud-code quant-explorer; do
    sudo -n systemctl disable --now "${svc}.service" 2>/dev/null || true
    sudo -n rm -f "/etc/systemd/system/${svc}.service"
done
sudo -n systemctl daemon-reload

echo "== Removing old project code while keeping /srv/quant/var/data market warehouse =="
rm -rf /srv/quant/app /srv/quant/staging /srv/quant/work /srv/quant/tools
rm -rf /srv/quant/var/data/exploration /srv/quant/var/data/probability_research /srv/quant/var/data/research /srv/quant/var/data/models /srv/quant/var/data/app.db*
mkdir -p /srv/quant/app /srv/quant/data_store
df -h /
"""
        print(run_remote_bash(prep_sh, timeout=240), flush=True)
    else:
        print("=== [1/6] Safe Code-Only Deploy (default): stopping quant-api & quant-explorer while preserving remote data_store & var/data ===", flush=True)
        print(run_remote_bash("sudo -n systemctl stop quant-explorer.service quant-api.service || true", timeout=60), flush=True)

    print("=== [2/6] Streaming CarbonQuant project code to /srv/quant/app (zero local CPU compression) ===", flush=True)
    code_items = [
        "carbon_quant",
        "config",
        "scripts",
        "tests",
        "deploy",
        ".agents",
        "pyproject.toml",
        "README.md",
        "AGENTS.md",
        ".gitignore",
    ]
    stream_tar_to_remote(ROOT, code_items, "/srv/quant/app", timeout=180)
    print(f"  Code uploaded ({time.time()-t0:.1f}s)", flush=True)

    if not code_only:
        print("=== [3/6] Streaming local data_store (Parquet + SQLite) to /srv/quant/data_store ===", flush=True)
        data_dir = ROOT / "data_store"
        data_items = [p.name for p in data_dir.iterdir()] if data_dir.exists() else []
        if data_items:
            stream_tar_to_remote(data_dir, data_items, "/srv/quant/data_store", timeout=600)
        print(f"  data_store uploaded ({time.time()-t0:.1f}s)", flush=True)
    else:
        print("=== [3/6] Preserving existing server /srv/quant/data_store ===", flush=True)

    print("=== [4/6] Configuring server settings.yaml (Web LLM disabled by default) ===", flush=True)
    if sync_llm_profile:
        cc_prof = discover_cc_switch_default_profile(default_model="gpt-6.2-sol")
        prof_payload = {}
        if cc_prof and cc_prof.api_key:
            prof_payload["default"] = {
                "name": "default",
                "base_url": cc_prof.base_url,
                "api_key": cc_prof.api_key,
                "model": "gpt-6.2-sol",
                "wire_api": "auto",
                "source": cc_prof.source,
                "provider_label": cc_prof.provider_label or "XMAI",
                "enabled": True,
            }

        prof_json_str = json.dumps(prof_payload, ensure_ascii=False, indent=2)
        proc_sec = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                SSH_HOST,
                "umask 077 && cat > /srv/quant/app/config/llm_profiles.local.json && chmod 600 /srv/quant/app/config/llm_profiles.local.json",
            ],
            input=prof_json_str.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        if proc_sec.returncode != 0:
            raise RuntimeError("Failed to write remote llm_profiles.local.json")
    else:
        print("  Preserving/skipping remote llm_profiles.local.json (pass --sync-llm-profile to update)", flush=True)

    cfg_patch_sh = """
set -euo pipefail
/srv/quant/.venv/bin/python - << 'PY'
import yaml, pathlib
p = pathlib.Path("/srv/quant/app/config/settings.yaml")
cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
cfg["system"]["host"] = "127.0.0.1"
cfg["system"]["port"] = 8100
cfg["system"]["data_dir"] = "/srv/quant/data_store"
cfg.setdefault("data", {})["legacy_var_data_dir"] = "/srv/quant/var/data"
cfg.setdefault("explorer", {})["max_cpu_workers"] = 3
cfg.setdefault("llm", {})["enable_web_llm"] = False
p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
print("Updated server settings.yaml successfully.")
PY
"""
    print(run_remote_bash(cfg_patch_sh), flush=True)

    print("=== [5/6] Installing systemd units (quant-api + quant-explorer) & reloading Nginx ===", flush=True)
    svc_sh = """
set -euo pipefail
sudo -n install -m 644 /srv/quant/app/deploy/systemd/quant-api.service /etc/systemd/system/quant-api.service
sudo -n install -m 644 /srv/quant/app/deploy/systemd/quant-explorer.service /etc/systemd/system/quant-explorer.service
sudo -n install -m 644 /srv/quant/app/deploy/nginx/gupiao.conf /etc/nginx/sites-available/gupiao.conf
sudo -n ln -sf /etc/nginx/sites-available/gupiao.conf /etc/nginx/sites-enabled/gupiao.conf
sudo -n nginx -t
sudo -n systemctl daemon-reload
sudo -n systemctl enable --now quant-api.service quant-explorer.service
sudo -n systemctl reload nginx
sleep 3
systemctl is-active quant-api.service quant-explorer.service
"""
    print(run_remote_bash(svc_sh), flush=True)

    print("=== [6/6] Running remote pytest, ensuring warm snapshots & verifying live HTTPS endpoints ===", flush=True)
    verify_sh = """
set -euo pipefail
cd /srv/quant/app
/srv/quant/.venv/bin/python -m pytest tests/test_system_rigor.py -q
/srv/quant/.venv/bin/python - << 'PY'
from carbon_quant.api.snapshot_cache import warm_all_web_snapshots
res = warm_all_web_snapshots(force_refresh=False, include_recommendations=False, trigger_reason="deploy_verify")
print("warm_all_web_snapshots:", res["status"], "total_ms=", res["total_ms"])
PY
for ep in "/api/overview" "/api/portfolio/orders?force_refresh=false" "/api/portfolio/performance?force_refresh=false" "/api/signals/recommendations?selection_mode=active_champion&indices=000300%2C000905&enable_companion=true&llm_top_n=0&top_k=32&force_refresh=false" "/api/index/official-rebalance-flows?force_refresh=false" "/api/u3-multifactor/dashboard?top_n=5&strict_veto=false&force_refresh=false&include_intraday=true"; do
    curl -fsS -o /dev/null -w "GET ${ep} -> HTTP %{http_code} in %{time_total}s\n" "http://127.0.0.1:8100${ep}"
done
curl -fsSI https://gupiao.maochudao.online/ | tr -d '\\r' | sed -n '1,5p'
"""
    print(run_remote_bash(verify_sh), flush=True)
    print(f"\n✅ Server deployment complete in {time.time()-t0:.1f}s! Live at https://gupiao.maochudao.online/", flush=True)


if __name__ == "__main__":
    main()
