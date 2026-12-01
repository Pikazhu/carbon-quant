---
name: colab-operator
description: Operate Google Colab environments via the `colab` CLI (`google-colab-cli`). Use when asked to create or manage Colab GPU/TPU/CPU sessions, run Python or shell commands on a remote Colab VM, sync files, automate environment setup (packages, Drive), or export session history.
---

# Skill: Colab Session Operator

Operate Google Colab environments via the installed `colab` CLI (`google-colab-cli` v0.8.0): provision GPU/TPU/CPU sessions, run Python/shell on the VM, sync files, and capture work as notebooks.

## When to activate
- Creating or managing Colab GPU/TPU/CPU sessions (`T4`, `L4`, `G4`, `A100`, `H100`, `v5e1`, `v6e1`).
- Running Python scripts, notebooks, or shell commands on a remote Colab VM.
- Uploading/downloading files between local workspace and Colab VM.
- Automating remote environment setup (`colab install`) or exporting execution logs as `.ipynb`/`.md`.

## Mental model (read this first)
- **A session == a live Jupyter kernel on a rented VM.** `colab new` allocates a billable VM; `colab stop` releases it. Sessions stay alive as long as the kernel is active.
- **Kernel state PERSISTS across `colab exec` / `colab repl` calls in the same session.** Each invocation reattaches to the same kernel and only closes the websocket on exit. Build up state incrementally; `colab stop` and `colab restart-kernel` reset it.
- **Default working directory on VM is `/content`.** Prefer absolute paths (`/content/...`) for file work.
- **`colab` is fire-and-forget.** Each command authenticates, does one thing, and exits.

## Authentication (Windows + Agent Notes)
- In `google-colab-cli` v0.8.0+, the default global flag is `--auth=oauth2` (with `--auth=adc` also supported; global flags must come *before* the subcommand).
- **OAuth2 (default, no `gcloud` needed)**: On first use, `colab whoami` or `colab sessions` prints a Google authorization URL (`https://sdk.cloud.google.com/applicationdefaultauthcode.html`). The human user opens it in a browser, approves access, and pastes the authorization code back into the terminal. The token is then cached in Windows Credential Manager (`keyring.backends.Windows.WinVaultKeyring`) for all subsequent non-interactive agent calls.
- **Verify auth in one shot**: `colab whoami` (prints active email, scopes, and expiry) or `colab sessions` (read-only, lists active backend assignments).
- **Do NOT confuse `colab auth` with CLI authentication.** `colab auth` injects *VM-side* GCP credentials into the running kernel (for BigQuery/GCS inside Colab); it does not authenticate the CLI itself.
- **Never run interactive OAuth prompts blindly inside a non-interactive agent shell** — if `colab whoami` is not yet authenticated, instruct the user to run `colab whoami` once in their terminal (or pass the authorization code back) so the token is saved to the OS keyring.

## Workflow

### Provision
- `colab new -s <name>` (CPU). Add `--gpu T4` / `L4` / `G4` / `A100` / `H100` or `--tpu v5e1` / `v6e1` (plus optional `--high-mem` for Pro/Pro+). **Always pass `-s <name>`** so later commands target the session unambiguously.
- **Gotcha**: an unrecognized `--gpu` value silently falls back to `A100` (which usually fails with `400` if not entitled). A `400` on `colab new` with an accelerator means no quota/entitlement on this account — fall back to `--gpu T4` or omit `--gpu` for CPU.

### Execute
- **Preferred**: `colab exec -s <name> -f <script.py>` reads a local Python file and runs it on the remote kernel (no manual upload needed).
- **Piped code (PowerShell)**: `'print(1)' | colab exec -s <name>` or `Get-Content script.py -Raw | colab exec -s <name>`.
- **Notebooks**: `colab exec -s <name> -f nb.ipynb` executes code cells and saves `<basename>_output.ipynb` next to the input.
- **Plots/images**: Use `--output-image <path>` on `exec` to save PNG/JPEG outputs to a known local path.
- **Shell commands on VM**:
  - One-shot via SSH: `colab ssh -s <name> -- nvidia-smi` (requires OpenSSH client + key).
  - Fallback via IPython `!` or `%%bash`: `'!nvidia-smi' | colab exec -s <name>` or pipe a `%%bash` block to `colab exec -s <name>`.
- **Never run `colab repl`, bare `colab ssh`, `colab auth`, or `colab drivemount` interactively from an agent** — they expect a TTY and will hang.

### Ephemeral one-shot jobs (`colab run`)
- `colab run [--gpu T4] [--tpu v6e1] [--keep] [-s NAME] script.py [args...]` = `new` + `exec` + `stop` in one command.
- Exit codes propagate from the remote script; `[colab]` status goes to stderr while script output goes to stdout.
- A nonexistent local script path exits non-zero *before* allocating a VM.

### Files & Packages
- `colab ls -s <name> [PATH]`
- `colab upload -s <name> LOCAL REMOTE`
- `colab download -s <name> REMOTE LOCAL`
- `colab rm -s <name> PATH`
- `colab install -s <name> pkg1 pkg2` (or `-r requirements.txt`)

### Inspect & Report
- `colab sessions` — list server-side sessions and prune stale local records.
- `colab status -s <name>` — show hardware, machine shape, IDLE/BUSY, last execution.
- `colab usage` — show account compute-unit balance and burn rate.
- `colab log -s <name> [-n 20]` or `-o summary.ipynb` (`.md`, `.txt`, `.jsonl`).
- `colab url -s <name>` — print browser URL attaching Colab web UI to this CLI session.

## Safety & Recovery
- **Always `colab stop -s <name>` when done** so idle VMs do not burn compute units (`colab run` without `--keep` cleans up automatically).
- Local state lives in `~/.config/colab-cli/sessions.json`. Isolate parallel agent runs with global `--config <path>` before the subcommand.
- If a session returns `404`/`401` (pruned by backend), run `colab sessions` and recreate with `colab new`. If a kernel wedges, run `colab restart-kernel -s <name>`.
