"""
Colab A100 Deep Learning Quant Engine v2 — Decisive Scientific Ablation & Champion Verification
==============================================================================================
Upgrades over v1 based on Exp 1 empirical findings:
  1. Drops underperforming slow GRU_CSA; focuses compute on champion StockMixer + Pure-Sequence Ablation:
       - LightGBM_SemiAnnual    (exact 6m folds = DL folds, U3-internal cross-sectional rank-z)
       - LightGBM_Quarterly     (3m refit, exact bridge to local CPU benchmark)
       - StockMixer_SeqOnly     (PURE 30d x 12ch raw K-line sequence neural net, ZERO tabular features!)
       - StockMixer_Fusion      (30d x 12ch sequence + tabular + cross-stock context gating)
       - Dual_Ens_LGBM_Fusion   (0.45 * LightGBM_Q + 0.55 * StockMixer_Fusion)
       - Ortho_Ens_LGBM_SeqOnly (0.50 * LightGBM_Q + 0.50 * StockMixer_SeqOnly)
  2. Dual-Tranche Staggered Evaluation for H=10d (Phase 0 + Phase 1 averaged = 50% weekly rebalance,
     holding 10 trading days), eliminating single-date timing luck completely!
  3. Monotonicity & capacity audit across Top-20, Top-30, Top-50, plus 0.15% & 0.22% costs and EMA low-TO.
  4. Strict 15-trading-day embargo before validation & test; BF16 autocast on A100; 3-seed bagging.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cross_sectional_ic_top_loss(pred: torch.Tensor, target_rank: torch.Tensor) -> torch.Tensor:
    """Smooth cross-sectional Rank-IC + Top-decile expected rank + MSE stabilizer."""
    p = pred - pred.mean()
    y = target_rank - target_rank.mean()
    ic = torch.sum(p * y) / (torch.sqrt(torch.sum(p * p) + 1e-8) * torch.sqrt(torch.sum(y * y) + 1e-8))
    p_std = p.std() + 1e-6
    w_top = F.softmax((p / p_std) * 2.0, dim=0)
    top_ev = torch.sum(w_top * target_rank)
    mse = F.mse_loss(p / p_std, y / (y.std() + 1e-6))
    return (1.0 - ic) - 0.65 * top_ev + 0.05 * mse


class StockMixerNet(nn.Module):
    """
    Multi-Scale Conv1d + Time-Mixing + Feature-Mixing + Cross-Stock Market Context Gating.
    When tab_dim == 0, runs in PURE SEQUENCE-ONLY mode (zero hand-crafted tabular factors!).
    """
    def __init__(
        self,
        seq_len: int = 30,
        seq_ch: int = 12,
        tab_dim: int = 35,
        d_model: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.tab_dim = tab_dim
        self.conv_short = nn.Conv1d(seq_ch, d_model // 2, kernel_size=3, padding=1)
        self.conv_med = nn.Conv1d(seq_ch, d_model // 2, kernel_size=7, padding=3)
        self.ch_norm = nn.LayerNorm(d_model)

        self.time_mix = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len, seq_len),
        )
        self.feat_mix = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        if tab_dim > 0:
            self.tab_proj = nn.Sequential(
                nn.Linear(tab_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            d_in = d_model * 5
        else:
            self.tab_proj = None
            d_in = d_model * 4

        self.compress = nn.Sequential(
            nn.Linear(d_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        d_cs = d_model * 2
        # Cross-sectional stock mixing relative to day's market mean & dispersion
        self.stock_gate = nn.Sequential(
            nn.Linear(d_cs * 2, d_cs),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_cs),
            nn.Linear(d_cs, d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, 1),
        )

    def forward(self, seq_x: torch.Tensor, tab_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        xt = seq_x.transpose(1, 2)  # (N, C, L)
        h = torch.cat([F.gelu(self.conv_short(xt)), F.gelu(self.conv_med(xt))], dim=1)  # (N, D, L)
        h = h + self.time_mix(h)
        h_l = self.ch_norm(h.transpose(1, 2))  # (N, L, D)
        h_l = h_l + self.feat_mix(h_l)

        s1 = h_l[:, -1, :]
        s5 = h_l[:, -5:, :].mean(dim=1)
        s15 = h_l[:, -15:, :].mean(dim=1)
        sall = h_l.mean(dim=1)
        if self.tab_proj is not None and tab_x is not None:
            t_emb = self.tab_proj(tab_x)
            z = self.compress(torch.cat([s1, s5, s15, sall, t_emb], dim=-1))
        else:
            z = self.compress(torch.cat([s1, s5, s15, sall], dim=-1))

        mkt_ctx = z.mean(dim=0, keepdim=True).expand_as(z)
        gate = self.stock_gate(torch.cat([z, mkt_ctx], dim=-1))
        z_cs = z + gate * (z - mkt_ctx)
        return self.head(z_cs).squeeze(-1)


def _cs_rank_z_np(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional rank-to-std [-1.732, +1.732] strictly WITHIN the target universe per day."""
    n, d = arr.shape
    out = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        col = arr[:, j]
        order = np.argsort(col)
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = (np.arange(n) + 0.5) / n
        out[:, j] = ((ranks - 0.5) * 3.4641016).astype(np.float32)
    return out


def _rank_target(y_raw: np.ndarray, fcap_log: np.ndarray, size_neutral: bool) -> np.ndarray:
    y = y_raw.astype(np.float64)
    if size_neutral and len(y) > 10:
        sz = (fcap_log - np.mean(fcap_log)) / (np.std(fcap_log) + 1e-6)
        beta = float(np.dot(sz, y - np.mean(y)) / (np.dot(sz, sz) + 1e-6))
        y = y - beta * sz
    order = np.argsort(y)
    ranks = np.empty(len(y), dtype=np.float64)
    ranks[order] = (np.arange(len(y)) + 0.5) / len(y)
    return (ranks - 0.5).astype(np.float32)


def _zscore(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / (s if s > 1e-8 else 1.0)


def _train_stockmixer(
    use_tab: bool,
    day_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tr_dids: List[int],
    va_dids: List[int],
    te_dids: List[int],
    seed: int,
    device: torch.device,
    epochs: int = 24,
    lr: float = 1.4e-3,
    weight_decay: float = 1.5e-2,
    grad_accum: int = 2,
) -> Tuple[Dict[int, np.ndarray], nn.Module, float]:
    seed_everything(seed)
    s0, t0, _ = day_tensors[tr_dids[0]]
    seq_len, seq_ch = s0.shape[1], s0.shape[2]
    tab_dim = t0.shape[1] if use_tab else 0
    model = StockMixerNet(seq_len=seq_len, seq_ch=seq_ch, tab_dim=tab_dim, d_model=64, dropout=0.25).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_vic = -9.0
    best_state = None
    bad_ep = 0
    patience = 6
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for ep in range(epochs):
        model.train()
        perm = list(tr_dids)
        random.shuffle(perm)
        opt.zero_grad(set_to_none=True)
        for step_i, did in enumerate(perm):
            sx, tx, yr = day_tensors[did]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(sx, tx if use_tab else None)
                loss = cross_sectional_ic_top_loss(pred.float(), yr.float()) / float(grad_accum)
            if torch.isfinite(loss):
                loss.backward()
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        model.eval()
        v_ics = []
        with torch.no_grad():
            for did in va_dids:
                sx, tx, yr = day_tensors[did]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(sx, tx if use_tab else None).float().cpu().numpy()
                yv = yr.cpu().numpy()
                ic = float(spearmanr(pred, yv).statistic) if np.std(pred) > 1e-8 else 0.0
                if math.isfinite(ic):
                    v_ics.append(ic)
        m_vic = float(np.mean(v_ics)) if v_ics else -1.0
        if m_vic > best_vic + 1e-4:
            best_vic = m_vic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= patience and ep >= 8:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for did in te_dids:
            sx, tx, _ = day_tensors[did]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                te_preds[did] = model(sx, tx if use_tab else None).float().cpu().numpy()
    return te_preds, model, best_vic


def _sim_single_phase(
    rebal_dids: List[int],
    preds_by_did: Dict[int, np.ndarray],
    raw_by_did: Dict[int, Tuple[np.ndarray, np.ndarray]],
    dates_arr: np.ndarray,
    bench_arr: np.ndarray,
    step_mult: int,
    top_n: int,
    buf_mult: float,
    cost_rt: float,
    ema_alpha: float = 1.0,
) -> Dict[str, Any]:
    prev_hold: set = set()
    prev_scores: Dict[str, float] = {}
    ics, p_rets, bm_rets, ew_rets, tos, p_dates = [], [], [], [], [], []
    for did in rebal_dids:
        if did not in preds_by_did:
            continue
        raw_p = _zscore(preds_by_did[did])
        codes, y_raw = raw_by_did[did]
        if ema_alpha < 0.99 and prev_scores:
            preds = np.array(
                [ema_alpha * float(raw_p[i]) + (1.0 - ema_alpha) * prev_scores.get(str(codes[i]), float(raw_p[i])) for i in range(len(codes))],
                dtype=np.float64,
            )
        else:
            preds = raw_p
        prev_scores = {str(codes[i]): float(preds[i]) for i in range(len(codes))}
        ic = float(spearmanr(preds, y_raw).statistic) if np.std(preds) > 1e-8 else 0.0
        if math.isfinite(ic):
            ics.append(ic)
        order = np.argsort(preds)[::-1]
        if buf_mult > 1.05 and prev_hold:
            buf_lim = min(len(order), int(round(top_n * buf_mult)))
            buf_codes = set(codes[order[:buf_lim]].tolist())
            kept = [i for i in order if codes[i] in prev_hold and codes[i] in buf_codes][:top_n]
            kept_set = set(kept)
            fill = [i for i in order if i not in kept_set][: max(0, top_n - len(kept))]
            pick_idx = np.array(kept + fill, dtype=int)
        else:
            pick_idx = order[:top_n]

        cur_hold = set(codes[pick_idx].tolist())
        to_frac = 1.0 if not prev_hold else len(cur_hold - prev_hold) / float(len(cur_hold))
        prev_hold = cur_hold

        net = float(np.mean(y_raw[pick_idx])) - cost_rt * to_frac
        p_rets.append(net)
        bm_rets.append(float(bench_arr[did]))
        ew_rets.append(float(np.mean(y_raw)))
        tos.append(to_frac)
        p_dates.append(str(dates_arr[did]))

    p_a = np.array(p_rets)
    bm_a = np.array(bm_rets)
    ew_a = np.array(ew_rets)
    ex_bm = p_a - bm_a
    ex_ew = p_a - ew_a
    ppy = 242.0 / (5.0 * step_mult)
    years = len(p_a) / ppy

    def _cagr(r: np.ndarray) -> float:
        return (float(np.prod(1.0 + np.clip(r, -0.95, 2.0))) ** (1.0 / max(years, 0.2)) - 1.0) * 100.0

    def _mdd(r: np.ndarray) -> float:
        nav = np.cumprod(1.0 + np.clip(r, -0.95, 2.0))
        return float(np.min(nav / np.maximum.accumulate(nav) - 1.0)) * 100.0

    q1 = np.array([(d >= "2024-01-01" and d <= "2024-02-29") for d in p_dates])
    c24_abs = (float(np.prod(1.0 + p_a[q1]) - 1.0) * 100.0) if q1.any() else 0.0
    yr_ex_bm, yr_ex_ew = {}, {}
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        ym = np.array([d.startswith(yr) for d in p_dates])
        if ym.any():
            yr_ex_bm[yr] = round((float(np.prod(1.0 + p_a[ym]) / np.prod(1.0 + bm_a[ym]) - 1.0)) * 100.0, 1)
            yr_ex_ew[yr] = round((float(np.prod(1.0 + p_a[ym]) / np.prod(1.0 + ew_a[ym]) - 1.0)) * 100.0, 1)

    ic_m = float(np.mean(ics)) if ics else 0.0
    ic_sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1.0
    return {
        "ic": round(ic_m, 4),
        "ann_icir": round((ic_m / ic_sd) * math.sqrt(ppy) if ic_sd > 1e-6 else 0.0, 2),
        "cagr_abs": round(_cagr(p_a), 1),
        "bm_cagr": round(_cagr(bm_a), 1),
        "ew_cagr": round(_cagr(ew_a), 1),
        "ex_bm_cagr": round(_cagr(p_a) - _cagr(bm_a), 1),
        "ex_ew_cagr": round(_cagr(p_a) - _cagr(ew_a), 1),
        "ir_bm": round(float((np.mean(ex_bm) / (np.std(ex_bm, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "ir_ew": round(float((np.mean(ex_ew) / (np.std(ex_ew, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "mdd_abs": round(_mdd(p_a), 1),
        "avg_to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "crash24_abs": round(c24_abs, 1),
        "yr_ex_bm": yr_ex_bm,
        "yr_ex_ew": yr_ex_ew,
    }


def simulate_dual_tranche(
    oos_dids: List[int],
    preds_by_did: Dict[int, np.ndarray],
    raw_by_did: Dict[int, Tuple[np.ndarray, np.ndarray]],
    dates_arr: np.ndarray,
    bench_arr: np.ndarray,
    step_mult: int,
    top_n: int,
    buf_mult: float,
    cost_rt: float,
    ema_alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    For H=10d (step_mult=2), evaluates BOTH Phase 0 (even weeks) and Phase 1 (odd weeks)
    and reports their exact 50/50 Dual-Tranche Staggered average (zero rebalance-date luck!).
    For H=5d (step_mult=1), evaluates all weekly dates directly.
    """
    if step_mult == 1:
        return _sim_single_phase(oos_dids, preds_by_did, raw_by_did, dates_arr, bench_arr, 1, top_n, buf_mult, cost_rt, ema_alpha)
    p0 = _sim_single_phase(oos_dids[0::2], preds_by_did, raw_by_did, dates_arr, bench_arr, 2, top_n, buf_mult, cost_rt, ema_alpha)
    p1 = _sim_single_phase(oos_dids[1::2], preds_by_did, raw_by_did, dates_arr, bench_arr, 2, top_n, buf_mult, cost_rt, ema_alpha)
    avg = {}
    for k in ("ic", "ann_icir", "cagr_abs", "bm_cagr", "ew_cagr", "ex_bm_cagr", "ex_ew_cagr", "ir_bm", "ir_ew", "mdd_abs", "avg_to_pct", "crash24_abs"):
        avg[k] = round(0.5 * (p0[k] + p1[k]), 4 if k == "ic" else (2 if "ir" in k else 1))
    avg["yr_ex_bm"] = {yr: round(0.5 * (p0["yr_ex_bm"].get(yr, 0.0) + p1["yr_ex_bm"].get(yr, 0.0)), 1) for yr in p0["yr_ex_bm"]}
    avg["yr_ex_ew"] = {yr: round(0.5 * (p0["yr_ex_ew"].get(yr, 0.0) + p1["yr_ex_ew"].get(yr, 0.0)), 1) for yr in p0["yr_ex_ew"]}
    avg["phase0_ex_bm"] = p0["ex_bm_cagr"]
    avg["phase1_ex_bm"] = p1["ex_bm_cagr"]
    avg["phase0_ex_ew"] = p0["ex_ew_cagr"]
    avg["phase1_ex_ew"] = p1["ex_ew_cagr"]
    return avg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=str, default="/content/a100_u3_pack.npz")
    parser.add_argument("--universe", type=str, default="U3_MIDSMALL_LIQ")
    parser.add_argument("--horizon", type=int, default=10, choices=[5, 10])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--size-neutral", type=int, default=0)
    parser.add_argument("--run-seq-only", type=int, default=1)
    parser.add_argument("--out-dir", type=str, default="/content/a100_results_v2")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sx = torch.randn(100, 30, 12, device=dev)
        tx = torch.randn(100, 35, device=dev)
        yr = torch.linspace(-0.5, 0.5, 100, device=dev)
        for td in (0, 35):
            m = StockMixerNet(seq_len=30, seq_ch=12, tab_dim=td).to(dev)
            p = m(sx, tx if td > 0 else None)
            loss = cross_sectional_ic_top_loss(p, yr)
            loss.backward()
            print(f"[Self-Test OK] StockMixer(tab_dim={td}): params={sum(x.numel() for x in m.parameters()):,}, loss={float(loss):.4f}")
        return

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[A100 V2] Device={device} ({gpu_name}) | {args.universe} | H={args.horizon}d | Seeds={args.seeds} | SizeNeutral={args.size_neutral} | SeqOnly={args.run_seq_only}", flush=True)

    data = np.load(args.pack, allow_pickle=False)
    dates = data["dates"]
    codes = data["codes"]
    date_idx = data["date_idx"]
    code_idx = data["code_idx"]
    seq_x = data["seq_x"]
    tab_x = data["tab_x"]
    fwd = data["fwd5"] if args.horizon == 5 else data["fwd10"]
    fcap_yi = data["fcap_yi"]
    adv20_wan = data["adv20_wan"]
    bm_arr = data["bm1000_5"] if args.horizon == 5 else data["bm1000_10"]

    u_mask = (fcap_yi >= 20.0) & (fcap_yi <= 250.0) & (adv20_wan >= 5000.0)
    feat_cols = [str(c) for c in data["feature_cols"].tolist()]
    if args.size_neutral:
        tab_cols_idx = np.array([i for i, c in enumerate(feat_cols) if c not in ("log_fcap", "log_float_mcap")], dtype=int)
        assert len(tab_cols_idx) == len(feat_cols) - 1
    else:
        tab_cols_idx = np.arange(tab_x.shape[1], dtype=int)
    print(f"[Features] tab_dim={len(tab_cols_idx)}/{len(feat_cols)} (U3-internal CS rank-z re-normalized)", flush=True)

    day_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    day_tab_np: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    raw_by_did: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    u_indices = np.where(u_mask)[0]
    u_dids = date_idx[u_indices]
    for did in sorted(np.unique(u_dids).tolist()):
        loc = u_indices[u_dids == did]
        y_raw_all = fwd[loc].astype(np.float32)
        loc = loc[np.isfinite(y_raw_all)]
        if len(loc) < 80:
            continue
        sx_np = np.nan_to_num(seq_x[loc].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # Re-rank tabular features STRICTLY inside U3 universe per day (matches local CPU baseline!)
        tx_raw = np.nan_to_num(tab_x[loc][:, tab_cols_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        tx_np = _cs_rank_z_np(tx_raw)
        y_raw = fwd[loc].astype(np.float32)
        y_rank = _rank_target(y_raw, np.log(np.clip(fcap_yi[loc], 1.0, 1e6)), bool(args.size_neutral))

        day_tensors[did] = (
            torch.from_numpy(sx_np).to(device=device),
            torch.from_numpy(tx_np).to(device=device),
            torch.from_numpy(y_rank).to(device=device),
        )
        day_tab_np[did] = (tx_np, y_rank)
        raw_by_did[did] = (codes[code_idx[loc]], y_raw)

    valid_dids = sorted(day_tensors.keys())
    print(f"[VRAM Loaded] {len(valid_dids)} dates, avg {np.mean([len(raw_by_did[d][0]) for d in valid_dids]):.0f} stocks/day ({time.time()-t0:.1f}s)", flush=True)

    # 1. Quarterly LightGBM (exact bridge to local CPU benchmark, 3-yr rolling, 15d embargo!)
    preds_lgb_q: Dict[int, np.ndarray] = {}
    oos_all = [d for d in valid_dids if str(dates[d]) >= "2022-01-01"]
    q_refit_step = 12  # ~60 trading days (quarterly)
    last_lgb_q = None
    for idx_o, d in enumerate(oos_all):
        if idx_o % q_refit_step == 0 or last_lgb_q is None:
            pos = valid_dids.index(d)
            tr_end = max(1, pos - 3)
            tr_start = max(0, tr_end - 150)  # ~3 years rolling
            tr_ds = valid_dids[tr_start:tr_end]
            X_tr = np.vstack([day_tab_np[x][0] for x in tr_ds])
            y_tr = np.concatenate([day_tab_np[x][1] for x in tr_ds])
            last_lgb_q = lgb.LGBMRegressor(
                n_estimators=140, max_depth=4, num_leaves=15, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.75, min_child_samples=120, reg_lambda=15.0,
                n_jobs=-1, force_col_wise=True, verbose=-1, random_state=42 + idx_o,
            ).fit(X_tr, y_tr)
        preds_lgb_q[d] = last_lgb_q.predict(day_tab_np[d][0])

    # 2. Semi-annual folds for LightGBM_Semi, StockMixer_SeqOnly, StockMixer_Fusion
    fold_bounds = [
        ("2022-01-01", "2022-07-01"), ("2022-07-01", "2023-01-01"),
        ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
        ("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01"),
        ("2026-01-01", "2026-07-01"), ("2026-07-01", "2027-01-01"),
    ]
    preds_lgb_s: Dict[int, np.ndarray] = {}
    preds_seq: Dict[int, np.ndarray] = {}
    preds_fus: Dict[int, np.ndarray] = {}
    preds_dual: Dict[int, np.ndarray] = {}
    preds_ortho: Dict[int, np.ndarray] = {}
    last_fus_models: List[nn.Module] = []
    last_seq_models: List[nn.Module] = []

    embargo = 3
    for fi, (fs, fe) in enumerate(fold_bounds):
        te_dids = [d for d in valid_dids if fs <= str(dates[d]) < fe]
        if not te_dids:
            continue
        p_te = valid_dids.index(te_dids[0])
        va_end = max(1, p_te - embargo)
        va_start = max(0, va_end - 24)
        tr_end = max(1, va_start - embargo)
        tr_start = max(0, tr_end - 190)
        tr_dids = valid_dids[tr_start:tr_end]
        va_dids = valid_dids[va_start:va_end]
        tf0 = time.time()

        # Semi-annual LGBM
        tr_lgb = valid_dids[tr_start:va_end]
        m_ls = lgb.LGBMRegressor(
            n_estimators=140, max_depth=4, num_leaves=15, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.75, min_child_samples=120, reg_lambda=15.0,
            n_jobs=-1, force_col_wise=True, verbose=-1, random_state=42 + fi,
        ).fit(np.vstack([day_tab_np[x][0] for x in tr_lgb]), np.concatenate([day_tab_np[x][1] for x in tr_lgb]))
        for d in te_dids:
            preds_lgb_s[d] = m_ls.predict(day_tab_np[d][0])

        # StockMixer_Fusion (3 seeds)
        fus_bag = {d: [] for d in te_dids}
        fus_vics, f_mods = [], []
        for si in range(args.seeds):
            tp, m_f, vic = _train_stockmixer(True, day_tensors, tr_dids, va_dids, te_dids, seed=500 + fi * 10 + si, device=device, epochs=args.epochs)
            fus_vics.append(vic)
            f_mods.append(m_f)
            for d in te_dids:
                fus_bag[d].append(_zscore(tp[d]))
        last_fus_models = f_mods

        # StockMixer_SeqOnly (3 seeds, optional)
        seq_bag = {d: [] for d in te_dids}
        seq_vics, s_mods = [], []
        if args.run_seq_only:
            for si in range(args.seeds):
                tp, m_s, vic = _train_stockmixer(False, day_tensors, tr_dids, va_dids, te_dids, seed=900 + fi * 10 + si, device=device, epochs=args.epochs)
                seq_vics.append(vic)
                s_mods.append(m_s)
                for d in te_dids:
                    seq_bag[d].append(_zscore(tp[d]))
            last_seq_models = s_mods

        for d in te_dids:
            plq = _zscore(preds_lgb_q[d])
            pf = np.mean(fus_bag[d], axis=0)
            preds_fus[d] = pf
            preds_dual[d] = 0.45 * plq + 0.55 * pf
            if args.run_seq_only:
                ps = np.mean(seq_bag[d], axis=0)
                preds_seq[d] = ps
                preds_ortho[d] = 0.50 * plq + 0.50 * ps

        ic_lq = np.mean([spearmanr(preds_lgb_q[d], raw_by_did[d][1]).statistic for d in te_dids])
        ic_f = np.mean([spearmanr(preds_fus[d], raw_by_did[d][1]).statistic for d in te_dids])
        ic_d = np.mean([spearmanr(preds_dual[d], raw_by_did[d][1]).statistic for d in te_dids])
        extra = ""
        if args.run_seq_only:
            ic_s = np.mean([spearmanr(preds_seq[d], raw_by_did[d][1]).statistic for d in te_dids])
            ic_o = np.mean([spearmanr(preds_ortho[d], raw_by_did[d][1]).statistic for d in te_dids])
            extra = f" | SeqOnly={ic_s:+.4f} | OrthoEns={ic_o:+.4f}"
        print(f"  [Fold {fi+1:2d} {fs[:7]}..{fe[:7]}] {time.time()-tf0:4.1f}s | LGBM_Q={ic_lq:+.4f} | StockMix_Fus={ic_f:+.4f} (val {np.mean(fus_vics):+.4f}) | DualEns={ic_d:+.4f}{extra}", flush=True)

    step_mult = 1 if args.horizon == 5 else 2
    oos_dids = sorted(preds_fus.keys())

    model_list = [
        ("LightGBM_Quarterly", preds_lgb_q),
        ("LightGBM_SemiAnnual", preds_lgb_s),
        ("StockMixer_Fusion_A100", preds_fus),
        ("Dual_Ens_LGBM_Fusion", preds_dual),
    ]
    if args.run_seq_only:
        model_list.insert(2, ("StockMixer_SeqOnly_A100", preds_seq))
        model_list.append(("Ortho_Ens_LGBM_SeqOnly", preds_ortho))

    report: Dict[str, Any] = {
        "universe": args.universe,
        "horizon_days": args.horizon,
        "size_neutral": bool(args.size_neutral),
        "gpu": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "top20_015": {},
        "top20_022": {},
        "top30_015": {},
        "top50_015": {},
        "ema_lowto_015": {},
        "diversity": {},
    }

    print("\n" + "=" * 124)
    print(f"FINAL V2 DUAL-TRANCHE STRICT OOS | {args.universe} | H={args.horizon}d | SizeNeutral={args.size_neutral} | T+1 OPEN EXEC")
    print("=" * 124)
    for m_name, mp in model_list:
        r20 = simulate_dual_tranche(oos_dids, mp, raw_by_did, dates, bm_arr, step_mult, 20, 2.0, 0.0015, 1.0)
        r20_22 = simulate_dual_tranche(oos_dids, mp, raw_by_did, dates, bm_arr, step_mult, 20, 2.0, 0.0022, 1.0)
        r30 = simulate_dual_tranche(oos_dids, mp, raw_by_did, dates, bm_arr, step_mult, 30, 2.0, 0.0015, 1.0)
        r50 = simulate_dual_tranche(oos_dids, mp, raw_by_did, dates, bm_arr, step_mult, 50, 2.0, 0.0015, 1.0)
        rema = simulate_dual_tranche(oos_dids, mp, raw_by_did, dates, bm_arr, step_mult, 25, 2.5, 0.0015, 0.60)
        report["top20_015"][m_name] = r20
        report["top20_022"][m_name] = r20_22
        report["top30_015"][m_name] = r30
        report["top50_015"][m_name] = r50
        report["ema_lowto_015"][m_name] = rema
        ph_str = f" [P0:{r20['phase0_ex_bm']:+.1f}%/P1:{r20['phase1_ex_bm']:+.1f}%]" if "phase0_ex_bm" in r20 else ""
        print(
            f"  {m_name:24s} | IC={r20['ic']:+.4f}({r20['ann_icir']:4.2f}) | "
            f"Top20: 绝对={r20['cagr_abs']:+5.1f}% 超基准={r20['ex_bm_cagr']:+5.1f}%(IR={r20['ir_bm']:4.2f}) "
            f"超等权={r20['ex_ew_cagr']:+5.1f}%(IR={r20['ir_ew']:4.2f}) MDD={r20['mdd_abs']:+5.1f}%(24Q1:{r20['crash24_abs']:+5.1f}%){ph_str}"
        )
        print(
            f"    ↳ @0.22%超基准={r20_22['ex_bm_cagr']:+5.1f}% | Top30超基准={r30['ex_bm_cagr']:+5.1f}%(IR={r30['ir_bm']:.2f}) "
            f"| Top50超基准={r50['ex_bm_cagr']:+5.1f}%(IR={r50['ir_bm']:.2f}) | EMA低换手={rema['ex_bm_cagr']:+5.1f}%(TO={rema['avg_to_pct']:.0f}%,IR={rema['ir_bm']:.2f}) "
            f"| 分年超基准={r20['yr_ex_bm']}"
        )

    # Diversity metrics
    def _div(pa, pb):
        cs, ovs = [], []
        for d in oos_dids[::step_mult]:
            c = float(spearmanr(pa[d], pb[d]).statistic)
            if math.isfinite(c):
                cs.append(c)
            ta = set(np.argsort(pa[d])[::-1][:20].tolist())
            tb = set(np.argsort(pb[d])[::-1][:20].tolist())
            ovs.append(len(ta & tb) / 20.0)
        return {"spearman_corr": round(float(np.mean(cs)), 3), "top20_overlap_pct": round(float(np.mean(ovs)) * 100.0, 1)}

    report["diversity"]["LGBM_Q_vs_StockMixer_Fusion"] = _div(preds_lgb_q, preds_fus)
    if args.run_seq_only:
        report["diversity"]["LGBM_Q_vs_StockMixer_SeqOnly"] = _div(preds_lgb_q, preds_seq)
        report["diversity"]["StockMixer_SeqOnly_vs_Fusion"] = _div(preds_seq, preds_fus)
    print(f"  [Diversity] {report['diversity']}", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.universe}_H{args.horizon}_sn{args.size_neutral}"
    (out_dir / f"report_v2_{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if last_fus_models and last_lgb_q is not None:
        torch.save(
            {
                "universe": args.universe,
                "horizon_days": args.horizon,
                "size_neutral": bool(args.size_neutral),
                "feature_cols": feat_cols,
                "tab_cols_idx": tab_cols_idx.tolist(),
                "fusion_states": [m.state_dict() for m in last_fus_models],
                "seq_only_states": [m.state_dict() for m in last_seq_models],
                "summary_dual_top20_015": report["top20_015"]["Dual_Ens_LGBM_Fusion"],
            },
            out_dir / f"prod_v2_dl_{tag}.pt",
        )
        last_lgb_q.booster_.save_model(str(out_dir / f"prod_v2_lgbq_{tag}.txt"))
    print(f"[DONE V2] Saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
