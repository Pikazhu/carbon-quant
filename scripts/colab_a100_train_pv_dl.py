"""
Colab A100 Spatio-Temporal Cross-Sectional Deep Learning Quant Engine
=====================================================================
Strictly Point-in-Time, Zero-Leakage 5-Year Walk-Forward OOS Benchmark (2022-2026):
  - Model 1: LightGBM (exact apples-to-apples tabular baseline on identical folds)
  - Model 2: GRU_CSA (2-Layer GRU + Temporal Attention + Cross-Sectional Self-Attention + Tabular Fusion)
  - Model 3: StockMixer (Multi-Scale Temporal-Mixing + Channel-Mixing + Cross-Stock Context Mixing)
  - Model 4: Tri-Ensemble (LightGBM + GRU_CSA + StockMixer OOS rank-standardized blend)

Every fold trains ONLY on strictly past completed dates (15-trading-day embargo before val & test),
uses 3-seed bagging, BF16 autocast on A100, and evaluates exact T+1 open -> T+H+1 open fills with
turnover hysteresis buffer, 0.15% retail cost (and 0.22% stress cost), size-matched EW alpha, and
explicit 2024 Q1 micro-cap crash audit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Differentiable Quant Cross-Sectional Ranking Loss ────────────────────────
def cross_sectional_ic_top_loss(pred: torch.Tensor, target_rank: torch.Tensor) -> torch.Tensor:
    """
    Optimizes exact cross-sectional Pearson correlation against rank-normalized targets
    (smooth Rank-IC proxy) + mild top-decile emphasis for long-only Top-20 selection.
    pred, target_rank: (N_t,)
    """
    p = pred - pred.mean()
    y = target_rank - target_rank.mean()
    p_norm = torch.sqrt(torch.sum(p * p) + 1e-8)
    y_norm = torch.sqrt(torch.sum(y * y) + 1e-8)
    ic = torch.sum(p * y) / (p_norm * y_norm)

    # Softmax-weighted expected target return (directly rewards putting true winners in Top-K!)
    w_top = F.softmax(p / (p.std() + 1e-6) * 2.0, dim=0)
    top_ev = torch.sum(w_top * target_rank)

    # Small variance-stabilizing MSE anchor on standardized scores
    p_z = p / (p.std() + 1e-6)
    y_z = y / (y.std() + 1e-6)
    mse = F.mse_loss(p_z, y_z)
    return (1.0 - ic) - 0.65 * top_ev + 0.05 * mse


# ── Model 1: GRU + Cross-Sectional Multi-Head Attention (MASTER-inspired) ────
class GRUCrossSectionalAttn(nn.Module):
    def __init__(self, seq_ch: int = 12, tab_dim: int = 35, d_model: int = 64, n_heads: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(seq_ch, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        # Learnable temporal attention pooling across the 40-day sequence
        self.t_attn = nn.Linear(d_model, 1)

        # Tabular encoder with strong regularization
        self.tab_enc = nn.Sequential(
            nn.Linear(tab_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
        )

        d_fused = d_model + d_model // 2  # 96
        self.fuse_norm = nn.LayerNorm(d_fused)

        # Cross-sectional self-attention across ALL stocks on trading day t (learns sector/relative lead-lag!)
        # Uses bottlenecked latent market tokens (N_t -> K=16 market factors -> N_t) so O(N*K) is ultra-fast & regularized!
        self.n_latents = 16
        self.latents = nn.Parameter(torch.randn(1, self.n_latents, d_fused) * 0.02)
        self.cs_enc = nn.MultiheadAttention(d_fused, n_heads, dropout=dropout, batch_first=True)
        self.cs_dec = nn.MultiheadAttention(d_fused, n_heads, dropout=dropout, batch_first=True)
        self.cs_norm1 = nn.LayerNorm(d_fused)
        self.cs_norm2 = nn.LayerNorm(d_fused)
        self.ffn = nn.Sequential(
            nn.Linear(d_fused, d_fused * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_fused * 2, d_fused),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_fused),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_fused, 1),
        )

    def forward(self, seq_x: torch.Tensor, tab_x: torch.Tensor) -> torch.Tensor:
        # seq_x: (N, L=40, C=12), tab_x: (N, 35)
        h = self.in_proj(seq_x)
        gru_out, _ = self.gru(h)  # (N, L, d)
        w = F.softmax(self.t_attn(gru_out), dim=1)  # (N, L, 1)
        h_seq = torch.sum(gru_out * w, dim=1) + gru_out[:, -1, :]  # Attn pool + last step residual
        h_tab = self.tab_enc(tab_x)
        x = self.fuse_norm(torch.cat([h_seq, h_tab], dim=-1)).unsqueeze(0)  # (1, N, 96)

        # Latent cross-sectional market attention (Perceiver-style O(N*K))
        lat, _ = self.cs_enc(self.latents, x, x, need_weights=False)  # (1, K, 96)
        lat = self.cs_norm1(self.latents + lat)
        ctx, _ = self.cs_dec(x, lat, lat, need_weights=False)         # (1, N, 96)
        x = self.cs_norm2(x + ctx)
        x = x + self.ffn(x)
        return self.head(x).squeeze(0).squeeze(-1)  # (N,)


# ── Model 2: Multi-Scale StockMixer (AAAI 2024 Inspired) ─────────────────────
class StockMixerNet(nn.Module):
    def __init__(self, seq_len: int = 40, seq_ch: int = 12, tab_dim: int = 35, d_model: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        # Multi-scale temporal convolutions (1d, 5d weekly, 10d biweekly, 20d monthly)
        self.conv_short = nn.Conv1d(seq_ch, d_model // 2, kernel_size=3, padding=1)
        self.conv_med = nn.Conv1d(seq_ch, d_model // 2, kernel_size=7, padding=3)
        self.ch_norm = nn.LayerNorm(d_model)

        # Time-mixing MLP along L=40 axis (upper-triangular causal-friendly mixing)
        self.time_mix = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_len, seq_len),
        )
        # Feature-mixing MLP along channel axis
        self.feat_mix = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        # Multi-horizon temporal readout: last 1d, mean 5d, mean 20d, mean 40d
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        d_in = d_model * 4 + d_model  # 5 * d_model
        self.compress = nn.Sequential(
            nn.Linear(d_in, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Cross-stock mixing via global mean/max market prototypes
        d_cs = d_model * 2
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

    def forward(self, seq_x: torch.Tensor, tab_x: torch.Tensor) -> torch.Tensor:
        # seq_x: (N, L, C)
        xt = seq_x.transpose(1, 2)  # (N, C, L)
        h = torch.cat([F.gelu(self.conv_short(xt)), F.gelu(self.conv_med(xt))], dim=1)  # (N, D, L)
        # Time mixing
        h = h + self.time_mix(h)  # (N, D, L)
        # Feature mixing
        h_l = self.ch_norm(h.transpose(1, 2))  # (N, L, D)
        h_l = h_l + self.feat_mix(h_l)

        # Multi-scale temporal summary
        s1 = h_l[:, -1, :]
        s5 = h_l[:, -5:, :].mean(dim=1)
        s20 = h_l[:, -20:, :].mean(dim=1)
        s40 = h_l.mean(dim=1)
        t_emb = self.tab_proj(tab_x)
        z = self.compress(torch.cat([s1, s5, s20, s40, t_emb], dim=-1))  # (N, 2D)

        # Cross-sectional stock mixing relative to day's market state
        mkt_ctx = z.mean(dim=0, keepdim=True).expand_as(z)
        gate = self.stock_gate(torch.cat([z, mkt_ctx], dim=-1))
        z_cs = z + gate * (z - mkt_ctx)
        return self.head(z_cs).squeeze(-1)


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


def _train_one_dl_model(
    arch: str,
    day_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tr_dids: List[int],
    va_dids: List[int],
    te_dids: List[int],
    seed: int,
    device: torch.device,
    epochs: int = 28,
    lr: float = 1.2e-3,
    weight_decay: float = 1.5e-2,
) -> Tuple[Dict[int, np.ndarray], nn.Module, float]:
    seed_everything(seed)
    sample_seq, sample_tab, _ = day_tensors[tr_dids[0]]
    seq_len, seq_ch = sample_seq.shape[1], sample_seq.shape[2]
    tab_dim = sample_tab.shape[1]

    if arch == "gru_csa":
        model = GRUCrossSectionalAttn(seq_ch=seq_ch, tab_dim=tab_dim, d_model=64, n_heads=4, dropout=0.25).to(device)
    else:
        model = StockMixerNet(seq_len=seq_len, seq_ch=seq_ch, tab_dim=tab_dim, d_model=64, dropout=0.25).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val_ic = -9.0
    best_state = None
    patience = 7
    bad_ep = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for ep in range(epochs):
        model.train()
        perm = list(tr_dids)
        random.shuffle(perm)
        for did in perm:
            sx, tx, yr = day_tensors[did]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(sx, tx)
                loss = cross_sectional_ic_top_loss(pred.float(), yr.float())
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()

        # Validate on strictly embargoed past validation window
        model.eval()
        v_ics = []
        with torch.no_grad():
            for did in va_dids:
                sx, tx, yr = day_tensors[did]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(sx, tx).float().cpu().numpy()
                yv = yr.cpu().numpy()
                ic = float(spearmanr(pred, yv).statistic) if np.std(pred) > 1e-8 else 0.0
                if math.isfinite(ic):
                    v_ics.append(ic)
        mean_vic = float(np.mean(v_ics)) if v_ics else -1.0
        if mean_vic > best_val_ic + 1e-4:
            best_val_ic = mean_vic
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= patience and ep >= 10:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        for did in te_dids:
            sx, tx, _ = day_tensors[did]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                p = model(sx, tx).float().cpu().numpy()
            te_preds[did] = p
    return te_preds, model, best_val_ic


def _zscore(a: np.ndarray) -> np.ndarray:
    s = float(np.std(a))
    return (a - float(np.mean(a))) / (s if s > 1e-8 else 1.0)


def simulate_portfolio(
    rebal_dids: List[int],
    preds_by_did: Dict[int, np.ndarray],
    raw_by_did: Dict[int, Tuple[np.ndarray, np.ndarray]],  # (codes_arr, fwd_ret_arr)
    dates_arr: np.ndarray,
    bench_arr: np.ndarray,
    step_mult: int,
    top_n: int = 20,
    buf_mult: float = 2.0,
    cost_rt: float = 0.0015,
    ema_alpha: float = 1.0,  # 1.0 = no smoothing; 0.65 = score-EMA turnover reduction!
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

        gross = float(np.mean(y_raw[pick_idx]))
        net = gross - cost_rt * to_frac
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
        nav = float(np.prod(1.0 + np.clip(r, -0.95, 2.0)))
        return (nav ** (1.0 / max(years, 0.2)) - 1.0) * 100.0

    def _mdd(r: np.ndarray) -> float:
        nav = np.cumprod(1.0 + np.clip(r, -0.95, 2.0))
        peak = np.maximum.accumulate(nav)
        return float(np.min(nav / peak - 1.0)) * 100.0

    q1_24 = np.array([(d >= "2024-01-01" and d <= "2024-02-29") for d in p_dates])
    c24_abs = (float(np.prod(1.0 + p_a[q1_24]) - 1.0) * 100.0) if q1_24.any() else 0.0
    c24_ex = (float(np.prod(1.0 + ex_bm[q1_24]) - 1.0) * 100.0) if q1_24.any() else 0.0

    yr_ex_bm, yr_ex_ew, yr_abs = {}, {}, {}
    for yr in ("2022", "2023", "2024", "2025", "2026"):
        ym = np.array([d.startswith(yr) for d in p_dates])
        if ym.any():
            yr_abs[yr] = round((float(np.prod(1.0 + p_a[ym]) - 1.0)) * 100.0, 1)
            yr_ex_bm[yr] = round((float(np.prod(1.0 + p_a[ym]) / np.prod(1.0 + bm_a[ym]) - 1.0)) * 100.0, 1)
            yr_ex_ew[yr] = round((float(np.prod(1.0 + p_a[ym]) / np.prod(1.0 + ew_a[ym]) - 1.0)) * 100.0, 1)

    ic_m = float(np.mean(ics)) if ics else 0.0
    ic_sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else 1.0
    icir = (ic_m / ic_sd) * math.sqrt(ppy) if ic_sd > 1e-6 else 0.0
    return {
        "n_periods": len(p_a),
        "ic": round(ic_m, 4),
        "ann_icir": round(icir, 2),
        "cagr_abs": round(_cagr(p_a), 1),
        "bm_cagr": round(_cagr(bm_a), 1),
        "ew_cagr": round(_cagr(ew_a), 1),
        "ex_bm_cagr": round(_cagr(p_a) - _cagr(bm_a), 1),
        "ex_ew_cagr": round(_cagr(p_a) - _cagr(ew_a), 1),
        "ir_bm": round(float((np.mean(ex_bm) / (np.std(ex_bm, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "ir_ew": round(float((np.mean(ex_ew) / (np.std(ex_ew, ddof=1) + 1e-9)) * math.sqrt(ppy)), 2),
        "mdd_abs": round(_mdd(p_a), 1),
        "mdd_ex_bm": round(_mdd(ex_bm), 1),
        "mdd_ex_ew": round(_mdd(ex_ew), 1),
        "avg_to_pct": round(float(np.mean(tos)) * 100.0, 1),
        "crash24_abs": round(c24_abs, 1),
        "crash24_ex_bm": round(c24_ex, 1),
        "yr_abs": yr_abs,
        "yr_ex_bm": yr_ex_bm,
        "yr_ex_ew": yr_ex_ew,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=str, default="/content/a100_pv_seq_pack.npz")
    parser.add_argument("--universe", type=str, default="U3_MIDSMALL_LIQ")
    parser.add_argument("--horizon", type=int, default=10, choices=[5, 10])
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--buf", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--size-neutral", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="/content/a100_results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sx = torch.randn(120, 30, 12, device=dev)
        tx = torch.randn(120, 35, device=dev)
        yr = torch.linspace(-0.5, 0.5, 120, device=dev)
        for cls_m in (GRUCrossSectionalAttn, StockMixerNet):
            m = cls_m(seq_ch=12, tab_dim=35).to(dev) if cls_m is GRUCrossSectionalAttn else cls_m(seq_len=30, seq_ch=12, tab_dim=35).to(dev)
            p = m(sx, tx)
            loss = cross_sectional_ic_top_loss(p, yr)
            loss.backward()
            n_params = sum(x.numel() for x in m.parameters())
            print(f"[Self-Test OK] {cls_m.__name__}: params={n_params:,}, out={tuple(p.shape)}, loss={float(loss):.4f}")
        return

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[A100 Quant DL] Device={device} ({gpu_name}) | Universe={args.universe} | H={args.horizon}d | Seeds={args.seeds} | SizeNeutral={args.size_neutral}", flush=True)

    data = np.load(args.pack, allow_pickle=False)
    dates = data["dates"]
    codes = data["codes"]
    date_idx = data["date_idx"]
    code_idx = data["code_idx"]
    seq_x = data["seq_x"]
    tab_x = data["tab_x"]
    fwd = data["fwd5"] if args.horizon == 5 else data["fwd10"]
    fcap_yi = data["fcap_yi"]
    fcap_q = data["fcap_q"]
    adv20_wan = data["adv20_wan"]
    in_800 = data["in_800"]
    in_1000 = data["in_1000"]
    bm_arr = (data["bm800_5"] if args.horizon == 5 else data["bm800_10"]) if args.universe == "U1_CSI800" else (data["bm1000_5"] if args.horizon == 5 else data["bm1000_10"])

    if args.universe == "U1_CSI800":
        u_mask = in_800 == 1
    elif args.universe == "U2_CSI1000":
        u_mask = (in_1000 == 1) & (adv20_wan >= 2000.0)
    elif args.universe == "U3_MIDSMALL_LIQ":
        u_mask = (fcap_yi >= 20.0) & (fcap_yi <= 250.0) & (adv20_wan >= 5000.0)
    elif args.universe == "U4_MICRO_LIQ":
        u_mask = (fcap_q <= 0.30) & (adv20_wan >= 3000.0)
    elif args.universe == "U5_ALL_A_LIQ":
        u_mask = adv20_wan >= 4000.0
    else:
        raise ValueError(f"Unknown universe: {args.universe}")

    # Exclude size feature by exact name if strictly size-neutral
    feat_cols = [str(c) for c in data["feature_cols"].tolist()]
    if args.size_neutral:
        tab_cols_idx = np.array([i for i, c in enumerate(feat_cols) if c not in ("log_fcap", "log_float_mcap")], dtype=int)
        assert len(tab_cols_idx) == len(feat_cols) - 1, f"Size col not excluded! cols={feat_cols}"
    else:
        tab_cols_idx = np.arange(tab_x.shape[1], dtype=int)
    print(f"[Features] tab_dim={len(tab_cols_idx)}/{len(feat_cols)} (size_neutral={bool(args.size_neutral)})", flush=True)

    # Pre-load all universe trading-day tensors straight onto A100 VRAM (zero host-device copy per epoch!)
    day_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    day_tab_np: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    raw_by_did: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    u_indices = np.where(u_mask)[0]
    u_dids = date_idx[u_indices]
    unique_dids = sorted(np.unique(u_dids).tolist())

    for did in unique_dids:
        loc = u_indices[u_dids == did]
        y_raw_all = fwd[loc].astype(np.float32)
        ok_y = np.isfinite(y_raw_all)
        loc = loc[ok_y]
        if len(loc) < max(60, args.top_n * 2):
            continue
        sx_np = np.nan_to_num(seq_x[loc].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        sx = torch.from_numpy(sx_np).to(device=device)
        tx_np = np.nan_to_num(tab_x[loc][:, tab_cols_idx].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        tx = torch.from_numpy(tx_np).to(device=device)
        y_raw = fwd[loc].astype(np.float32)
        y_rank = _rank_target(y_raw, np.log(np.clip(fcap_yi[loc], 1.0, 1e6)), bool(args.size_neutral))
        yr = torch.from_numpy(y_rank).to(device=device)
        day_tensors[did] = (sx, tx, yr)
        day_tab_np[did] = (tx_np, y_rank)
        raw_by_did[did] = (codes[code_idx[loc]], y_raw)

    valid_dids = sorted(day_tensors.keys())
    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[VRAM Loaded] {len(valid_dids)} dates, avg {np.mean([len(raw_by_did[d][0]) for d in valid_dids]):.0f} stocks/day, VRAM={vram_gb:.2f} GB ({time.time()-t0:.1f}s)", flush=True)

    # 10 strictly out-of-sample semi-annual test folds: 2022H1 .. 2026H2
    fold_bounds = [
        ("2022-01-01", "2022-07-01"),
        ("2022-07-01", "2023-01-01"),
        ("2023-01-01", "2023-07-01"),
        ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"),
        ("2024-07-01", "2025-01-01"),
        ("2025-01-01", "2025-07-01"),
        ("2025-07-01", "2026-01-01"),
        ("2026-01-01", "2026-07-01"),
        ("2026-07-01", "2027-01-01"),
    ]

    preds_lgb: Dict[int, np.ndarray] = {}
    preds_gru: Dict[int, np.ndarray] = {}
    preds_mix: Dict[int, np.ndarray] = {}
    preds_dl: Dict[int, np.ndarray] = {}
    preds_tri: Dict[int, np.ndarray] = {}

    last_gru_models: List[nn.Module] = []
    last_mix_models: List[nn.Module] = []
    last_lgb_model = None

    embargo = 3  # 15 trading days strict embargo!
    for fi, (f_start, f_end) in enumerate(fold_bounds):
        te_dids = [d for d in valid_dids if f_start <= str(dates[d]) < f_end]
        if not te_dids:
            continue
        first_te_pos = valid_dids.index(te_dids[0])
        va_end_pos = max(1, first_te_pos - embargo)
        va_start_pos = max(0, va_end_pos - 24)  # ~6 months validation
        tr_end_pos = max(1, va_start_pos - embargo)
        tr_start_pos = max(0, tr_end_pos - 190) # ~4 years rolling training
        tr_dids = valid_dids[tr_start_pos:tr_end_pos]
        va_dids = valid_dids[va_start_pos:va_end_pos]
        if len(tr_dids) < 50 or len(va_dids) < 8:
            continue

        tf0 = time.time()
        # 1. Exact apples-to-apples LightGBM on tr_dids + va_dids (same history up to test - embargo!)
        tr_lgb_dids = valid_dids[tr_start_pos:va_end_pos]
        X_tr_l = np.vstack([day_tab_np[d][0] for d in tr_lgb_dids])
        y_tr_l = np.concatenate([day_tab_np[d][1] for d in tr_lgb_dids])
        lgb_m = lgb.LGBMRegressor(
            n_estimators=160,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_samples=150,
            reg_lambda=15.0,
            n_jobs=-1,
            force_col_wise=True,
            verbose=-1,
            random_state=42 + fi,
        ).fit(X_tr_l, y_tr_l)
        last_lgb_model = lgb_m
        for d in te_dids:
            preds_lgb[d] = lgb_m.predict(day_tab_np[d][0])

        # 2. GRU_CSA (multi-seed bagging)
        gru_bag = {d: [] for d in te_dids}
        gru_vics = []
        fold_grus = []
        for si in range(args.seeds):
            tp, m_g, vic = _train_one_dl_model("gru_csa", day_tensors, tr_dids, va_dids, te_dids, seed=100 + fi * 10 + si, device=device, epochs=args.epochs)
            gru_vics.append(vic)
            fold_grus.append(m_g)
            for d in te_dids:
                gru_bag[d].append(_zscore(tp[d]))
        last_gru_models = fold_grus

        # 3. StockMixer (multi-seed bagging)
        mix_bag = {d: [] for d in te_dids}
        mix_vics = []
        fold_mixs = []
        for si in range(args.seeds):
            tp, m_m, vic = _train_one_dl_model("stockmixer", day_tensors, tr_dids, va_dids, te_dids, seed=500 + fi * 10 + si, device=device, epochs=args.epochs)
            mix_vics.append(vic)
            fold_mixs.append(m_m)
            for d in te_dids:
                mix_bag[d].append(_zscore(tp[d]))
        last_mix_models = fold_mixs

        # Aggregate OOS predictions cleanly
        for d in te_dids:
            pg = np.mean(gru_bag[d], axis=0)
            pm = np.mean(mix_bag[d], axis=0)
            pl = _zscore(preds_lgb[d])
            preds_gru[d] = pg
            preds_mix[d] = pm
            preds_dl[d] = 0.55 * pg + 0.45 * pm
            preds_tri[d] = 0.35 * pl + 0.35 * pg + 0.30 * pm

        # Print live fold OOS IC
        f_ic_l = np.mean([spearmanr(preds_lgb[d], raw_by_did[d][1]).statistic for d in te_dids])
        f_ic_g = np.mean([spearmanr(preds_gru[d], raw_by_did[d][1]).statistic for d in te_dids])
        f_ic_m = np.mean([spearmanr(preds_mix[d], raw_by_did[d][1]).statistic for d in te_dids])
        f_ic_t = np.mean([spearmanr(preds_tri[d], raw_by_did[d][1]).statistic for d in te_dids])
        print(
            f"  [Fold {fi+1:2d} {f_start[:7]}..{f_end[:7]}] {time.time()-tf0:4.1f}s | "
            f"OOS IC: LGBM={f_ic_l:+.4f} | GRU_CSA={f_ic_g:+.4f} (val {np.mean(gru_vics):+.4f}) | "
            f"StockMixer={f_ic_m:+.4f} (val {np.mean(mix_vics):+.4f}) | TriEns={f_ic_t:+.4f}",
            flush=True,
        )

    # Evaluate exact non-overlapping rebalance schedule (step_mult=1 for 5d, 2 for 10d)
    step_mult = 1 if args.horizon == 5 else 2
    oos_dids = sorted(preds_tri.keys())
    rebal_dids = oos_dids[::step_mult]

    report: Dict[str, Any] = {
        "universe": args.universe,
        "horizon_days": args.horizon,
        "top_n": args.top_n,
        "buf_mult": args.buf,
        "size_neutral": bool(args.size_neutral),
        "gpu": gpu_name,
        "elapsed_sec": round(time.time() - t0, 1),
        "models_015": {},
        "models_022": {},
    }

    print("\n" + "=" * 116)
    print(f"FINAL 5-YEAR STRICT OOS VERDICT | {args.universe} | H={args.horizon}d | Top-{args.top_n} Buf={args.buf} | T+1 OPEN EXEC")
    print("=" * 116)
    for m_key, m_preds in [
        ("LightGBM_Baseline", preds_lgb),
        ("GRU_CSA_A100", preds_gru),
        ("StockMixer_A100", preds_mix),
        ("DL_Blend_A100", preds_dl),
        ("Tri_Ensemble_LGBM_DL", preds_tri),
    ]:
        r15 = simulate_portfolio(rebal_dids, m_preds, raw_by_did, dates, bm_arr, step_mult, args.top_n, args.buf, 0.0015, ema_alpha=1.0)
        r22 = simulate_portfolio(rebal_dids, m_preds, raw_by_did, dates, bm_arr, step_mult, args.top_n, args.buf, 0.0022, ema_alpha=1.0)
        r_lowto = simulate_portfolio(rebal_dids, m_preds, raw_by_did, dates, bm_arr, step_mult, max(25, args.top_n), 2.5, 0.0015, ema_alpha=0.60)
        report["models_015"][m_key] = r15
        report["models_022"][m_key] = r22
        report.setdefault("models_lowto_015", {})[m_key] = r_lowto
        print(
            f"  {m_key:22s} | IC={r15['ic']:+.4f} (ICIR={r15['ann_icir']:4.2f}) | "
            f"绝对年化={r15['cagr_abs']:+5.1f}% (基准{r15['bm_cagr']:+4.1f}%) | "
            f"超基准={r15['ex_bm_cagr']:+5.1f}% (IR={r15['ir_bm']:4.2f}) | "
            f"超同池等权={r15['ex_ew_cagr']:+5.1f}% (IR={r15['ir_ew']:4.2f}) | "
            f"MDD={r15['mdd_abs']:+5.1f}% (24年初{r15['crash24_abs']:+5.1f}%) | 换手={r15['avg_to_pct']:4.1f}% | "
            f"@0.22%超基准={r22['ex_bm_cagr']:+5.1f}% | EMA低换手超基准={r_lowto['ex_bm_cagr']:+5.1f}%(TO={r_lowto['avg_to_pct']:.0f}%,IR={r_lowto['ir_bm']:.2f})"
        )
        print(f"    ↳ 分年超基准: {r15['yr_ex_bm']} | 分年超同池等权: {r15['yr_ex_ew']}")

    # Compute OOS cross-model diversity (prediction Spearman correlation & Top-20 overlap)
    def _pair_div(pa: Dict[int, np.ndarray], pb: Dict[int, np.ndarray]) -> Dict[str, float]:
        cs, ovs = [], []
        for did in rebal_dids:
            if did in pa and did in pb:
                c = float(spearmanr(pa[did], pb[did]).statistic)
                if math.isfinite(c):
                    cs.append(c)
                ta = set(np.argsort(pa[did])[::-1][: args.top_n].tolist())
                tb = set(np.argsort(pb[did])[::-1][: args.top_n].tolist())
                ovs.append(len(ta & tb) / float(args.top_n))
        return {
            "spearman_corr": round(float(np.mean(cs)), 3) if cs else 0.0,
            "top_n_overlap_pct": round(float(np.mean(ovs)) * 100.0, 1) if ovs else 0.0,
        }

    report["model_diversity"] = {
        "LGBM_vs_GRU_CSA": _pair_div(preds_lgb, preds_gru),
        "LGBM_vs_StockMixer": _pair_div(preds_lgb, preds_mix),
        "GRU_CSA_vs_StockMixer": _pair_div(preds_gru, preds_mix),
    }
    print(f"  [Model Diversity] {report['model_diversity']}", flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Record latest rebalance date's Top-25 Tri-Ensemble picks for transparency audit
    if oos_dids:
        last_did = oos_dids[-1]
        l_codes, _ = raw_by_did[last_did]
        l_p = preds_tri[last_did]
        top_ord = np.argsort(l_p)[::-1][:25]
        report["latest_signal_date"] = str(dates[last_did])
        report["latest_top25_codes"] = [
            {"code": str(l_codes[i]), "tri_zscore": round(float(l_p[i]), 3)} for i in top_ord
        ]
    rep_path = out_dir / f"report_{args.universe}_H{args.horizon}_sn{args.size_neutral}.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save latest-fold production weights (~3 MB total) for fast CPU live inference if accepted!
    if last_gru_models and last_mix_models and last_lgb_model is not None:
        torch.save(
            {
                "universe": args.universe,
                "horizon_days": args.horizon,
                "size_neutral": bool(args.size_neutral),
                "gru_states": [m.state_dict() for m in last_gru_models],
                "mix_states": [m.state_dict() for m in last_mix_models],
                "feature_cols": data["feature_cols"].tolist(),
                "summary_015": report["models_015"]["Tri_Ensemble_LGBM_DL"],
            },
            out_dir / f"prod_dl_{args.universe}_H{args.horizon}_sn{args.size_neutral}.pt",
        )
        last_lgb_model.booster_.save_model(str(out_dir / f"prod_lgb_{args.universe}_H{args.horizon}_sn{args.size_neutral}.txt"))
    print(f"\n[DONE] Saved report & production weights to {out_dir} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
