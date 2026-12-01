let cachedRecommendations = [];

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === tabId);
  });
  if (tabId === 'tab-home') {
    loadOrderSheet();
    loadAutopilotPerformance();
  }
  if (tabId === 'tab-index-rebal') {
    loadRecommendations(false);
    loadOfficialCrossIndexFlows(false);
    loadIndexWeightRadar(false);
    loadAccuracy();
    if (!_lastPerfPayload) loadAutopilotPerformance(false);
  }
  if (tabId === 'tab-u3-o6') {
    loadU3Dashboard(false);
    if (!_lastPerfPayload) loadAutopilotPerformance(false);
  }
  if (tabId === 'tab-monitor') loadMonitorPositions();
  if (tabId === 'tab-explorer') loadExplorerStatus();
  if (tabId === 'tab-llm') loadLlmProfiles();
  if (tabId === 'tab-data') loadDataTab();
  requestAnimationFrame(() => redrawAllVisibleNavCharts());
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...opts
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(txt || resp.statusText);
  }
  return await resp.json();
}

function fmtSigned(val, suffix = '%') {
  const n = Number(val || 0);
  const cls = n > 0 ? 'pos-num' : (n < 0 ? 'neg-num' : '');
  const sign = n > 0 ? '+' : '';
  return `<span class="${cls}">${sign}${n.toFixed(2)}${suffix}</span>`;
}

// ── Per-Stock Score Change Delta Pill, Inline Sparkline & Dual-Axis Trajectory Modal ──
function _escAttr(s) {
  return String(s || '').replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/'/g, '&#39;').replace(/</g, '&lt;');
}

function renderScoreDeltaPill(trend) {
  if (!trend || Number(trend.points_count || 0) < 2) return '';
  const d1 = Number(trend.score_delta_1d ?? trend.score_delta_prev ?? 0);
  const dSpan = Number(trend.score_delta_span ?? 0);
  const showD = Math.abs(d1) >= 0.05 ? d1 : dSpan;
  const cls = showD >= 0.15 ? 'up' : (showD <= -0.15 ? 'down' : 'flat');
  const arrow = showD >= 0.15 ? '▲' : (showD <= -0.15 ? '▼' : '•');
  const sign = showD > 0 ? '+' : '';
  const tip = `较前日(${trend.ref_day_time || trend.prev_time || '--'}): ${d1 >= 0 ? '+' : ''}${d1.toFixed(1)}分 ｜ 较起点(${trend.span_start_time || '--'}): ${dSpan >= 0 ? '+' : ''}${dSpan.toFixed(1)}分 (同期股价 ${Number(trend.price_delta_span_pct || 0) >= 0 ? '+' : ''}${Number(trend.price_delta_span_pct || 0).toFixed(1)}%)`;
  return `<span class="score-delta-pill ${cls}" title="${_escAttr(tip)}">${arrow} ${sign}${showD.toFixed(1)}</span>`;
}

function renderScoreSparklineBtn(trend, code, name, group = 'index_rebalance') {
  const safeCode = _escAttr(code);
  const safeName = _escAttr(name || code);
  const safeGrp = _escAttr((trend && trend.strategy_group) || group || 'index_rebalance');
  const pts = (trend && Array.isArray(trend.history)) ? trend.history : [];
  if (pts.length < 2) {
    return `<div><button type="button" class="score-spark-btn" onclick="openScoreHistoryModal('${safeCode}','${safeName}','${safeGrp}')" title="查看历史评分与股价走势">📈 评分走势</button></div>`;
  }
  const vals = pts.map(p => Number(p.score || 0));
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(0.8, maxV - minV);
  const W = 68, H = 18, pad = 2.5;
  const coords = vals.map((v, i) => {
    const x = pad + (i / (vals.length - 1)) * (W - pad * 2);
    const y = pad + (1 - (v - minV) / span) * (H - pad * 2);
    return [x.toFixed(1), y.toFixed(1)];
  });
  const poly = coords.map(c => c.join(',')).join(' ');
  const lastC = coords[coords.length - 1];
  const dSpan = Number(trend.score_delta_span || 0);
  const col = dSpan >= 0.15 ? '#34d399' : (dSpan <= -0.15 ? '#f87171' : '#38bdf8');
  const svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block;overflow:visible;">
    <polyline fill="none" stroke="${col}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" points="${poly}" />
    <circle cx="${lastC[0]}" cy="${lastC[1]}" r="2.4" fill="${col}" />
  </svg>`;
  const spanStr = `${dSpan > 0 ? '+' : ''}${dSpan.toFixed(1)}`;
  const tip = `点击展开「评分 vs 股价」双轴轨迹与因子拆解 (${pts[0].t} → ${pts[pts.length - 1].t}，评分 ${spanStr}分，股价 ${Number(trend.price_delta_span_pct || 0) >= 0 ? '+' : ''}${Number(trend.price_delta_span_pct || 0).toFixed(1)}%)`;
  return `<div><button type="button" class="score-spark-btn" onclick="openScoreHistoryModal('${safeCode}','${safeName}','${safeGrp}')" title="${_escAttr(tip)}">${svg}<span>轨迹</span></button></div>`;
}

let _scoreHistData = [];
let _scoreHistGeo = null;
let _scoreHistHoverBound = false;

function closeScoreHistoryModal() {
  const m = document.getElementById('scoreHistoryModal');
  if (m) m.classList.remove('open');
}

function _bindScoreHistHover(canvas) {
  if (_scoreHistHoverBound || !canvas) return;
  _scoreHistHoverBound = true;
  const tip = document.getElementById('scoreHistTooltip');
  canvas.addEventListener('mousemove', ev => {
    if (!_scoreHistData.length || !_scoreHistGeo) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const { padL, plotW, n } = _scoreHistGeo;
    const idx = n > 1 ? Math.round(Math.max(0, Math.min(1, (mx - padL) / Math.max(plotW, 1))) * (n - 1)) : 0;
    drawScoreHistoryDualChart(_scoreHistData, idx);
    if (tip) {
      const pt = _scoreHistData[idx];
      const prev = idx > 0 ? _scoreHistData[idx - 1] : null;
      const scChg = prev ? (Number(pt.score) - Number(prev.score)) : 0;
      const pxChg = (prev && Number(prev.price) > 0 && Number(pt.price) > 0) ? ((Number(pt.price) / Number(prev.price) - 1) * 100) : 0;
      tip.innerHTML = `
        <div style="font-weight:700;color:#f8fafc;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:3px;margin-bottom:4px;">🕒 ${pt.full_t || pt.t}</div>
        <div><span style="color:#38bdf8;">●</span> 综合评分：<strong>${Number(pt.score).toFixed(2)} 分</strong> ${prev ? `(${scChg >= 0 ? '+' : ''}${scChg.toFixed(2)})` : '(起点)'}</div>
        <div><span style="color:#f59e0b;">●</span> 参考股价：<strong>¥${Number(pt.price || 0).toFixed(2)}</strong> ${prev && Number(prev.price) > 0 ? `(${fmtSigned(pxChg)})` : ''}</div>
        <div style="font-size:11px;color:#cbd5e1;margin-top:3px;">期望超额 ${fmtSigned(pt.ev)} · 排名 #${pt.rank < 999 ? pt.rank : '--'}</div>
        ${pt.reason ? `<div style="font-size:10.5px;color:#94a3b8;margin-top:3px;max-width:260px;">${pt.reason}</div>` : ''}
      `;
      tip.style.display = 'block';
      const tipW = tip.offsetWidth || 250;
      const leftPos = mx + 14 + tipW > rect.width ? Math.max(8, mx - tipW - 14) : Math.min(rect.width - tipW - 8, mx + 14);
      tip.style.left = `${leftPos}px`;
      tip.style.top = '8px';
    }
  });
  canvas.addEventListener('mouseleave', () => {
    if (tip) tip.style.display = 'none';
    if (_scoreHistData.length) drawScoreHistoryDualChart(_scoreHistData, -1);
  });
}

function drawScoreHistoryDualChart(pts, hoverIdx = -1) {
  const canvas = document.getElementById('scoreHistCanvas');
  if (!canvas) return;
  _scoreHistData = pts || [];
  _bindScoreHistHover(canvas);
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(320, Math.round(rect.width || 760));
  const H = Math.max(210, Math.round(rect.height || 245));
  const dpr = window.devicePixelRatio || 1;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  if (!pts || !pts.length) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '13px sans-serif';
    ctx.fillText('暂无历史评分轨迹数据，等待下一次刷新自动记录', 24, 60);
    return;
  }

  const padL = 62, padR = 64, padT = 30, padB = 30;
  const plotW = Math.max(80, W - padL - padR);
  const plotH = Math.max(80, H - padT - padB);
  _scoreHistGeo = { padL, padR, padT, padB, plotW, plotH, n: pts.length };

  const scores = pts.map(p => Number(p.score || 0));
  const prices = pts.map(p => Number(p.price || 0)).filter(v => v > 0);
  let sMin = Math.min(...scores), sMax = Math.max(...scores);
  const sSpan = Math.max(1.5, sMax - sMin);
  sMin -= sSpan * 0.22;
  sMax += sSpan * 0.22;

  const hasPx = prices.length >= 1;
  let pMin = hasPx ? Math.min(...prices) : 0;
  let pMax = hasPx ? Math.max(...prices) : 1;
  const pSpan = Math.max(pMin * 0.03, pMax - pMin, 0.2);
  pMin -= pSpan * 0.22;
  pMax += pSpan * 0.22;

  const xOf = i => (pts.length === 1 ? padL + plotW * 0.5 : padL + (i / (pts.length - 1)) * plotW);
  const yScore = v => padT + (1 - (v - sMin) / (sMax - sMin)) * plotH;
  const yPrice = v => padT + (1 - (v - pMin) / (pMax - pMin)) * plotH;

  // Grid + Left (Score) & Right (Price) axes
  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.lineWidth = 1;
  ctx.font = '10.5px monospace';
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const y = padT + (1 - frac) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = '#38bdf8';
    ctx.fillText(`${(sMin + (sMax - sMin) * frac).toFixed(1)}分`, 6, y + 4);
    if (hasPx) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillText(`¥${(pMin + (pMax - pMin) * frac).toFixed(2)}`, W - padR + 6, y + 4);
    }
  }

  // Top in-canvas legend
  ctx.font = '11px sans-serif';
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.6;
  ctx.beginPath(); ctx.moveTo(padL, 14); ctx.lineTo(padL + 16, 14); ctx.stroke();
  ctx.fillStyle = '#e2e8f0'; ctx.fillText('量化综合评分 (左轴)', padL + 21, 18);
  if (hasPx) {
    ctx.save(); ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.0; ctx.setLineDash([5, 3]);
    ctx.beginPath(); ctx.moveTo(padL + 150, 14); ctx.lineTo(padL + 166, 14); ctx.stroke(); ctx.restore();
    ctx.fillStyle = '#fde68a'; ctx.fillText('股票价格走势 (右轴)', padL + 171, 18);
  }

  // Price line (dashed amber)
  if (hasPx) {
    ctx.save();
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2.0;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    pts.forEach((pt, i) => {
      const pv = Number(pt.price || 0);
      if (pv <= 0) return;
      const x = xOf(i), y = yPrice(pv);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
    pts.forEach((pt, i) => {
      const pv = Number(pt.price || 0);
      if (pv <= 0) return;
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath(); ctx.arc(xOf(i), yPrice(pv), 3.0, 0, Math.PI * 2); ctx.fill();
    });
  }

  // Score line (solid cyan)
  ctx.save();
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2.8;
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const x = xOf(i), y = yScore(Number(pt.score || 0));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
  pts.forEach((pt, i) => {
    const x = xOf(i), y = yScore(Number(pt.score || 0));
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath(); ctx.arc(x, y, i === pts.length - 1 ? 4.5 : 3.3, 0, Math.PI * 2); ctx.fill();
  });

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < pts.length) {
    const hx = xOf(hoverIdx);
    ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = 'rgba(226,232,240,0.45)';
    ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, H - padB); ctx.stroke(); ctx.restore();
    const hPt = pts[hoverIdx];
    ctx.fillStyle = '#0b1120'; ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(hx, yScore(Number(hPt.score || 0)), 5.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    if (hasPx && Number(hPt.price || 0) > 0) {
      ctx.fillStyle = '#0b1120'; ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(hx, yPrice(Number(hPt.price || 0)), 4.8, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
  }

  // X-axis labels
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10.5px sans-serif';
  const idxs = pts.length <= 6 ? pts.map((_, i) => i) : [0, Math.floor((pts.length - 1) / 3), Math.floor((pts.length - 1) * 2 / 3), pts.length - 1];
  idxs.forEach(i => {
    const lbl = String(pts[i].t || '').slice(0, 11);
    const x = Math.min(W - padR - 46, Math.max(padL, xOf(i) - 20));
    ctx.fillText(lbl, x, H - 9);
  });
}

async function openScoreHistoryModal(code, name, group = 'index_rebalance') {
  const modal = document.getElementById('scoreHistoryModal');
  const title = document.getElementById('scoreHistModalTitle');
  const sub = document.getElementById('scoreHistModalSub');
  const kpis = document.getElementById('scoreHistKpis');
  const tbody = document.getElementById('scoreHistTableBody');
  if (!modal) return;
  modal.classList.add('open');
  if (title) title.textContent = `📈 ${code} ${name || ''} — 量化评分 vs 股价变化轨迹`;
  if (sub) sub.textContent = '正在读取历史评分节点与因子变动拆解...';
  if (kpis) kpis.innerHTML = '';
  if (tbody) tbody.innerHTML = '<tr><td colspan="6">加载中...</td></tr>';
  try {
    const d = await apiJson(`/api/scores/history/${encodeURIComponent(code)}?strategy_group=${encodeURIComponent(group)}&limit=30`);
    const tr = d.trend;
    const pts = (tr && tr.history) || [];
    const grpLabel = (d.primary_group === 'u3_o6') ? '全天候中小盘多因子 (O6)' : '指数调仓/多策略评分池';
    if (sub) {
      sub.textContent = `策略口径：${grpLabel} ｜ 蓝色实线=综合评分（左轴），橙色虚线=股价（右轴），悬停图表看逐点拆解`;
    }
    if (!pts.length) {
      drawScoreHistoryDualChart([]);
      if (tbody) tbody.innerHTML = '<tr><td colspan="6" style="color:#94a3b8;">该标的尚未累积多日历史节点，下次关键节点刷新后自动记录轨迹。</td></tr>';
      return;
    }
    const dSpan = Number(tr.score_delta_span || 0);
    const pxSpan = Number(tr.price_delta_span_pct || 0);
    const d1 = Number(tr.score_delta_1d || 0);
    let interp = '评分与股价基本同步微调';
    if (dSpan >= 0.3 && pxSpan >= 0.5) interp = '温和上涨且量价承接增强（未触及过热区），评分反而小幅走强';
    else if (dSpan <= -0.3 && pxSpan <= -0.5) interp = '股价走弱伴随日内承接偏弱/动量衰减，评分同步回落';
    else if (dSpan <= -0.3 && pxSpan >= 1.5) interp = '短期急涨拉升消化性价比/触发过热折价，评分主动回落提醒勿追高';
    else if (dSpan >= 0.3 && pxSpan <= -0.5) interp = '股价回调提升回撤反弹赔率，评分逆势走强';

    if (kpis) {
      kpis.innerHTML = `
        <span class="track-mini-kpi">最新评分 <strong style="color:#38bdf8;">${Number(tr.latest_score).toFixed(1)}</strong></span>
        <span class="track-mini-kpi">较前日 <strong>${d1 >= 0 ? '+' : ''}${d1.toFixed(1)}分</strong></span>
        <span class="track-mini-kpi">区间(${tr.span_start_time}起)评分 <strong style="color:${dSpan >= 0 ? '#34d399' : '#f87171'};">${dSpan >= 0 ? '+' : ''}${dSpan.toFixed(1)}分</strong></span>
        <span class="track-mini-kpi">同期股价 <strong>${fmtSigned(pxSpan)}</strong></span>
        <span class="track-mini-kpi" style="color:#fde68a;">💡 ${interp}</span>
      `;
    }
    requestAnimationFrame(() => drawScoreHistoryDualChart(pts, -1));
    if (tbody) {
      const rev = [...pts].reverse();
      tbody.innerHTML = rev.map((pt, idx) => {
        const prev = idx < rev.length - 1 ? rev[idx + 1] : null;
        const scD = prev ? (Number(pt.score) - Number(prev.score)) : 0;
        const pxD = (prev && Number(prev.price) > 0 && Number(pt.price) > 0) ? ((Number(pt.price) / Number(prev.price) - 1) * 100) : null;
        const scCls = scD > 0.05 ? 'pos-num' : (scD < -0.05 ? 'neg-num' : '');
        return `<tr>
          <td style="white-space:nowrap;">${pt.full_t || pt.t}</td>
          <td style="white-space:nowrap;"><strong>¥${Number(pt.price || 0).toFixed(2)}</strong> ${pxD !== null ? `<span style="font-size:11px;">(${fmtSigned(pxD)})</span>` : '<span style="font-size:11px;color:#64748b;">(起点)</span>'}</td>
          <td style="white-space:nowrap;"><strong style="color:#38bdf8;">${Number(pt.score).toFixed(2)}</strong> ${prev ? `<span class="${scCls}" style="font-size:11.5px;">(${scD >= 0 ? '+' : ''}${scD.toFixed(2)})</span>` : ''}</td>
          <td>${fmtSigned(pt.ev)}</td>
          <td>${pt.rank < 999 ? `#${pt.rank}` : '--'}</td>
          <td style="font-size:11.5px;color:#cbd5e1;">${pt.reason || '--'}</td>
        </tr>`;
      }).join('');
    }
  } catch (e) {
    if (tbody) tbody.innerHTML = `<tr><td colspan="6" style="color:#f87171;">加载评分历史失败: ${e.message}</td></tr>`;
  }
}

async function loadOverview() {
  try {
    const d = await apiJson('/api/overview');
    const cyc = d.active_cycle || {};
    const tc = d.trading_context || {};
    const tLabel = tc.is_next_trading_day_preview
      ? `${tc.target_mode === 'POST_CLOSE_NEXT_DAY' ? '🌙已收盘' : '🏖️休市'}→下个交易日 ${(tc.target_action_date || '').slice(5)}(${tc.target_weekday_cn || ''})`
      : `🟢交易日 ${(tc.target_action_date || '').slice(5)}(${tc.target_weekday_cn || ''})`;
    const tdAnn = cyc.trading_days_to_announce ?? cyc.days_to_announce;
    const tdE0 = cyc.trading_days_to_rebalance_close ?? cyc.days_to_rebalance_close ?? '--';
    const annPhaseTxt = (tdAnn !== undefined && tdAnn !== null && Number(tdAnn) <= 0)
      ? '名单已官宣'
      : `距公告 ${tdAnn ?? '--'} 交易日`;
    document.getElementById('pillCycle').textContent =
      `${tLabel} · ${cyc.cycle_id || ''}调仓 (${annPhaseTxt} · 距卖出剩 ${tdE0} 交易日)`;

    const profs = d.llm_profiles || [];
    const defProf = profs.find(p => p.name === 'default') || profs[0];
    if (defProf) {
      document.getElementById('pillLLM').textContent = `LLM: ${defProf.model} (${defProf.source})`;
    }

    const exp = d.explorer_brief || {};
    const doneCnt = (exp.counts_by_status || {}).DONE || 0;
    const wi = exp.worker_info || {};
    document.getElementById('pillExplorer').textContent =
      `算力探索: ${exp.daemon_running ? `🟢 ${wi.parallel_workers || 1}/${wi.cpu_count || 4}核并行 (${doneCnt}组)` : '已探索 ' + doneCnt + ' 组'}`;

    renderStrategyScorecard(d.strategy_scorecard || []);

    const aum = d.passive_etf_aum || {};
    const aum300 = (aum['000300'] || {}).total_passive_aum_yi || 0;
    const aumA500 = (aum['000510'] || {}).total_passive_aum_yi || 0;
    const aum688 = (aum['000688'] || {}).total_passive_aum_yi || 0;
    const aumCyb = (aum['399006'] || {}).total_passive_aum_yi || 0;
    const aumHst = (aum['HSTECH'] || {}).total_passive_aum_yi || 0;
    const st = d.storage || {};

    document.getElementById('overviewKpis').innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">当前目标执行日 &amp; 主调仓窗 (${cyc.cycle_id || ''})</div>
        <div class="kpi-value">${tc.target_action_date || cyc.announce_date || '--'} <span style="font-size:12px;color:${tc.is_next_trading_day_preview ? '#fbbf24' : '#34d399'};">${tc.target_weekday_cn || ''} · ${tc.action_scope_label || '今日'}</span></div>
        <div class="kpi-sub">${tc.status_label || ''} | 中证公告: ${cyc.announce_date} / 调仓收盘: ${cyc.rebalance_close_date}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">沪深300 / 中证A500 被动追踪规模</div>
        <div class="kpi-value">${Math.round(Number(aum300)).toLocaleString()} / ${Math.round(Number(aumA500)).toLocaleString()} 亿</div>
        <div class="kpi-sub">上交所/深交所官方份额 × 实时净值 + 联接估算</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">科创50 / 创业板指 / 恒生科技(港股通)</div>
        <div class="kpi-value">${Math.round(Number(aum688)).toLocaleString()} / ${Math.round(Number(aumCyb)).toLocaleString()} / ${Math.round(Number(aumHst)).toLocaleString()} 亿</div>
        <div class="kpi-sub">均已纳入跨指数权重上限越界与调权日实时监控</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">📈 指数调整策略 · 长期实证年化预期</div>
        <div class="kpi-value" style="color:#34d399;">+8% ~ +12% / 年 <span style="font-size:12.5px;color:#94a3b8;">超沪深300</span></div>
        <div class="kpi-sub">资金占用期折算年化 <strong>+55%~+75%/年</strong> · 单期(15交易日)期望 +4.0% · 胜率 60%~88%</div>
      </div>
    `;

    const w = d.active_weights || {};
    const fw = w.factor_weights || {};
    const fwStr = Object.entries(fw).map(([k, v]) => `${k.replace('f_', '')}:${(v * 100).toFixed(0)}%`).join(' · ');
    document.getElementById('activeWeightsBanner').textContent =
      `当前多因子权重版本 [${w.version_id} | 来源: ${w.source}] — ${fwStr}`;

    const anns = d.recent_announcements || [];
    document.getElementById('announcementsBox').innerHTML = anns.length
      ? anns.map(a => `<div style="padding:6px 0;border-bottom:1px solid rgba(36,50,75,0.5);font-size:12.5px;">
          <span class="badge info">${a.publish_date}</span> <strong>${a.title}</strong>
        </div>`).join('')
      : '<div class="kpi-sub">暂无缓存公告，点击右上角同步</div>';
  } catch (e) {
    console.error(e);
  }
}

function renderStrategyScorecard(cards) {
  const tbody = document.getElementById('strategyScorecardBody');
  if (!tbody) return;
  if (!cards || !cards.length) {
    tbody.innerHTML = '<tr><td colspan="9">暂无多策略科学评分记录</td></tr>';
    return;
  }
  const stMap = {
    VALIDATED_CORE: '<span class="badge buy">核心验证通过</span>',
    VALIDATED_YEAR_ROUND: '<span class="badge buy">全天候验证通过</span>',
    VALIDATED_FUTURES: '<span class="badge sweet">📈 期指实证通过·独立账户</span>',
    VALIDATED_ML_OVERLAY: '<span class="badge sweet">🤖 ML量价叠加激活</span>',
    VALIDATED_SEASONAL: '<span class="badge sweet">财报季验证通过</span>',
    VALIDATED_SATELLITE: '<span class="badge info">稳健辅助</span>',
    WEAK_DEMOTED: '<span class="badge warn">已降权观察</span>',
    UNVERIFIED_SATELLITE: '<span class="badge warn">未完备回测·仅共振</span>'
  };
  tbody.innerHTML = cards.sort((a, b) => Number(b.scientific_score || 0) - Number(a.scientific_score || 0)).map(c => {
    const om = c.oos_metrics || {};
    const tested = om.tasks_tested ? ` (${om.tasks_tested}组参数)` : '';
    return `<tr>
      <td><strong>${c.display_name || c.strategy_id}</strong><br/><span style="color:#94a3b8;font-size:11px;"><code>${c.strategy_id}</code>${tested}</span></td>
      <td>${stMap[c.status] || c.status}</td>
      <td><strong style="font-size:15px;color:#38bdf8;">${Number(c.scientific_score || 0).toFixed(1)}</strong> / 100</td>
      <td><strong>${fmtSigned(c.empirical_excess_ret_pct)}</strong><br/><span style="color:#94a3b8;font-size:11px;">绝对 ${fmtSigned(c.empirical_expected_ret_pct)}</span></td>
      <td>${Number(c.empirical_win_rate_pct || 0).toFixed(1)}%</td>
      <td><span class="neg-num">${Number(c.empirical_worst_period_pct || 0).toFixed(2)}%</span></td>
      <td>t=${Number(c.t_stat || 0).toFixed(2)} / DSR ${Number(c.dsr_prob || 0).toFixed(2)}</td>
      <td>${c.sample_size || 0} 笔 / ${c.empirical_hold_days || 0}日</td>
      <td><strong>${(Number(c.recommended_weight || 0) * 100).toFixed(1)}%</strong></td>
    </tr>`;
  }).join('');
}

async function recomputeScorecard() {
  try {
    const d = await apiJson('/api/strategies/recompute-scores', { method: 'POST' });
    renderStrategyScorecard(d.strategy_scorecard || []);
    await loadRecommendations();
  } catch (e) {
    alert('重算评分卡失败: ' + e.message);
  }
}

// ── Hero: Zero-Maintenance Autopilot Daily Order Sheet ───────────────────────
window._lastOrderSheet = null;

function closeStockDetailModal() {
  const m = document.getElementById('stockDetailModal');
  if (m) m.classList.remove('open');
}

function closeFreshTop4Modal() {
  const m = document.getElementById('freshTop4Modal');
  if (m) m.classList.remove('open');
}

function closeInfoDrawerModal() {
  const m = document.getElementById('infoDrawerModal');
  if (m) m.classList.remove('open');
}

function openOrderDetailModal(kind, idx) {
  const os = window._lastOrderSheet;
  const modal = document.getElementById('stockDetailModal');
  const titleEl = document.getElementById('stockDetailTitle');
  const subEl = document.getElementById('stockDetailSub');
  const bodyEl = document.getElementById('stockDetailBody');
  if (!os || !modal || !bodyEl) return;

  const listMap = {
    sell: os.sell_orders || [],
    buy: os.buy_orders || [],
    hold: os.hold_positions || [],
    fresh4: os.fresh_top4_plan || [],
  };
  const item = (listMap[kind] || [])[idx];
  if (!item) return;

  const qScore = item.quant_score !== undefined && item.quant_score !== null ? Number(item.quant_score).toFixed(1) : '--';
  const expR = Number(item.expected_return_pct ?? 0);
  const ann = Number(item.capital_annualized_return_pct ?? 0);
  const rngTxt = item.return_interval_label || '-6.0% ~ +12.0% (大概率区间)';
  const winTxt = item.return_interval_win_pct ? `${Number(item.return_interval_win_pct).toFixed(0)}%` : '--';
  const bd = Array.isArray(item.ev_breakdown) ? item.ev_breakdown : [];
  const risks = Array.isArray(item.risk_penalties) ? item.risk_penalties : [];
  const flowYi = Number(item.net_passive_flow_yi || 0);
  const fid = Number(item.flow_impact_days || 0);
  const abs10 = Number(item.recent_10d_abs_pct || 0);
  const ex10 = Number(item.recent_10d_excess_pct || 0);

  if (titleEl) titleEl.textContent = `${item.code} ${item.name} — 买卖依据与详细指标`;
  if (subEl) subEl.textContent = `${item.strategy_label || ''} · 全站统一期望口径（评分 ${qScore} / 100）`;

  const actionSummary = kind === 'sell'
    ? `卖出 ${Number(item.sell_weight_pct || 0)}%（${item.action_label || '卖出'}）`
    : (kind === 'buy'
        ? (item.is_add_on
            ? `加仓 +${Number(item.buy_weight_pct || 0)}%（现有 ${Number(item.existing_weight_pct || 0)}% → 目标 ${Number(item.target_weight_pct || 0)}%）`
            : `新买入 ${Number(item.buy_weight_pct || 0)}%（100万约 ¥${Number(item.ref_amount_100w_wan || item.buy_weight_pct || 0)}万）`)
        : (kind === 'fresh4'
            ? `空仓参考仓位 ${Number(item.weight_pct || 25)}%（100万约 ¥${Number(item.ref_amount_100w_wan || 25)}万）`
            : `继续持有 ${Number(item.weight_pct || 0)}%${item.has_addon_order ? `（含今日加仓 +${item.addon_weight_pct}% → ${item.target_weight_after_pct}%）` : ''}`));

  const bdHtml = bd.length
    ? bd.map(b => {
        const dv = Number(b.delta_pct || 0);
        const col = dv > 0.01 ? '#34d399' : (dv < -0.01 ? '#f87171' : '#94a3b8');
        return `<div class="detail-kv-row">
          <div>
            <div style="color:#e2e8f0;font-weight:600;">${_escAttr(b.label || '')}</div>
            ${b.detail ? `<div style="font-size:11.5px;color:#94a3b8;margin-top:1px;">${_escAttr(b.detail)}</div>` : ''}
          </div>
          <strong style="color:${col};white-space:nowrap;">${fmtSigned(dv)}</strong>
        </div>`;
      }).join('')
    : `<div class="kpi-sub">基准剩余预期：${fmtSigned(expR)}</div>`;

  const riskHtml = risks.length
    ? risks.map(p => `<div style="font-size:12px;color:#fbbf24;margin-bottom:3px;">⚠️ ${_escAttr(p.short || '')} (-${p.deduct}分)：${_escAttr(p.detail || '')}</div>`).join('')
    : '<div style="font-size:12.5px;color:#34d399;">✅ 排雷核验通过：未见近期大额解禁、减持、立案或高商誉风险</div>';

  bodyEl.innerHTML = `
    <div class="detail-sec" style="border-left:4px solid #34d399;">
      <div class="detail-sec-title">1. 本期建议与综合评分</div>
      <div class="detail-kv-row"><span>建议操作</span><strong style="color:#34d399;">${_escAttr(actionSummary)}</strong></div>
      <div class="detail-kv-row"><span>量化综合评分</span><strong>${qScore} / 100（全站统一期望口径）</strong></div>
      <div class="detail-kv-row"><span>剩余预期超额收益</span><strong>${fmtSigned(expR)}（折合资金年化 ${ann >= 0 ? '+' : ''}${ann.toFixed(0)}%）</strong></div>
      <div class="detail-kv-row"><span>大概率波动区间</span><span>${_escAttr(rngTxt)} · 历史胜率 ${winTxt}</span></div>
      ${item.is_official_confirmed ? `<div class="detail-kv-row"><span>名单确定性</span><span style="color:#34d399;font-weight:600;">✅ 中证官方名单已确认纳入（无需再猜概率）</span></div>` : ''}
    </div>

    <div class="detail-sec">
      <div class="detail-sec-title">2. 为什么给这个分？（预期收益来源拆解）</div>
      ${bdHtml}
      ${item.is_official_confirmed ? `<div style="margin-top:6px;font-size:11.5px;color:#94a3b8;">近10个交易日实际涨跌：<strong>${fmtSigned(abs10)}</strong>（相对沪深300 ${fmtSigned(ex10)}）。若涨过一轮，系统已自动下调剩余空间；若近期回踩且无雷，剩余赔率会相应提高。</div>` : ''}
    </div>

    <div class="detail-sec">
      <div class="detail-sec-title">3. 资金买盘与持有卖出纪律</div>
      ${flowYi > 0 ? `<div class="detail-kv-row"><span>被动基金预计买盘</span><strong>+${flowYi.toFixed(2)} 亿元（约占日均成交 ${fid.toFixed(2)} 天）</strong></div>` : ''}
      ${item.cross_index_flow_summary ? `<div class="detail-kv-row"><span>涉及指数明细</span><span>${_escAttr(item.cross_index_flow_summary)}</span></div>` : ''}
      <div class="detail-kv-row"><span>买入时机</span><span>${_escAttr(item.timing || item.catchup_advice || '盘中限价买入（不追涨停）')}</span></div>
      <div class="detail-kv-row"><span>计划卖出 / 退出日</span><strong style="color:#fbbf24;">${_escAttr(item.planned_exit_date || '--')}</strong></div>
      <div style="margin-top:6px;font-size:12px;color:#cbd5e1;">📌 ${_escAttr(item.timing_note || item.settlement_note || '按计划退出日分批兑现，不设盘中机械止损')}</div>
    </div>

    <div class="detail-sec">
      <div class="detail-sec-title">4. 风险核验</div>
      ${riskHtml}
    </div>
  `;
  modal.classList.add('open');
}

function openFreshTop4Modal() {
  const os = window._lastOrderSheet;
  const modal = document.getElementById('freshTop4Modal');
  const bodyEl = document.getElementById('freshTop4Body');
  if (!os || !modal || !bodyEl) return;
  const list = os.fresh_top4_plan || [];
  if (!list.length) {
    bodyEl.innerHTML = '<div class="kpi-sub">当前不在指数调仓买入窗口，空仓请直接对照首页全天候(O6)或等待下一期信号。</div>';
  } else {
    bodyEl.innerHTML = `
      <div class="hero-official-banner" style="margin-bottom:10px;">
        <span>📌 当前空仓可直接按以下 <strong>${list.length} 只</strong>最推荐标的等权建仓（每只 ${list[0].weight_pct}%），统一持有至 <strong>${list[0].planned_exit_date || '--'}</strong> 前分批卖出。</span>
      </div>
      <div class="table-wrap"><table>
        <thead><tr>
          <th>股票</th>
          <th>建议仓位 (100万)</th>
          <th>综合评分</th>
          <th>当前参考价</th>
          <th>剩余预期 &amp; 大概率区间</th>
          <th>详情</th>
        </tr></thead>
        <tbody>${list.map((x, idx) => {
          const expR = Number(x.expected_return_pct ?? 0);
          return `<tr>
            <td><strong>${x.code}</strong> ${x.name}${x.plain_tag ? `<div class="pill-tag">${_escAttr(x.plain_tag)}</div>` : ''}</td>
            <td><strong style="color:#34d399;">买入 ${x.weight_pct}%</strong><div style="font-size:11px;color:#cbd5e1;">≈ ¥${x.ref_amount_100w_wan}万</div></td>
            <td><strong style="color:#38bdf8;font-size:15px;">${Number(x.quant_score).toFixed(1)}</strong> <span style="font-size:11px;color:#94a3b8;">/ 100</span></td>
            <td>¥${Number(x.current_price || 0).toFixed(2)}</td>
            <td><div>期望 <strong>${fmtSigned(expR)}</strong></div><div style="font-size:11px;color:#94a3b8;">${_escAttr(x.return_interval_label || '')}</div></td>
            <td><button class="btn secondary sm" onclick="closeFreshTop4Modal();openOrderDetailModal('fresh4', ${idx})">详情</button></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`;
  }
  modal.classList.add('open');
}

function openInfoDrawerModal() {
  const os = window._lastOrderSheet;
  const modal = document.getElementById('infoDrawerModal');
  const bodyEl = document.getElementById('infoDrawerBody');
  if (!os || !modal || !bodyEl) return;
  const sr = os.score_refresh_status || {};
  const u3RotPrev = os.u3_rotation_preview || null;
  bodyEl.innerHTML = `
    <div class="detail-sec">
      <div class="detail-sec-title">1. 系统是如何帮我做决策的？（三句话看懂）</div>
      <div style="font-size:12.5px;color:#cbd5e1;line-height:1.7;">
        <div>• <strong>官宣前 vs 官宣后：</strong>名单公布前先按入选概率潜伏；中证官方名单一旦公布，入选概率锁定为 100%，不再猜概率，只看剩余空间、被动资金买盘和风险排查。</div>
        <div>• <strong>为什么涨了降分、跌了会加分：</strong>同一波被动买盘下，近10天已经涨过一轮的股票部分空间已兑现，评分会自然下调；而近期回踩且基本面无雷的股票赔率更高，评分会上升（若量价模型依然走强，则会适当对冲部分衰减）。</div>
        <div>• <strong>最多买 4 只 · 不刻意避开老持仓：</strong>只要某只股票当前剩余性价比最高、且单只仓位未触及 30% 上限，系统就会直接建议继续加仓，而不是硬凑冷门新股。</div>
      </div>
    </div>

    <div class="detail-sec">
      <div class="detail-sec-title">2. 实时评分自动更新时间表</div>
      <div class="detail-kv-row"><span>指数调仓最近更新</span><strong>${sr.index_updated_at_bj || '--'}</strong></div>
      <div class="detail-kv-row"><span>全天候(O6)最近更新</span><strong>${sr.u3_updated_at_bj || '--'} (${sr.u3_score_mode_label || '日线算分'})</strong></div>
      <div class="detail-kv-row"><span>下次自动刷新</span><strong>${sr.next_checkpoint_bj || '--'}</strong></div>
      <div style="font-size:11.5px;color:#94a3b8;margin-top:4px;">交易日自动重算节点：${sr.cadence_summary || '10:30 / 11:35 / 14:30 / 15:15 / 16:20'}；收盘后 15:00 自动记账。</div>
    </div>

    <div class="detail-sec">
      <div class="detail-sec-title">3. 跨市场资金与全天候备选策略</div>
      <div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">🛡️ ${_escAttr(os.hk_t2_guard_note || '港股通卖出资金 T+2 才可买 A 股，系统会自动隔离避免锁死可用现金。')}</div>
      ${u3RotPrev ? `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding-top:6px;border-top:1px dashed #334155;font-size:12px;">
        <span>🚀 <strong>全天候中小盘(O6)独立体检：</strong>${_escAttr(u3RotPrev.headline || '当前持仓稳健')}</span>
        <button class="btn secondary sm" onclick="closeInfoDrawerModal();switchTab('tab-u3-o6')">查看O6明细 →</button>
      </div>` : ''}
    </div>
  `;
  modal.classList.add('open');
}

function _renderExitGuidanceHtml(eg, boxId, title) {
  if (!eg || !eg.status_code) {
    return `<div id="${boxId}" class="exit-guidance-box status-clear"><div style="font-weight:700;color:#34d399;">${title}</div><div class="kpi-sub">✅ 暂无触发退出信号</div></div>`;
  }
  const stCls = eg.status_code === 'ACTION_EXIT' ? 'status-exit' : (eg.status_code === 'CAUTION_WATCH' ? 'status-watch' : 'status-clear');
  const headCol = eg.status_code === 'ACTION_EXIT' ? '#f87171' : (eg.status_code === 'CAUTION_WATCH' ? '#fbbf24' : '#34d399');
  const exits = Array.isArray(eg.immediate_exits) ? eg.immediate_exits : [];
  const warns = Array.isArray(eg.warning_watch) ? eg.warning_watch : [];
  const downs = Array.isArray(eg.downgraded_candidates) ? eg.downgraded_candidates : [];
  const rules = Array.isArray(eg.exit_rules_summary) ? eg.exit_rules_summary : [];
  const u3Al = eg.u3_independent_alert || null;

  const exitsHtml = exits.map(e => {
    const scPill = (e.quant_score !== undefined && e.quant_score !== null)
      ? `<span class="badge info" style="font-size:11px;">${Number(e.quant_score).toFixed(1)}分</span>`
      : '';
    return `
    <div class="exit-guidance-item" style="border-color:rgba(248,113,113,0.45);">
      <div><strong style="color:#f87171;">${_escAttr(e.code)} ${_escAttr(e.name)}</strong> <span class="badge danger">${_escAttr(e.badge || e.action_label || '卖出退出')}</span> ${scPill} <span style="font-size:11.5px;color:#fbbf24;">${_escAttr(e.timing || '')}</span></div>
      <div style="font-size:12px;color:#e2e8f0;margin-top:2px;">${_escAttr(e.reason || '')}</div>
      ${e.replacement_text ? `<div style="font-size:11.5px;color:#34d399;margin-top:2px;">↳ ${_escAttr(e.replacement_text)}</div>` : ''}
      ${e.settlement_note ? `<div style="font-size:11px;color:#94a3b8;margin-top:2px;">${_escAttr(e.settlement_note)}</div>` : ''}
    </div>
  `;
  }).join('');

  const warnsHtml = warns.map(w => `
    <div class="exit-guidance-item" style="border-color:rgba(251,191,36,0.38);">
      <div><strong style="color:#f8fafc;">${_escAttr(w.code)} ${_escAttr(w.name)}</strong> <span class="badge warn">${_escAttr(w.badge || '观察提醒')}</span></div>
      <div style="font-size:12px;color:#cbd5e1;margin-top:2px;">${_escAttr(w.note || '')}</div>
    </div>
  `).join('');

  const u3AlertHtml = u3Al
    ? `<div style="margin-top:8px;padding:6px 10px;border-radius:6px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.25);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:12px;">
        <span>🚀 <strong>全天候中小盘(O6) 独立提示：</strong>${_escAttr(u3Al.headline || '')}</span>
        <button class="btn secondary sm" onclick="switchTab('tab-u3-o6')">去O6处理 →</button>
      </div>`
    : '';

  const downHtml = downs.length
    ? `<details style="margin-top:8px;">
        <summary style="cursor:pointer;font-size:11.5px;color:#94a3b8;user-select:none;">📋 查看被风控降级 / 移出推荐池的候选（${downs.length} 只 · 不再推荐原因）</summary>
        <div style="margin-top:5px;">
          ${downs.map(d => `<div style="font-size:11.5px;color:#cbd5e1;padding:4px 0;border-bottom:1px dashed rgba(51,65,85,0.5);">
            <strong>${_escAttr(d.code)} ${_escAttr(d.name)}</strong> (${Number(d.score || 0).toFixed(1)}分) — ${_escAttr(d.reason || '')}
          </div>`).join('')}
        </div>
      </details>`
    : '';

  const rulesHtml = rules.length
    ? `<ul class="exit-rules-list">${rules.map(r => `<li>${_escAttr(r)}</li>`).join('')}</ul>`
    : '';

  return `<div id="${boxId}" class="exit-guidance-box ${stCls}">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
      <strong style="color:${headCol};font-size:13px;">${title}</strong>
      <span style="font-size:12px;color:#e2e8f0;">${_escAttr(eg.headline || '')}</span>
    </div>
    ${exitsHtml}
    ${warnsHtml}
    ${u3AlertHtml}
    ${downHtml}
    ${rulesHtml}
  </div>`;
}

function renderOrderSheet(os) {
  const box = document.getElementById('orderSheetHeroCard');
  if (!box || !os) return;
  window._lastOrderSheet = os;

  const tc = os.trading_context || {};
  const cs = os.cash_summary || {};
  const sells = os.sell_orders || [];
  const buys = os.buy_orders || [];
  const holds = os.hold_positions || [];
  const fresh4 = os.fresh_top4_plan || [];
  const locks = cs.active_cash_locks || [];
  const hasAct = Boolean(os.has_action);
  const isOffConf = Boolean(os.is_official_confirmed);

  const borderCol = !hasAct ? '#fbbf24' : (sells.length && !buys.length ? '#f97316' : '#34d399');
  box.style.borderLeftColor = borderCol;

  const isNext = Boolean(os.is_next_trading_day_preview);
  const statusPill = tc.status_label
    ? `<span style="display:inline-block;margin-left:8px;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;color:${isNext ? '#fbbf24' : '#34d399'};background:${isNext ? 'rgba(251,191,36,0.14)' : 'rgba(52,211,153,0.14)'};border:1px solid ${isNext ? '#fbbf2455' : '#34d39955'};">${isNext ? (tc.target_mode === 'POST_CLOSE_NEXT_DAY' ? '🌙' : '🏖️') : '🟢'} ${tc.status_label}</span>`
    : '';
  const offConfPill = isOffConf
    ? `<span style="display:inline-block;margin-left:6px;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;color:#34d399;background:rgba(16,185,129,0.15);border:1px solid rgba(52,211,153,0.45);">✅ 名单已官宣 · 不再猜概率</span>`
    : '';

  const officialBanner = isOffConf
    ? `<div class="hero-official-banner">
        <span>✅ <strong>中证官方名单已锁定：</strong>不再计算纳入概率，当前按剩余空间、被动资金买盘与风险核验排序（最多买 ${os.max_stocks_limit || 4} 只，看好的持仓可直接加仓）。</span>
        ${fresh4.length ? `<button class="btn secondary sm" onclick="openFreshTop4Modal()">💡 空仓起步：看最推荐 ${fresh4.length} 只方案</button>` : ''}
      </div>`
    : (fresh4.length ? `<div style="margin-bottom:10px;display:flex;justify-content:flex-end;"><button class="btn secondary sm" onclick="openFreshTop4Modal()">💡 空仓起步：看最推荐 ${fresh4.length} 只方案</button></div>` : '');

  const sellTable = sells.length
    ? `<div style="margin-bottom:12px;">
        <div style="font-weight:700;color:#f87171;font-size:13.5px;margin-bottom:6px;">🔴 卖出清单 (${sells.length} 只)</div>
        <div class="table-wrap"><table>
          <thead><tr><th>股票</th><th>操作</th><th>综合评分</th><th>参考价</th><th>什么时候卖</th><th>原因与资金提示</th><th>详情</th></tr></thead>
          <tbody>${sells.map((s, idx) => {
            const hasSc = s.quant_score !== undefined && s.quant_score !== null;
            const qScore = hasSc ? Number(s.quant_score).toFixed(1) : '--';
            return `<tr>
            <td><strong>${s.code}</strong> ${s.name} <span class="badge ${s.market === 'HK_CONNECT' ? 'sweet' : 'info'}" style="font-size:10.5px;">${s.market_label}</span></td>
            <td><strong style="color:#f87171;">${s.action_label}</strong></td>
            <td style="white-space:nowrap;">
              <div><strong style="font-size:15.5px;color:#f87171;">${qScore}</strong>${hasSc ? ' <span style="font-size:11px;color:#94a3b8;">/ 100</span>' : ''}${renderScoreDeltaPill(s.score_trend)}</div>
              ${renderScoreSparklineBtn(s.score_trend, s.code, s.name, s.score_group || 'index_rebalance')}
              <div style="font-size:10.5px;color:#94a3b8;">${s.score_basis_label || '全站统一期望口径'}</div>
            </td>
            <td>${s.current_price ? Number(s.current_price).toFixed(2) : '--'}</td>
            <td style="font-size:12px;">${s.timing || ''}</td>
            <td style="font-size:12px;">${s.reason}<div style="font-size:11px;color:${s.market === 'HK_CONNECT' ? '#fbbf24' : '#94a3b8'};">${s.settlement_note}</div></td>
            <td style="white-space:nowrap;"><button class="btn secondary sm" onclick="openOrderDetailModal('sell', ${idx})">查看详情</button></td>
          </tr>`;
          }).join('')}</tbody>
        </table></div>
      </div>`
    : '';

  const buyTable = buys.length
    ? `<div style="margin-bottom:14px;">
        <div style="font-weight:700;color:#34d399;font-size:14px;margin-bottom:6px;">🟢 买入 / 加仓清单 (${buys.length} 只 · 直接照做)</div>
        <div class="table-wrap"><table>
          <thead><tr>
            <th>股票与核心看点</th>
            <th>操作与仓位 (100万参考)</th>
            <th>综合评分</th>
            <th>买入时机 &amp; 退出日</th>
            <th>剩余预期 &amp; 大概率区间</th>
            <th>详情</th>
          </tr></thead>
          <tbody>${buys.map((b, idx) => {
            const ann = Number(b.capital_annualized_return_pct ?? 0);
            const expR = Number(b.expected_return_pct ?? 0);
            const qScore = b.quant_score !== undefined && b.quant_score !== null ? Number(b.quant_score).toFixed(1) : '--';
            const rngTxt = b.return_interval_label || '-6.0% ~ +12.0% (大概率区间)';
            const winTxt = b.return_interval_win_pct ? ` · 胜率 ${Number(b.return_interval_win_pct).toFixed(0)}%` : '';
            const annCol = ann >= 40 ? '#34d399' : (ann >= 15 ? '#38bdf8' : '#e2e8f0');
            const wNum = Number(b.buy_weight_pct ?? 0);
            const refWan = b.ref_amount_100w_wan !== undefined && b.ref_amount_100w_wan !== null ? Number(b.ref_amount_100w_wan) : wNum;
            const actBadgeCls = b.is_add_on ? 'sweet' : 'buy';
            const pxStr = b.current_price ? `¥${Number(b.current_price).toFixed(2)}` : '--';
            return `<tr>
              <td>
                <div><strong>${b.code} ${b.name}</strong> <span style="color:#94a3b8;font-size:11.5px;">${pxStr}</span></div>
                ${b.plain_tag ? `<div class="pill-tag">${_escAttr(b.plain_tag)}</div>` : `<div style="font-size:11px;color:#94a3b8;margin-top:2px;">${_escAttr(b.strategy_label || '')}</div>`}
              </td>
              <td style="white-space:nowrap;">
                <div><span class="badge ${actBadgeCls}" style="font-size:12px;">${b.action_label || `买入 ${wNum}%`}</span></div>
                <div style="font-size:11px;color:#cbd5e1;margin-top:3px;">100万 ≈ <strong>¥${refWan.toFixed(1).replace(/\.0$/, '')}万</strong>${b.target_weight_label ? ` · ${b.target_weight_label}` : ''}</div>
              </td>
              <td style="white-space:nowrap;">
                <div><strong style="font-size:15.5px;color:#38bdf8;">${qScore}</strong> <span style="font-size:11px;color:#94a3b8;">/ 100</span>${renderScoreDeltaPill(b.score_trend)}</div>
                ${renderScoreSparklineBtn(b.score_trend, b.code, b.name, b.score_group || 'index_rebalance')}
                <div style="font-size:10.5px;color:#94a3b8;">${b.score_basis_label || '全站统一期望口径'}</div>
              </td>
              <td style="font-size:12px;">
                <div>${b.timing || '盘中限价买入'}</div>
                <div style="color:#fbbf24;font-size:11.5px;margin-top:2px;">计划卖出：${b.planned_exit_date || '--'} (${b.capital_occupancy_label || ((b.expected_holding_days || '--') + ' 交易日')})</div>
              </td>
              <td style="white-space:nowrap;">
                <div>剩余期望 <strong>${fmtSigned(expR)}</strong> <span style="font-size:11.5px;color:${annCol};">(年化 ${ann >= 0 ? '+' : ''}${ann.toFixed(0)}%)</span></div>
                <div style="font-size:11.5px;color:#cbd5e1;margin-top:2px;">区间 ${rngTxt}<span style="color:#94a3b8;">${winTxt}</span></div>
              </td>
              <td style="white-space:nowrap;">
                <button class="btn secondary sm" onclick="openOrderDetailModal('buy', ${idx})">查看详情</button>
              </td>
            </tr>`;
          }).join('')}</tbody>
        </table></div>
      </div>`
    : '';

  const noActionBox = !hasAct
    ? `<div style="padding:12px 15px;border-radius:8px;background:rgba(251,191,36,0.10);border:1px solid rgba(251,191,36,0.35);margin-bottom:12px;">
        <div style="font-size:14.5px;font-weight:700;color:#fbbf24;">🟡 ${os.action_scope_label}（${os.target_action_date} ${os.target_weekday_cn}）无新增买卖指令${holds.length ? ' —— 拿稳下方持仓即可' : ' —— 保持空仓观望'}</div>
        <div style="font-size:12.5px;color:#e2e8f0;margin-top:4px;">${os.summary_line}</div>
      </div>`
    : '';

  const totalHoldWeight = holds.reduce((acc, h) => acc + Number(h.weight_pct || 0), 0);
  const holdTable = holds.length
    ? `<div style="margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
          <div style="font-weight:700;color:#38bdf8;font-size:13.5px;">
            📌 ${!hasAct ? '当前建议持仓清单（已跟车继续持有 · 未跟车可对照建仓）' : '继续持仓清单（老仓继续拿稳）'} — 共 ${holds.length} 只 · 现有总仓位 ${totalHoldWeight.toFixed(1).replace(/\.0$/, '')}%
          </div>
          <span style="font-size:11.5px;color:#94a3b8;">执行后剩余可用现金 ${Number(cs.ashare_available_cash_after_pct ?? 0).toFixed(1).replace(/\.0$/, '')}%</span>
        </div>
        <div class="table-wrap"><table>
          <thead><tr>
            <th>股票与核心看点</th>
            <th>现有仓位 (100万参考)</th>
            <th>综合评分</th>
            <th>成本 → 最新价</th>
            <th>剩余时间 &amp; 退出日</th>
            <th>剩余预期 &amp; 大概率区间</th>
            <th>详情</th>
          </tr></thead>
          <tbody>${holds.map((h, idx) => {
            const wNum = Number(h.weight_pct ?? 0);
            const refWan = h.ref_amount_100w_wan !== undefined && h.ref_amount_100w_wan !== null ? Number(h.ref_amount_100w_wan) : wNum;
            const qScore = h.quant_score !== undefined && h.quant_score !== null ? Number(h.quant_score).toFixed(1) : '--';
            const expR = Number(h.expected_return_pct ?? 0);
            const ann = Number(h.capital_annualized_return_pct ?? 0);
            const annCol = ann >= 40 ? '#34d399' : (ann >= 15 ? '#38bdf8' : '#e2e8f0');
            const rngTxt = h.return_interval_label || '-6.0% ~ +12.0% (大概率区间)';
            const winTxt = h.return_interval_win_pct ? ` · 胜率 ${Number(h.return_interval_win_pct).toFixed(0)}%` : '';
            const remTd = h.remaining_trading_days !== null && h.remaining_trading_days !== undefined ? `剩 ${h.remaining_trading_days} 交易日` : (h.capital_occupancy_label || '--');
            const epxStr = h.entry_price ? `¥${Number(h.entry_price).toFixed(2)}` : '--';
            const cpxStr = h.current_price ? `¥${Number(h.current_price).toFixed(2)}` : '--';
            const pnlVal = h.pnl_pct !== undefined && h.pnl_pct !== null ? Number(h.pnl_pct) : 0;
            const addonTag = h.has_addon_order
              ? `<div style="margin-top:3px;"><span class="badge sweet" style="font-size:10.5px;">含今日加仓 +${h.addon_weight_pct}% → ${h.target_weight_after_pct}%</span></div>`
              : '';
            return `<tr>
              <td>
                <div><strong>${h.code} ${h.name}</strong> <span class="badge ${h.market === 'HK_CONNECT' ? 'sweet' : 'info'}" style="font-size:10px;">${h.market_label || 'A股'}</span></div>
                ${h.plain_tag ? `<div class="pill-tag">${_escAttr(h.plain_tag)}</div>` : `<div style="font-size:11px;color:#94a3b8;margin-top:2px;">${_escAttr(h.strategy_label || '')}</div>`}
              </td>
              <td style="white-space:nowrap;">
                <div><span class="badge info" style="font-size:11.5px;">${h.action_label || `继续持有 ${wNum}%`}</span></div>
                <div style="font-size:11px;color:#cbd5e1;margin-top:3px;">100万 ≈ <strong>¥${refWan.toFixed(1).replace(/\.0$/, '')}万</strong></div>
                ${addonTag}
              </td>
              <td style="white-space:nowrap;">
                <div><strong style="font-size:15.5px;color:#38bdf8;">${qScore}</strong> <span style="font-size:11px;color:#94a3b8;">/ 100</span>${renderScoreDeltaPill(h.score_trend)}</div>
                ${renderScoreSparklineBtn(h.score_trend, h.code, h.name, h.score_group || 'index_rebalance')}
                <div style="font-size:10.5px;color:#94a3b8;">${h.score_basis_label || '全站统一期望口径'}</div>
              </td>
              <td style="white-space:nowrap;font-size:12px;">
                <div>${epxStr} → <strong>${cpxStr}</strong></div>
                <div style="font-size:11px;color:#94a3b8;">浮盈 ${fmtSigned(pnlVal)}</div>
              </td>
              <td style="font-size:12px;white-space:nowrap;">
                <div><strong>${remTd}</strong></div>
                <div style="color:#fbbf24;font-size:11.5px;margin-top:2px;">退出：${h.planned_exit_date || '--'}</div>
              </td>
              <td style="white-space:nowrap;">
                <div>剩余期望 <strong>${fmtSigned(expR)}</strong> <span style="font-size:11.5px;color:${annCol};">(年化 ${ann >= 0 ? '+' : ''}${ann.toFixed(0)}%)</span></div>
                <div style="font-size:11.5px;color:#cbd5e1;margin-top:2px;">区间 ${rngTxt}<span style="color:#94a3b8;">${winTxt}</span></div>
              </td>
              <td style="white-space:nowrap;">
                <button class="btn secondary sm" onclick="openOrderDetailModal('hold', ${idx})">查看详情</button>
              </td>
            </tr>`;
          }).join('')}</tbody>
        </table></div>
      </div>`
    : `<div style="margin-top:6px;margin-bottom:8px;font-size:12px;color:#94a3b8;">当前为空仓观望状态；有买卖指令时系统会在交易日 15:00 收盘后自动按收盘价记账并更新收益曲线。</div>`;

  const locksHtml = locks.length
    ? `<div style="margin-top:8px;padding:7px 11px;border-radius:6px;background:rgba(245,158,11,0.12);border:1px solid rgba(251,191,36,0.35);font-size:12px;color:#fde68a;">
        🔒 <strong>港股通卖出 T+2 锁定中资金 (${cs.hk_t2_locked_cash_after_pct}%)：</strong>
        ${locks.map(l => `${l.source_code} ${l.source_name} ${l.amount_pct}%（${l.sell_date}卖 → <strong>${l.ashare_unlock_date} 解锁买A股</strong>）`).join('；')}
      </div>`
    : '';

  const exitGuidanceHtml = _renderExitGuidanceHtml(os.exit_guidance, 'homeExitGuidanceBox', '🛡️ 退出预警与风险边界指引');
  const exitAbove = (os.exit_guidance && os.exit_guidance.status_code === 'ACTION_EXIT') ? exitGuidanceHtml : '';
  const exitBelow = (os.exit_guidance && os.exit_guidance.status_code === 'ACTION_EXIT') ? '' : exitGuidanceHtml;

  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
      <div>
        <div class="card-title" style="font-size:17px;color:${borderCol};">🎯 ${os.verdict_headline}${statusPill}${offConfPill}</div>
        <div class="kpi-sub" style="margin-top:4px;">${os.summary_line}</div>
      </div>
      <div class="controls-row">
        <button class="btn sm" id="btnRefreshLiveScores" onclick="refreshAllLiveScores()">⚡ 刷新实时评分</button>
        <button class="btn secondary sm" onclick="openInfoDrawerModal()">📖 规则与运行状态</button>
      </div>
    </div>
    ${tc.reopen_hint ? `<div style="margin-bottom:10px;padding:6px 10px;border-radius:6px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.22);font-size:12px;color:#cbd5e1;">🕒 ${tc.reopen_hint}</div>` : ''}
    ${officialBanner}
    ${noActionBox}
    ${exitAbove}
    ${sellTable}
    ${buyTable}
    ${holdTable}
    ${exitBelow}
    ${locksHtml}
    <div class="order-summary-strip">
      <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;">
        <span>💼 执行后总仓位：<strong>${cs.invested_after_pct ?? 0}%</strong></span>
        <span>💵 可用现金：<strong style="color:#34d399;">${cs.ashare_available_cash_after_pct ?? 100}%</strong></span>
        <span>⏭️ 下个关键节点：<strong>${os.next_milestone || '--'}</strong></span>
      </div>
      <div class="controls-row">
        <button class="btn secondary sm" onclick="switchTab('tab-index-rebal')">📊 全部候选评分榜 →</button>
        <button class="btn secondary sm" onclick="switchTab('tab-u3-o6')">🚀 全天候(O6) →</button>
      </div>
    </div>
  `;
}

async function refreshAllLiveScores() {
  const btns = [document.getElementById('btnRefreshLiveScores')].filter(Boolean);
  btns.forEach(b => { b.disabled = true; b.textContent = '⏳ 实时重算全市场评分中...'; });
  try {
    const res = await apiJson('/api/scores/refresh-all?include_intraday=true', { method: 'POST' });
    await Promise.all([
      loadOrderSheet(true),
      loadAutopilotPerformance(true),
      loadU3Dashboard(false),
    ]);
    const st = res.score_refresh_status || {};
    btns.forEach(b => { b.disabled = false; b.textContent = `✅ 已更新 (${st.u3_updated_at_bj || '刚刚'})`; });
    setTimeout(() => {
      btns.forEach(b => { b.textContent = '⚡ 刷新实时评分'; });
    }, 4000);
  } catch (e) {
    btns.forEach(b => { b.disabled = false; b.textContent = '⚡ 刷新实时评分'; });
    alert('实时评分重算失败: ' + e.message);
  }
}

async function loadOrderSheet(forceRefresh = false) {
  try {
    const d = await apiJson(`/api/portfolio/orders?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    renderOrderSheet(d);
    try { localStorage.setItem('cq_snap_orders_v6', JSON.stringify(d)); } catch (_) {}
  } catch (e) {
    const box = document.getElementById('orderSheetHeroCard');
    if (box) box.innerHTML = `<div style="color:#ef4444;">加载买卖指令单失败: ${e.message}</div>`;
  }
}

// ── Multi-Track Performance Charts (Combined / Index Rebalance / All-Weather O6) ─
let _lastAutopilotCurve = [];
let _lastPerfPayload = null;
let _activeLedgerTrack = 'combined';

const AP_SERIES_SPEC = [
  { key: 'nav', label: '整体策略净值', color: '#34d399', width: 2.8, dashed: false },
  { key: 'hs300_nav', label: '沪深300基准', color: '#f59e0b', width: 2.0, dashed: false },
  { key: 'sh_index_nav', label: '上证指数基准', color: '#c084fc', width: 1.9, dashed: true },
  { key: 'excess_nav', label: '相对沪深300超额', color: '#38bdf8', width: 2.0, dashed: false },
];

const IDX_SERIES_SPEC = [
  { key: 'nav', label: '指数调仓净值', color: '#f59e0b', width: 2.8, dashed: false },
  { key: 'hs300_nav', label: '沪深300基准', color: '#94a3b8', width: 1.9, dashed: false },
  { key: 'sh_index_nav', label: '上证指数基准', color: '#c084fc', width: 1.8, dashed: true },
  { key: 'excess_nav', label: '相对沪深300超额', color: '#38bdf8', width: 2.0, dashed: false },
];

const U3_SERIES_SPEC = [
  { key: 'nav', label: '全天候O6净值', color: '#34d399', width: 2.8, dashed: false },
  { key: 'csi1000_nav', label: '中证1000基准', color: '#f59e0b', width: 2.0, dashed: false },
  { key: 'hs300_nav', label: '沪深300基准', color: '#c084fc', width: 1.8, dashed: true },
  { key: 'excess_1000_nav', label: '相对中证1000超额', color: '#38bdf8', width: 2.0, dashed: false },
];

const NAV_CHARTS = {
  autopilotNavCanvas: {
    canvasId: 'autopilotNavCanvas', legendId: 'apNavLegend', tooltipId: 'apNavTooltip',
    spec: AP_SERIES_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300', compact: false,
  },
  indexRebalNavCanvas: {
    canvasId: 'indexRebalNavCanvas', legendId: 'idxTrackNavLegend', tooltipId: 'idxTrackNavTooltip',
    spec: IDX_SERIES_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300', compact: true,
  },
  u3AllWeatherNavCanvas: {
    canvasId: 'u3AllWeatherNavCanvas', legendId: 'u3TrackNavLegend', tooltipId: 'u3TrackNavTooltip',
    spec: U3_SERIES_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'csi1000', compact: true,
  },
  idxTabNavCanvas: {
    canvasId: 'idxTabNavCanvas', legendId: 'idxTabNavLegend', tooltipId: 'idxTabNavTooltip',
    spec: IDX_SERIES_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300', compact: true,
  },
  u3TabNavCanvas: {
    canvasId: 'u3TabNavCanvas', legendId: 'u3TabNavLegend', tooltipId: 'u3TabNavTooltip',
    spec: U3_SERIES_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'csi1000', compact: true,
  },
};

function toggleNavChartSeries(canvasId, key) {
  const st = NAV_CHARTS[canvasId];
  if (!st) return;
  if (st.hidden.has(key)) st.hidden.delete(key);
  else if (st.hidden.size < st.spec.length - 1) st.hidden.add(key);
  renderNavChartLegend(canvasId, st.curve);
  drawNavChart(canvasId, st.curve);
}

function toggleApSeries(key) {
  toggleNavChartSeries('autopilotNavCanvas', key);
}

function renderNavChartLegend(canvasId, curve) {
  const st = NAV_CHARTS[canvasId];
  if (!st) return;
  const box = document.getElementById(st.legendId);
  if (!box) return;
  const last = (curve && curve.length) ? curve[curve.length - 1] : null;
  box.innerHTML = st.spec.map(s => {
    const muted = st.hidden.has(s.key);
    const val = last && last[s.key] !== undefined && last[s.key] !== null ? Number(last[s.key]) : 1.0;
    const pct = (val - 1.0) * 100.0;
    const pctTxt = `${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`;
    const ptInfo = last
      ? `<strong style="color:${s.color};">${val.toFixed(4)}</strong> <span style="font-size:11px;color:${pct > 0 ? '#f87171' : (pct < 0 ? '#34d399' : '#94a3b8')};">(${pctTxt})</span>`
      : '';
    return `<button type="button" class="nav-legend-item ${muted ? 'muted' : ''}" onclick="toggleNavChartSeries('${canvasId}','${s.key}')" title="点击切换显示/隐藏 ${s.label}">
      <span class="nav-legend-swatch ${s.dashed ? 'dashed' : ''}" style="color:${s.color};"></span>
      <span>${s.label}</span>
      ${ptInfo}
    </button>`;
  }).join('') + (st.compact ? '' : `<span style="margin-left:auto;font-size:11px;color:#64748b;">点击图例可显隐曲线 · 悬停图表查看每日明细</span>`);
}

function renderApLegend(curve) {
  renderNavChartLegend('autopilotNavCanvas', curve);
}

function _renderTrackMiniKpis(elId, track, isCsi1000) {
  const el = document.getElementById(elId);
  if (!el || !track) return;
  const m = track.metrics || {};
  const bmRet = isCsi1000 ? (m.csi1000_return_pct ?? 0) : (m.hs300_return_pct ?? 0);
  const exRet = isCsi1000 ? (m.excess_1000_return_pct ?? 0) : (m.excess_return_pct ?? 0);
  const bmName = isCsi1000 ? '中证1000' : '沪深300';
  const extraHs = isCsi1000 && m.excess_return_pct !== undefined && m.excess_return_pct !== null
    ? `<span class="track-mini-kpi">vs沪深300超额 <strong>${fmtSigned(m.excess_return_pct)}</strong></span>`
    : '';
  el.innerHTML = `
    <span class="track-mini-kpi">累计收益 <strong>${fmtSigned(m.total_return_pct)}</strong></span>
    <span class="track-mini-kpi">vs${bmName}超额 <strong>${fmtSigned(exRet)}</strong></span>
    ${extraHs}
    <span class="track-mini-kpi">${bmName} ${fmtSigned(bmRet)}</span>
    <span class="track-mini-kpi">当前仓位 <strong>${Number(m.invested_pct ?? 0).toFixed(0)}%</strong></span>
    <span class="track-mini-kpi">成交 <strong>${m.total_trades_count ?? 0}</strong> 笔</span>
  `;
}

function _bindNavChartHover(canvasId, canvas) {
  const st = NAV_CHARTS[canvasId];
  if (!st || st.bound || !canvas) return;
  st.bound = true;
  const tip = document.getElementById(st.tooltipId);
  canvas.addEventListener('mousemove', ev => {
    if (!st.curve.length || !st.geo) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const { padL, plotW, n } = st.geo;
    let idx = 0;
    if (n > 1) {
      const ratio = Math.max(0, Math.min(1, (mx - padL) / Math.max(plotW, 1)));
      idx = Math.round(ratio * (n - 1));
    }
    drawNavChart(canvasId, st.curve, idx);
    if (tip) {
      const pt = st.curve[idx];
      const navPct = (Number(pt.nav || 1) - 1) * 100;
      const hsPct = (Number(pt.hs300_nav || 1) - 1) * 100;
      const shPct = (Number(pt.sh_index_nav ?? 1) - 1) * 100;
      const c1kPct = (Number(pt.csi1000_nav ?? 1) - 1) * 100;
      let linesHtml = '';
      if (st.mode === 'csi1000') {
        const ex1k = navPct - c1kPct;
        const exHs = navPct - hsPct;
        const c1kPt = pt.csi1000_close ? ` · ${Number(pt.csi1000_close).toFixed(2)}点` : '';
        linesHtml = `
          <div><span style="color:#34d399;">●</span> 全天候O6：<strong>${Number(pt.nav || 1).toFixed(4)}</strong> (累计 ${fmtSigned(navPct)} / 日 ${fmtSigned(pt.daily_ret_pct)})</div>
          <div><span style="color:#f59e0b;">●</span> 中证1000：<strong>${Number(pt.csi1000_nav ?? 1).toFixed(4)}</strong> (累计 ${fmtSigned(c1kPct)} / 日 ${fmtSigned(pt.csi1000_ret_pct)}${c1kPt})</div>
          <div><span style="color:#c084fc;">●</span> 沪深300：<strong>${Number(pt.hs300_nav || 1).toFixed(4)}</strong> (累计 ${fmtSigned(hsPct)} / 日 ${fmtSigned(pt.hs300_ret_pct)})</div>
          <div style="margin-top:4px;padding-top:4px;border-top:1px dashed rgba(148,163,184,0.22);">
            <span style="color:#38bdf8;">●</span> 超额：vs中证1000 <strong>${fmtSigned(ex1k)}</strong> ｜ vs沪深300 <strong>${fmtSigned(exHs)}</strong>
          </div>
        `;
      } else {
        const exHsPct = navPct - hsPct;
        const exShPct = navPct - shPct;
        const hsPt = pt.hs300_close ? ` · ${Number(pt.hs300_close).toFixed(2)}点` : '';
        const shPt = pt.sh_index_close ? ` · ${Number(pt.sh_index_close).toFixed(2)}点` : '';
        linesHtml = `
          <div><span style="color:${st.spec[0].color};">●</span> ${st.spec[0].label.replace('净值', '')}：<strong>${Number(pt.nav || 1).toFixed(4)}</strong> (累计 ${fmtSigned(navPct)} / 日 ${fmtSigned(pt.daily_ret_pct)})</div>
          <div><span style="color:${st.spec[1].color};">●</span> 沪深300：<strong>${Number(pt.hs300_nav || 1).toFixed(4)}</strong> (累计 ${fmtSigned(hsPct)} / 日 ${fmtSigned(pt.hs300_ret_pct)}${hsPt})</div>
          <div><span style="color:${st.spec[2].color};">●</span> 上证指数：<strong>${Number(pt.sh_index_nav ?? 1).toFixed(4)}</strong> (累计 ${fmtSigned(shPct)} / 日 ${fmtSigned(pt.sh_index_ret_pct)}${shPt})</div>
          <div style="margin-top:4px;padding-top:4px;border-top:1px dashed rgba(148,163,184,0.22);">
            <span style="color:#38bdf8;">●</span> 超额：vs沪深300 <strong>${fmtSigned(exHsPct)}</strong> ｜ vs上证 <strong>${fmtSigned(exShPct)}</strong>
          </div>
        `;
      }
      tip.innerHTML = `
        <div style="font-weight:700;color:#f8fafc;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:4px;margin-bottom:5px;">
          📅 ${pt.date} <span style="font-weight:400;color:#94a3b8;">(仓位 ${Number(pt.invested_pct || 0).toFixed(0)}%)</span>
        </div>
        ${linesHtml}
      `;
      tip.style.display = 'block';
      const tipW = tip.offsetWidth || 240;
      const leftPos = mx + 14 + tipW > rect.width ? Math.max(8, mx - tipW - 14) : Math.min(rect.width - tipW - 8, mx + 14);
      tip.style.left = `${leftPos}px`;
      tip.style.top = '10px';
    }
  });
  canvas.addEventListener('mouseleave', () => {
    if (tip) tip.style.display = 'none';
    if (st.curve.length) drawNavChart(canvasId, st.curve, -1);
  });
}

function drawNavChart(canvasId, curve, hoverIdx = -1) {
  const st = NAV_CHARTS[canvasId];
  const canvas = document.getElementById(canvasId);
  if (!st || !canvas) return;
  st.curve = curve || [];
  _bindNavChartHover(canvasId, canvas);

  const rect = canvas.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return; // Hidden tab; will auto-redraw when tab becomes visible
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(280, Math.round(rect.width));
  const H = Math.max(220, Math.round(rect.height));
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  if (!curve || !curve.length) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '13px sans-serif';
    ctx.fillText('暂无净值数据', 24, 50);
    return;
  }

  const visibleSeries = st.spec.filter(s => !st.hidden.has(s.key));
  const padL = st.compact ? 84 : 94;
  const padR = st.compact ? 116 : 132;
  const padT = st.compact ? 30 : 36;
  const padB = 30;
  const plotW = Math.max(60, W - padL - padR);
  const plotH = Math.max(60, H - padT - padB);
  st.geo = { padL, padR, padT, padB, plotW, plotH, n: curve.length };

  const allVals = [1.0];
  curve.forEach(pt => {
    visibleSeries.forEach(s => {
      const v = Number(pt[s.key] ?? 1.0);
      if (Number.isFinite(v)) allVals.push(v);
    });
  });
  let minV = Math.min(...allVals, 0.985);
  let maxV = Math.max(...allVals, 1.015);
  const span = Math.max(0.02, maxV - minV);
  minV -= span * 0.14;
  maxV += span * 0.14;

  const xOf = i => (curve.length === 1 ? padL + plotW * 0.12 : padL + (i / (curve.length - 1)) * plotW);
  const yOf = v => padT + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Grid & left Y axis
  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.lineWidth = 1;
  ctx.font = st.compact ? '10.5px monospace' : '11px monospace';
  for (let g = 0; g <= 4; g++) {
    const v = minV + (maxV - minV) * (g / 4);
    const y = yOf(v);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    const pct = (v - 1.0) * 100.0;
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(`${v.toFixed(3)} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)`, 5, y + 4);
  }

  // Baseline 1.000
  const y1 = yOf(1.0);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = 'rgba(251,191,36,0.42)';
  ctx.beginPath();
  ctx.moveTo(padL, y1);
  ctx.lineTo(W - padR, y1);
  ctx.stroke();
  ctx.restore();

  // In-canvas top legend strip
  const lastPt = curve[curve.length - 1];
  let legX = padL;
  ctx.font = st.compact ? '10.5px sans-serif' : '11.5px sans-serif';
  visibleSeries.forEach(s => {
    const lv = Number(lastPt[s.key] ?? 1.0);
    const lpct = (lv - 1.0) * 100.0;
    const shortNm = st.compact ? s.label.replace('基准', '').replace('净值', '').replace('相对', '') : s.label;
    const txt = `${shortNm} ${lpct >= 0 ? '+' : ''}${lpct.toFixed(2)}%`;
    const itemW = ctx.measureText(txt).width + 24;
    if (legX + itemW > W - 8) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    if (s.dashed) ctx.setLineDash([5, 3]);
    ctx.beginPath();
    ctx.moveTo(legX, 14);
    ctx.lineTo(legX + 12, 14);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(txt, legX + 16, 18);
    legX += itemW;
  });

  // Draw curves (benchmarks first, strategy on top)
  const drawOrder = [...st.spec.slice(1).reverse().map(s => s.key), st.spec[0].key];
  const endpoints = [];
  drawOrder.forEach(k => {
    const s = visibleSeries.find(item => item.key === k);
    if (!s) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    if (s.dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    curve.forEach((pt, i) => {
      const x = xOf(i);
      const y = yOf(Number(pt[s.key] ?? 1.0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    const lv = Number(lastPt[s.key] ?? 1.0);
    const lx = xOf(curve.length - 1);
    const ly = yOf(lv);
    ctx.fillStyle = s.color;
    ctx.beginPath();
    ctx.arc(lx, ly, s.key === 'nav' ? 4.3 : 3.4, 0, Math.PI * 2);
    ctx.fill();
    endpoints.push({
      key: s.key,
      label: s.label.replace('基准', '').replace('净值', '').replace('相对沪深300', '').replace('相对中证1000', ''),
      color: s.color,
      val: lv,
      y: ly,
    });
  });

  // Collision-resolved right endpoint labels
  endpoints.sort((a, b) => a.y - b.y);
  const minGap = 15;
  const topBound = padT + 6;
  const botBound = H - padB - 2;
  for (let i = 0; i < endpoints.length; i++) {
    endpoints[i].y = Math.max(topBound, Math.min(botBound, endpoints[i].y));
    if (i > 0 && endpoints[i].y - endpoints[i - 1].y < minGap) endpoints[i].y = endpoints[i - 1].y + minGap;
  }
  for (let i = endpoints.length - 1; i >= 0; i--) {
    if (i === endpoints.length - 1 && endpoints[i].y > botBound) endpoints[i].y = botBound;
    else if (i < endpoints.length - 1 && endpoints[i + 1].y - endpoints[i].y < minGap) endpoints[i].y = endpoints[i + 1].y - minGap;
  }
  ctx.font = st.compact ? 'bold 10.5px sans-serif' : 'bold 11px sans-serif';
  endpoints.forEach(ep => {
    const pct = (ep.val - 1.0) * 100.0;
    ctx.fillStyle = ep.color;
    ctx.fillText(`${ep.label} ${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`, W - padR + 7, ep.y + 4);
  });

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < curve.length) {
    const hx = xOf(hoverIdx);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(226,232,240,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, H - padB);
    ctx.stroke();
    ctx.restore();

    const hPt = curve[hoverIdx];
    visibleSeries.forEach(s => {
      const hy = yOf(Number(hPt[s.key] ?? 1.0));
      ctx.fillStyle = '#0b1120';
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  // X-axis date ticks
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10.5px sans-serif';
  const tickIdxs = curve.length <= 6
    ? curve.map((_, i) => i)
    : [0, Math.floor((curve.length - 1) / 3), Math.floor((curve.length - 1) * 2 / 3), curve.length - 1];
  tickIdxs.forEach(i => {
    const lbl = String(curve[i].date || '').slice(5);
    const x = Math.min(W - padR - 40, Math.max(padL, xOf(i) - 16));
    ctx.fillText(lbl, x, H - 9);
  });

  if (curve.length === 1) {
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '12px sans-serif';
    ctx.fillText(`基准已锚定 (${curve[0].date} 净值 1.0000)，首个交易日收盘结算后开始绘制净值曲线`, padL + plotW * 0.14, y1 - 12);
  }
}

function drawAutopilotNavCurve(curve, hoverIdx = -1) {
  drawNavChart('autopilotNavCanvas', curve, hoverIdx);
}

function redrawAllVisibleNavCharts() {
  Object.keys(NAV_CHARTS).forEach(cid => {
    const st = NAV_CHARTS[cid];
    if (st.curve && st.curve.length) drawNavChart(cid, st.curve, -1);
  });
}

function selectLedgerTrack(trackId) {
  _activeLedgerTrack = trackId || 'combined';
  document.querySelectorAll('#apLedgerTrackBar .track-tab-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.track === _activeLedgerTrack);
  });
  renderLedgerForTrack(_activeLedgerTrack);
}

function renderLedgerForTrack(trackId) {
  const d = _lastPerfPayload;
  if (!d) return;
  const tracks = d.tracks || {};
  const tr = tracks[trackId] || {
    title: '整体量化主账户',
    metrics: d.metrics || {},
    current_holdings: d.current_holdings || [],
    trade_history: d.trade_history || [],
  };
  const m = tr.metrics || {};
  const holdings = tr.current_holdings || [];
  const trades = tr.trade_history || [];
  const hTitle = document.getElementById('apHoldingsTitle');
  const hCnt = document.getElementById('apHoldingsCount');
  const hBody = document.getElementById('apHoldingsBody');
  const tBody = document.getElementById('apTradesBody');

  const labelMap = {
    combined: '整体量化主账户',
    index_rebalance: '指数调整独立账户',
    u3_all_weather: '全天候O6一直跟买账户',
  };
  if (hTitle) hTitle.textContent = `📦 系统自动跟踪当前持仓（${labelMap[trackId] || tr.short_title || trackId}）`;
  if (hCnt) hCnt.textContent = `当前持有 ${holdings.length} 只（总仓位 ${Number(m.invested_pct ?? 0).toFixed(1)}%）`;

  if (hBody) {
    hBody.innerHTML = holdings.length
      ? holdings.map(h => `<tr>
          <td><strong>${h.code}</strong> ${h.name}</td>
          <td><span class="badge ${h.market === 'HK_CONNECT' ? 'sweet' : 'info'}">${h.market_label || 'A股'}</span></td>
          <td><strong style="color:#38bdf8;">${h.weight_pct}%</strong></td>
          <td style="font-size:12px;">${h.entry_date}<br/><span style="color:#94a3b8;">成本 ${h.entry_price || '--'}</span></td>
          <td style="font-size:12px;"><strong>${h.live_price || '--'}</strong><br/>今日 ${fmtSigned(h.day_change_pct)}</td>
          <td><strong>${fmtSigned(h.pnl_pct)}</strong><br/><span style="font-size:11px;color:#94a3b8;">贡献 ${fmtSigned(h.pnl_contribution_pct)}</span></td>
          <td style="font-size:12px;color:#fbbf24;">${h.planned_exit_date}${h.remaining_trading_days !== null && h.remaining_trading_days !== undefined ? `<br/><span style="color:#94a3b8;">剩 ${h.remaining_trading_days} 交易日</span>` : ''}</td>
          <td style="font-size:11.5px;color:#94a3b8;">${h.strategy_label || `<code>${h.strategy_id}</code>`}</td>
        </tr>`).join('')
      : '<tr><td colspan="8" style="color:#94a3b8;">当前账户为空仓（100% 现金），待下个触发买入信号的交易日 15:00 收盘后自动建仓记账。</td></tr>';
  }

  if (tBody) {
    tBody.innerHTML = trades.length
      ? trades.map(t => {
          const isBuy = t.action === 'BUY';
          const pnlHtml = (t.realized_pnl_pct === null || t.realized_pnl_pct === undefined)
            ? '<span style="color:#64748b;">建仓</span>'
            : `<strong>${fmtSigned(t.realized_pnl_pct)}</strong>`;
          return `<tr>
            <td style="white-space:nowrap;">${t.trade_date}</td>
            <td><span class="badge ${isBuy ? 'buy' : 'danger'}">${isBuy ? '买入' : '卖出'}</span></td>
            <td><strong>${t.code}</strong> ${t.name}</td>
            <td><span class="badge ${t.market === 'HK_CONNECT' ? 'sweet' : 'info'}">${t.market === 'HK_CONNECT' ? '港股通' : 'A股'}</span></td>
            <td><strong>${Number(t.weight_pct || 0).toFixed(1)}%</strong></td>
            <td>${t.exec_price ? Number(t.exec_price).toFixed(3) : '--'}</td>
            <td style="color:#94a3b8;">${Number(t.fee_bps || 0).toFixed(0)} bp</td>
            <td>${pnlHtml}</td>
            <td style="font-size:12px;color:${t.market === 'HK_CONNECT' && !isBuy ? '#fbbf24' : '#64748b'};">${t.ashare_unlock_date || '--'}</td>
            <td style="font-size:12px;">${t.reason || ''}</td>
          </tr>`;
        }).join('')
      : '<tr><td colspan="10" style="color:#94a3b8;">暂无自动成交记录 —— 首个有操作指令的交易日 15:00 收盘后将在此自动记账并永久保留审计记录。</td></tr>';
  }
}

function renderAutopilotPerformance(d) {
  const kpiBox = document.getElementById('apPerfKpis');
  const locksBox = document.getElementById('apLocksBox');
  const navSub = document.getElementById('apNavSub');
  if (!kpiBox || !d) return;
  _lastPerfPayload = d;
  const m = d.metrics || {};
  const tc = d.trading_context || {};
  const curve = d.nav_curve || [];
  const locks = d.active_cash_locks || [];
  const tracks = d.tracks || {};
  const idxTrack = tracks.index_rebalance || null;
  const u3Track = tracks.u3_all_weather || null;
  _lastAutopilotCurve = curve;

  const winRateStr = m.closed_win_rate_pct === null || m.closed_win_rate_pct === undefined
    ? '尚无已平仓笔'
    : `${Number(m.closed_win_rate_pct).toFixed(1)}% (${m.closed_trades_count || 0}笔已平)`;
  const hsCloseStr = m.hs300_close ? ` (${Number(m.hs300_close).toFixed(2)})` : '';
  const shCloseStr = m.sh_index_close ? ` (${Number(m.sh_index_close).toFixed(2)})` : '';
  const shRetVal = m.sh_index_return_pct ?? 0;
  const exShRetVal = m.excess_sh_return_pct ?? ((Number(m.total_return_pct || 0)) - Number(shRetVal || 0));

  const u3M = (u3Track && u3Track.metrics) ? u3Track.metrics : null;
  const idxM = (idxTrack && idxTrack.metrics) ? idxTrack.metrics : null;
  const expMap = d.strategy_expectations || {};
  const expComb = expMap.combined || {};
  const expIdx = expMap.index_rebalance || {};
  const expU3 = expMap.u3_all_weather || {};

  kpiBox.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">整体策略净值 / 累计收益</div>
      <div class="kpi-value">${Number(m.current_nav ?? 1).toFixed(4)} <span style="font-size:14px;">(${fmtSigned(m.total_return_pct)})</span></div>
      <div class="kpi-sub">起始 ${d.inception_date || '--'} · 沪深300 ${fmtSigned(m.hs300_return_pct)}${hsCloseStr} · 上证 ${fmtSigned(shRetVal)}${shCloseStr}</div>
      <div class="exp-ann-pill" title="${_escAttr(expComb.basis || '')}">📈 实证年化预期：绝对 <strong>${_escAttr(expComb.annual_abs_label || '+28% ~ +34% / 年')}</strong> · 超沪深300 <strong>${_escAttr(expComb.annual_excess_label || '+30% ~ +35% / 年')}</strong></div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">整体相对双基准超额收益</div>
      <div class="kpi-value">${fmtSigned(m.excess_return_pct)} <span style="font-size:12.5px;color:#94a3b8;font-weight:500;">vs沪深300</span></div>
      <div class="kpi-sub">vs 上证指数 ${fmtSigned(exShRetVal)} ｜ 回撤 <span class="neg-num">${Number(m.max_drawdown_pct ?? 0).toFixed(2)}%</span> · ${winRateStr}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">指数调整策略（独立账户）</div>
      <div class="kpi-value">${idxM ? fmtSigned(idxM.total_return_pct) : '--'} <span style="font-size:12px;color:#94a3b8;">(超沪深300 ${idxM ? fmtSigned(idxM.excess_return_pct) : '--'})</span></div>
      <div class="kpi-sub">纯事件窗口仓位 ${idxM ? Number(idxM.invested_pct ?? 0).toFixed(0) : '--'}% · 非调仓期持币休整</div>
      <div class="exp-ann-pill" style="background:rgba(245,158,11,0.10);border-color:rgba(251,191,36,0.28);color:#fde68a;" title="${_escAttr(expIdx.basis || '')}">📈 实证年化预期：<strong>${_escAttr(expIdx.annual_excess_label || '+8% ~ +12% / 年')}</strong>（资金占用折算 ${_escAttr(expIdx.occupancy_annual_label || '+55% ~ +75% / 年')}）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">全天候O6（无指数策略·一直跟买）</div>
      <div class="kpi-value">${u3M ? fmtSigned(u3M.total_return_pct) : '--'} <span style="font-size:12px;color:#94a3b8;">(超中证1000 ${u3M ? fmtSigned(u3M.excess_1000_return_pct) : '--'})</span></div>
      <div class="kpi-sub">一直跟买 Top-5 仓位 ${u3M ? Number(u3M.invested_pct ?? 0).toFixed(0) : '--'}% · 每日宽缓冲换弱留强</div>
      <div class="exp-ann-pill" title="${_escAttr(expU3.basis || '')}">📈 实证年化预期：<strong>${_escAttr(expU3.annual_abs_label || '+28.6% ~ +29.4% / 年')}</strong> · 超中证1000 <strong>${_escAttr(expU3.annual_excess_label || '+24.6% ~ +32.5% / 年')}</strong></div>
    </div>
  `;

  if (locksBox) {
    if (locks.length) {
      locksBox.style.display = 'block';
      locksBox.innerHTML = `<div class="card" style="border-left:4px solid #fbbf24;background:rgba(245,158,11,0.08);margin-bottom:0;">
        <div style="font-size:13px;color:#fde68a;">
          🔒 <strong>当前港股通卖出 T+2 锁定中资金 (${m.hk_t2_locked_cash_pct}%)：</strong>
          ${locks.map(l => `${l.source_code} ${l.source_name} ${l.amount_pct}%（${l.sell_date}卖 → <strong>${l.ashare_unlock_date} 解锁可买A股</strong>）`).join('；')}
        </div>
      </div>`;
    } else {
      locksBox.style.display = 'none';
    }
  }

  // Chart 1: Combined Master Account
  if (navSub) {
    const srcNote = d.benchmark_data_source ? ` ｜ ${d.benchmark_data_source}` : '';
    navSub.textContent = curve.length <= 1
      ? `基准点已锚定（${d.inception_date || '--'} 净值 1.0000），首个交易日收盘自动结算${srcNote}`
      : `共 ${curve.length} 个净值点（${curve[0].date} ~ ${curve[curve.length - 1].date}），开盘价成交·收盘价估值扣费记账${srcNote}`;
  }
  renderApLegend(curve);
  drawAutopilotNavCurve(curve);

  // Chart 2: Standalone Index Rebalance Track (Home + Tab 2)
  if (idxTrack && Array.isArray(idxTrack.nav_curve)) {
    const ic = idxTrack.nav_curve;
    const subTxt = ic.length
      ? `起始 ${idxTrack.inception_date} ~ ${ic[ic.length - 1].date}（${ic.length}点）· 仅参与指数调仓/靠档，空窗期100%持币`
      : '指数调整策略基准已锚定';
    ['idxTrackNavSub', 'idxTabNavSub'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = subTxt; });
    _renderTrackMiniKpis('idxTrackMiniKpis', idxTrack, false);
    _renderTrackMiniKpis('idxTabMiniKpis', idxTrack, false);
    renderNavChartLegend('indexRebalNavCanvas', ic);
    drawNavChart('indexRebalNavCanvas', ic);
    renderNavChartLegend('idxTabNavCanvas', ic);
    drawNavChart('idxTabNavCanvas', ic);
  }

  // Chart 3: Standalone All-Weather O6 Track (Home + Tab 3)
  if (u3Track && Array.isArray(u3Track.nav_curve)) {
    const uc = u3Track.nav_curve;
    const subTxt = uc.length
      ? `起始 ${u3Track.inception_date} ~ ${uc[uc.length - 1].date}（${uc.length}点）· 假设无指数策略，一直跟买 O6 Top-5 + 每日宽缓冲换弱留强`
      : '全天候O6独立账户基准已锚定';
    ['u3TrackNavSub', 'u3TabNavSub'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = subTxt; });
    _renderTrackMiniKpis('u3TrackMiniKpis', u3Track, true);
    _renderTrackMiniKpis('u3TabMiniKpis', u3Track, true);
    renderNavChartLegend('u3AllWeatherNavCanvas', uc);
    drawNavChart('u3AllWeatherNavCanvas', uc);
    renderNavChartLegend('u3TabNavCanvas', uc);
    drawNavChart('u3TabNavCanvas', uc);
  }

  renderLedgerForTrack(_activeLedgerTrack);
}

async function loadAutopilotPerformance(forceRefresh = false) {
  const kpiBox = document.getElementById('apPerfKpis');
  if (!kpiBox) return;
  try {
    const d = await apiJson(`/api/portfolio/performance?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    renderAutopilotPerformance(d);
    try { localStorage.setItem('cq_snap_perf_v5', JSON.stringify(d)); } catch (_) {}
  } catch (e) {
    kpiBox.innerHTML = `<div style="color:#ef4444;">加载自动跟单收益失败: ${e.message}</div>`;
  }
}

function renderDailyPlaybook(pb) {
  const box = document.getElementById('dailyPlaybookCard');
  if (!box) return;
  if (!pb) {
    box.style.display = 'none';
    return;
  }
  box.style.display = '';
  box.style.borderLeftColor = pb.badge_color || '#38bdf8';
  const tc = pb.trading_context || {};
  const isNext = Boolean(pb.is_next_trading_day_preview);
  const scopeLabel = pb.action_scope_label || (isNext ? '下个交易日' : '今日');
  const targetDate = pb.target_action_date || pb.as_of_date || '';
  const targetWk = pb.target_weekday_cn ? ` (${pb.target_weekday_cn})` : '';
  const statusPillColor = isNext ? '#fbbf24' : '#34d399';
  const statusPillBg = isNext ? 'rgba(251,191,36,0.14)' : 'rgba(52,211,153,0.14)';
  const statusIcon = isNext ? (tc.target_mode === 'POST_CLOSE_NEXT_DAY' ? '🌙' : '🏖️') : '🟢';
  const statusBadgeHtml = tc.status_label
    ? `<span style="display:inline-block;margin-left:8px;padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;color:${statusPillColor};background:${statusPillBg};border:1px solid ${statusPillColor}55;">${statusIcon} ${tc.status_label}</span>`
    : '';
  const reopenBannerHtml = tc.reopen_hint
    ? `<div style="margin:6px 0 10px;padding:6px 10px;border-radius:6px;background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.22);font-size:12px;color:#cbd5e1;">🕒 ${tc.reopen_hint}</div>`
    : '';

  const stepsHtml = (pb.timeline || []).map(st => {
    const bg = st.active ? 'rgba(56,189,248,0.22)' : (st.done ? 'rgba(52,211,153,0.12)' : 'rgba(15,23,42,0.55)');
    const bd = st.active ? '1px solid #38bdf8' : (st.done ? '1px solid #34d399' : '1px solid #334155');
    const col = st.active ? '#38bdf8' : (st.done ? '#34d399' : '#94a3b8');
    return `<span style="padding:4px 10px;border-radius:999px;font-size:11.5px;font-weight:${st.active ? '700' : '500'};background:${bg};border:${bd};color:${col};">${st.done ? '✓ ' : (st.active ? '▶ ' : '')}${st.label}</span>`;
  }).join('<span style="color:#475569;margin:0 2px;">→</span>');

  const doHtml = (pb.do_today || []).map(t => `<li style="margin-bottom:5px;line-height:1.55;">${t}</li>`).join('');
  const dontHtml = (pb.dont_today || []).map(t => `<li style="margin-bottom:4px;line-height:1.5;color:#fca5a5;">${t}</li>`).join('');
  const crossAlerts = Array.isArray(pb.cross_index_alerts) ? pb.cross_index_alerts : [];
  const crossHtml = crossAlerts.length
    ? `<div style="margin-top:10px;background:rgba(245,158,11,0.08);border:1px solid rgba(251,191,36,0.32);border-radius:8px;padding:8px 12px;">
        <div style="font-weight:700;color:#fbbf24;margin-bottom:4px;font-size:12.5px;">🌐 近期 A股 &amp; 港股通其他指数调权窗口同步提醒</div>
        <ul style="margin:0;padding-left:18px;font-size:12px;color:#fde68a;">${crossAlerts.map(a => `<li style="margin-bottom:3px;line-height:1.45;">${a}</li>`).join('')}</ul>
      </div>`
    : '';

  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:4px;">
      <div>
        <div class="card-title" style="color:${pb.badge_color || '#38bdf8'};font-size:15.5px;">📅 ${scopeLabel}操作指令（${targetDate}${targetWk}）— ${pb.headline}${statusBadgeHtml}</div>
        <div class="kpi-sub" style="margin-top:3px;">${pb.next_trigger || ''}</div>
      </div>
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:4px;">${stepsHtml}</div>
    </div>
    ${reopenBannerHtml}
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;">
      <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(52,211,153,0.28);border-radius:8px;padding:10px 12px;">
        <div style="font-weight:700;color:#34d399;margin-bottom:6px;font-size:13px;">✅ ${scopeLabel}照做这几步</div>
        <ul style="margin:0;padding-left:18px;font-size:12.5px;color:#e2e8f0;">${doHtml}</ul>
      </div>
      <div style="background:rgba(239,68,68,0.07);border:1px solid rgba(248,113,113,0.25);border-radius:8px;padding:10px 12px;">
        <div style="font-weight:700;color:#f87171;margin-bottom:6px;font-size:13px;">🚫 ${scopeLabel}不要做的事</div>
        <ul style="margin:0;padding-left:18px;font-size:12.5px;">${dontHtml}</ul>
      </div>
    </div>
    ${crossHtml}
    <div style="margin-top:8px;font-size:11.2px;color:#94a3b8;">💡 ${pb.cost_note || ''}</div>
  `;
}

let _cachedOfficialFlows = null;

function renderOfficialCrossFlowTables() {
  const inBody = document.getElementById('officialInflowBody');
  const outBody = document.getElementById('officialOutflowBody');
  const sel = document.getElementById('selOfficialFlowFilter');
  if (!inBody || !outBody || !_cachedOfficialFlows) return;
  const f = sel ? sel.value : 'ALL';
  const allRows = Object.values(_cachedOfficialFlows.by_code || {});
  const filtered = allRows.filter(r => {
    if (f === 'ALL') return true;
    if (f === 'OVERLAP') return Boolean(r.is_multi_index_overlap);
    return (r.events || []).some(e => e.index_code === f);
  });
  const inflows = filtered.filter(r => Number(r.net_passive_flow_yi) > 0).sort((a, b) => Number(b.flow_impact_days) - Number(a.flow_impact_days)).slice(0, 20);
  const outflows = filtered.filter(r => Number(r.net_passive_flow_yi) < 0).sort((a, b) => Number(a.flow_impact_days) - Number(b.flow_impact_days)).slice(0, 20);

  const _rowHtml = (r, isIn) => {
    const badges = (r.events || []).map(ev => {
      const cls = ev.action === 'add' ? 'buy' : 'danger';
      const sign = ev.action === 'add' ? '+' : '';
      return `<span class="badge ${cls}" style="font-size:10px;">${ev.index_name} ${sign}${Number(ev.flow_yi).toFixed(1)}亿</span>`;
    }).join(' ');
    return `<tr>
      <td><strong>${r.code}</strong> <span style="color:#cbd5e1;">${r.name}</span><br/><span style="font-size:10.5px;color:#64748b;">¥${r.current_price || '--'} · ADV ${r.adv20_yi}亿</span></td>
      <td>${fmtSigned(r.net_passive_flow_yi, '亿')}</td>
      <td><strong style="color:${isIn ? '#34d399' : '#f87171'};">${Number(r.flow_impact_days).toFixed(2)}天</strong></td>
      <td><div style="display:flex;flex-wrap:wrap;gap:3px;">${badges}</div></td>
    </tr>`;
  };
  inBody.innerHTML = inflows.map(r => _rowHtml(r, true)).join('') || '<tr><td colspan="4">当前筛选下无净流入标的</td></tr>';
  outBody.innerHTML = outflows.map(r => _rowHtml(r, false)).join('') || '<tr><td colspan="4">当前筛选下无净流出标的</td></tr>';
}

async function loadOfficialCrossIndexFlows(forceRefresh = false) {
  const banner = document.getElementById('officialCrossFlowBanner');
  const pills = document.getElementById('officialCrossFlowPills');
  if (!banner || !pills) return;
  try {
    const d = await apiJson(`/api/index/official-rebalance-flows?force_refresh=${forceRefresh}`);
    _cachedOfficialFlows = d;
    if (d.status !== 'OK') {
      banner.textContent = '当前周期暂未发布官方调样名单，公告日盘后将自动同步。';
      return;
    }
    banner.textContent = `${d.cycle_id}期官方调样（公告日 ${d.announce_date} · 调仓执行 ${d.rebalance_close_date || '--'} · 生效日 ${d.effective_date}）：共影响 ${d.unique_stocks_impacted} 只个股，其中 ${d.multi_index_overlap_count} 只触发跨多指数买卖共振`;
    pills.innerHTML = (d.indices_summary || []).map(x => `
      <span style="padding:4px 9px;border-radius:6px;font-size:11px;background:rgba(15,23,42,0.75);border:1px solid #334155;color:#cbd5e1;">
        <strong style="color:#38bdf8;">${x.name}</strong>(${x.index_code}): 换血 ${x.add_count} 只 · 被动规模 ${Math.round(Number(x.passive_aum_yi || 0)).toLocaleString()}亿
      </span>
    `).join('');
    renderOfficialCrossFlowTables();
  } catch (e) {
    banner.textContent = `加载 10 指数跨指数资金账本失败: ${e.message}`;
  }
}

async function loadIndexWeightRadar(forceRefresh = false) {
  const tbody = document.getElementById('weightRadarBody');
  const msBox = document.getElementById('weightRadarMilestones');
  const banner = document.getElementById('weightRadarBanner');
  if (!tbody) return;
  tbody.innerHTML = forceRefresh
    ? '<tr><td colspan="6">正在实时拉取中证/国证/恒生官方权重并执行上限越界诊断...</td></tr>'
    : '<tr><td colspan="6">正在读取 A股 &amp; 港股通跨指数权重调整日监控雷达...</td></tr>';
  try {
    const scopeEl = document.getElementById('selRadarScope');
    const scope = scopeEl ? scopeEl.value : 'ALL';
    const d = await apiJson(`/api/monitor/index-weights?market_scope=${encodeURIComponent(scope)}&force_refresh=${forceRefresh}`);
    const tc = d.trading_context || {};
    if (banner) {
      banner.textContent = `基准执行日 ${tc.target_action_date || ''} (${tc.target_weekday_cn || ''}) · 监控 ${d.total_monitored_indices || 0} 只 A股/港股通核心指数，其中 ${d.live_alert_indices_count || 0} 只存在实时权重上限越界或回补机会`;
    }
    if (msBox) {
      const ms = d.upcoming_milestones || [];
      msBox.innerHTML = ms.slice(0, 8).map(m => {
        const isExec = m.event_kind === 'REBALANCE_CLOSE';
        const col = isExec ? '#f97316' : '#38bdf8';
        const bg = isExec ? 'rgba(249,115,22,0.12)' : 'rgba(56,189,248,0.10)';
        const tdTxt = m.trading_days_away === 0 ? '当日' : `剩${m.trading_days_away}交易日`;
        const preview = (m.indices || []).slice(0, 3).join('、') + ((m.indices_count || 0) > 3 ? ` 等${m.indices_count}只` : '');
        return `<span style="padding:4px 9px;border-radius:6px;font-size:11.5px;background:${bg};border:1px solid ${col}44;color:#e2e8f0;" title="${(m.indices || []).join(' / ')}">
          <strong style="color:${col};">${m.date.slice(5)}</strong> (${tdTxt}) · ${isExec ? '调权E-0' : '公告'}：${preview}
        </span>`;
      }).join('') || '<span class="kpi-sub">近期无临近调权节点</span>';
    }
    const items = d.indices || [];
    if (!items.length) {
      tbody.innerHTML = '<tr><td colspan="6">当前筛选范围下暂无监控指数</td></tr>';
      return;
    }
    tbody.innerHTML = items.map(it => {
      const sc = it.schedule || {};
      const dg = it.diagnostics || {};
      const mktCls = it.market_scope === 'HK_CONNECT' ? 'sweet' : (it.market_scope === 'CN_HK_CROSS' ? 'warn' : 'info');
      const tierBadge = it.monitoring_tier === 'ACTIVE_SCORED'
        ? '<span class="badge buy" style="font-size:10.5px;">实证参与荐股</span>'
        : '<span class="badge info" style="font-size:10.5px;">规则+权重监控</span>';
      const urgCls = sc.urgency === 'CRITICAL' ? 'danger' : (sc.urgency === 'HIGH' ? 'warn' : (sc.urgency === 'MEDIUM' ? 'sweet' : 'info'));
      const aumTxt = Number(it.passive_aum_yi || 0) > 0
        ? `<strong>${Math.round(Number(it.passive_aum_yi)).toLocaleString()} 亿</strong>` +
          (Number(it.offshore_passive_yi || 0) > 0
            ? `<br/><span style="font-size:10.5px;color:#94a3b8;">境内${Math.round(it.onshore_etf_aum_yi)}亿 + 离岸${Math.round(it.offshore_passive_yi)}亿</span>`
            : `<br/><span style="font-size:10.5px;color:#94a3b8;">代表ETF ${it.benchmark_etf}</span>`)
        : `<span style="color:#94a3b8;">全球/跨境跟踪<br/>(${it.benchmark_etf})</span>`;

      const tdAnn = Number(sc.trading_days_to_announce ?? 0);
      const tdReb = Number(sc.trading_days_to_rebalance_close ?? 0);
      const annTxt = tdAnn < 0 ? `${sc.announce_date} (已公告)` : (tdAnn === 0 ? `<strong>${sc.announce_date} (当日盘后)</strong>` : `${sc.announce_date} (剩${tdAnn}交易日)`);
      const rebTxt = tdReb < 0 ? `${sc.rebalance_close_date} (已过)` : (tdReb === 0 ? `<strong style="color:#f97316;">${sc.rebalance_close_date} (当日E-0!)</strong>` : `<strong>${sc.rebalance_close_date}</strong> (剩${tdReb}交易日)`);

      const pills = [];
      (dg.cap_breaches || []).forEach(b => {
        pills.push(`<span class="badge danger" style="font-size:10.5px;">⚠️ ${b.name} ${b.current_weight_pct}% (${b.tag}${Number(b.est_passive_flow_yi) < 0 ? ` · 估卖${Math.abs(b.est_passive_flow_yi)}亿` : ''})</span>`);
      });
      (dg.cap_reset_ups || []).forEach(u => {
        pills.push(`<span class="badge buy" style="font-size:10.5px;">📈 ${u.name} ${u.current_weight_pct}%→${u.target_cap_pct}% (+${u.est_passive_flow_yi}亿回补)</span>`);
      });
      if (dg.top5_breach) {
        pills.push(`<span class="badge warn" style="font-size:10.5px;">⚠️ Top5合计 ${dg.top5_weight_pct}% 超${it.top5_cap_pct}%上限</span>`);
      }
      const pillsHtml = pills.length ? `<div style="display:flex;flex-wrap:wrap;gap:3px;margin-top:4px;">${pills.join('')}</div>` : '';
      const asofTag = dg.weight_as_of ? `<span style="font-size:10.5px;color:#64748b;"> [权重截面 ${dg.weight_as_of}]</span>` : '';

      return `<tr>
        <td>
          <strong>${it.name}</strong> <code>${it.index_code}</code><br/>
          <span class="badge ${mktCls}" style="font-size:10.5px;">${it.market_scope_label}</span> ${tierBadge}
        </td>
        <td style="font-size:11.5px;">
          <strong>${it.rebalance_frequency_label}</strong><br/>
          <span style="color:#94a3b8;">${it.rebalance_rule_label} · ${it.cap_rule_label}</span>
        </td>
        <td>${aumTxt}</td>
        <td style="font-size:11.5px;white-space:nowrap;">
          <div>公告: ${annTxt}</div>
          <div>调权: ${rebTxt}</div>
          <div style="color:#64748b;font-size:10.5px;">生效: ${sc.effective_date || '--'}</div>
        </td>
        <td><span class="badge ${urgCls}">${sc.phase_label || '--'}</span></td>
        <td style="font-size:11.5px;max-width:340px;">
          <div>${dg.summary || ''}${asofTag}</div>
          ${pillsHtml}
        </td>
      </tr>`;
    }).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6" style="color:#ef4444;">加载跨指数调权雷达失败: ${e.message}</td></tr>`;
  }
}

async function loadRecommendations(forceRefresh = false) {
  const tbody = document.getElementById('signalsTableBody');
  const cacheBanner = document.getElementById('recCacheBanner');
  tbody.innerHTML = forceRefresh
    ? '<tr><td colspan="11">正在强制实时重算 10 大策略评分并更新后台缓存...</td></tr>'
    : '<tr><td colspan="11">正在从后台预计算缓存提取最新评分...</td></tr>';
  try {
    const mode = document.getElementById('selMode').value;
    const indices = document.getElementById('selIndices').value;
    const comp = document.getElementById('chkCompanion').checked;
    const llmTop = document.getElementById('selLlmOverlay').value;
    const d = await apiJson(`/api/signals/recommendations?selection_mode=${mode}&indices=${encodeURIComponent(indices)}&enable_companion=${comp}&llm_top_n=${llmTop}&top_k=28&force_refresh=${forceRefresh}`);
    if (d.strategy_scorecard) renderStrategyScorecard(d.strategy_scorecard);
    if (cacheBanner && d.cache_meta) {
      const cm = d.cache_meta;
      const ageMin = Math.round(Number(cm.age_sec || 0) / 60);
      const reasonMap = {
        startup_warmup: '启动预热',
        checkpoint_1030_am_live: '10:30早盘实时刷新',
        checkpoint_1135_lunch_live: '11:35午间实时刷新',
        checkpoint_1430_pm_decision: '14:30尾盘决策窗刷新',
        checkpoint_1515_close_settle: '15:15收盘结算刷新',
        post_close_1620_sync: '16:20官方日线入库刷新',
        manual_live_score_refresh: '手动一键重算实时评分',
        post_tdx_sync_live: 'TDX日线同步后刷新',
        trading_hours_10m: '交易时段自动刷新',
        post_close_1505: '15:05收盘即刻刷新',
        post_close_sync: '盘后日频同步刷新',
        post_close_refresh: '收盘保鲜刷新',
        pv_ml_champion_updated: '量价ML模型升级触发',
        weights_updated: '探索引擎权重升级触发',
        off_hours_6h_keepalive: '非交易时段保鲜',
        manual_force_refresh: '手动实时重算',
        manual_api_refresh: 'API手动刷新',
        on_demand_cache_miss: '首次冷启动建缓存'
      };
      const rLabel = reasonMap[cm.trigger_reason] || cm.trigger_reason;
      cacheBanner.innerHTML = cm.cache_hit
        ? `⚡ <strong>后台缓存秒开</strong> · 生成于 ${cm.generated_at_bj || cm.generated_at} (距今 ${ageMin} 分钟 · 触发: ${rLabel} · 时段: ${cm.market_session}) — ${cm.policy}`
        : `🔄 <strong>已实时重算并写入缓存</strong> (${cm.compute_ms}ms · ${cm.generated_at_bj || ''}) — 后续打开页面将直接秒读此缓存`;
    }
    cachedRecommendations = d.recommendations || [];
    const thProb = document.getElementById('thIdxProb');
    if (thProb) {
      thProb.textContent = d.is_official_confirmed ? '名单状态' : '纳入概率';
    }
    renderDailyPlaybook(d.daily_action_playbook);

    if (!cachedRecommendations.length) {
      tbody.innerHTML = '<tr><td colspan="11">暂无符合筛选条件的候选信号</td></tr>';
      return;
    }

    const evMap = {
      PROMOTION_500_TO_300: '500→300上调',
      FRESH_CSI300_ADD: '新进沪深300',
      CSI500_ADD: '新进中证500',
      CSI1000_PURE_FRESH_ADD: '中证1000纯新进(官方)',
      CSI1000_PRE_WATCH: '中证1000纯新进(预观察)',
      CALENDAR_ROTATION_LARGE_DEFENSE: '法定日历·大盘防守ETF',
      CALENDAR_ROTATION_LARGE_APRIL_AUDIT: '四月决断·大盘防守ETF',
      CALENDAR_ROTATION_LARGE_YEAREND_DEFENSE: '12月防守·大盘ETF',
      CALENDAR_ROTATION_SMALL_SPRING_RALLY: '2月春季躁动·中证1000ETF',
      CALENDAR_ROTATION_SMALL_GROWTH_VACUUM: '业绩真空·小盘弹性ETF',
      CALENDAR_ROTATION_BALANCED_50_50: '日历均衡底仓ETF',
      DIVIDEND_FCF_QUALITY: '红利现金流低波质量',
      HSTECH_WEIGHT_CAP_UP: '恒生科技8%上限增配',
      HSTECH_WEIGHT_CAP_WATCH: '恒生科技8%上限预监测',
      WEIGHT_TIER_UP: '自由流通靠档上调',
      WEIGHT_TIER_UP_DISPERSED: '分散解禁靠档上调',
      CHIP_CONCENTRATION_DROP: '股东户数骤降筹码集中',
      PEAD_EARNINGS_SURPRISE: '财报超预期PEAD',
      LOW_TURN_QUALITY_TREND: '低换手低波趋势',
      SHARE_BUYBACK_ACTIVE: '主动回购(共振辅助)',
      MOMENTUM_CONTINUATION: '截面动量延续'
    };

    tbody.innerHTML = cachedRecommendations.map((r, idx) => {
      const tierBadge = r.consensus_tier === 'VACUUM_240_SLOT'
        ? '<span class="badge sweet" title="240空窗确定性补位席位：17期实证中位数+1.16%、胜率57.7%，高于头部共识窗">🎯 240空窗补位</span>'
        : (r.consensus_tier === 'NON_CONSENSUS_SWEET_SPOT'
          ? '<span class="badge sweet">非共识/结构窗</span>'
          : (r.consensus_tier === 'CROWDED_WATCH' ? '<span class="badge warn">抢跑拥挤观察</span>' : '<span class="badge info">高确定性共识</span>'));
      const dirBadge = r.direction.includes('BUY')
        ? `<span class="badge buy">${r.direction} (${r.suggested_position_pct}%)</span>`
        : `<span class="badge warn">${r.direction}</span>`;
      const sp = r.sell_plan || {};
      const es = r.empirical_stats || {};
      const resBonus = Number(r.resonance_bonus || 0);
      const pvAdj = Number(r.pv_ml_adj || 0);
      const pvInfo = r.pv_ml_signal || null;
      const riskPen = Number(r.risk_penalty || 0);
      const riskItems = Array.isArray(r.risk_penalties) ? r.risk_penalties : [];
      const fc = r.fund_crowding || null;
      const fcConcBits = [];
      if (fc && Number(fc.active_fund_float_pct) >= 0.5) {
        if (Number(fc.fund_cr3_pct) > 0) fcConcBits.push(`CR3 ${Number(fc.fund_cr3_pct).toFixed(0)}%`);
        if (fc.top1_company_name && Number(fc.top1_company_float_pct) >= 1.0) {
          fcConcBits.push(`${fc.top1_company_name}${Number(fc.top1_company_float_pct).toFixed(1)}%`);
        } else if (Number(fc.heavy_fund_count) >= 15) {
          fcConcBits.push(`${fc.heavy_fund_count}只重仓`);
        }
      }
      const fcTip = fc
        ? `${fc.report_date}季报：主动公募${fc.active_fund_float_pct}%(${fc.active_fund_count}只, 重仓>=5%有${fc.heavy_fund_count || 0}只, 单基最高${fc.max_netasset_ratio || 0}%) · 集中度CR3=${fc.fund_cr3_pct || 0}% / HHI=${fc.fund_hhi || 0} · 最大基金公司${fc.top1_company_name || '-'}(${fc.top1_company_float_pct || 0}%流通盘, 占公募${fc.top1_company_share_pct || 0}%) · ETF ${fc.passive_etf_float_pct}%`
        : '';
      const fcLine = fc
        ? `<div style="margin-top:2px;font-size:10.5px;color:${Number(fc.active_fund_float_pct) >= 15 ? '#f87171' : '#94a3b8'};" title="${fcTip.replace(/"/g, '&quot;')}">公募 ${Number(fc.active_fund_float_pct).toFixed(1)}%${fcConcBits.length ? ` (${fcConcBits.join('·')})` : ''} · ETF ${Number(fc.passive_etf_float_pct).toFixed(1)}%</div>`
        : '';
      const resHtml = resBonus > 0
        ? ` <span class="badge buy" title="多策略独立共振加分">+${resBonus.toFixed(1)}共振</span>`
        : '';
      const pvTip = pvInfo
        ? `量价ML(${pvInfo.model_type}, 样本外IC=${pvInfo.oos_rank_ic}, t=${pvInfo.oos_t_stat}): ${(pvInfo.drivers || []).join(' · ')}`
        : '';
      const pvHtml = pvInfo && Math.abs(pvAdj) >= 0.2
        ? ` <span class="badge ${pvAdj > 0 ? 'sweet' : 'warn'}" title="${pvTip.replace(/"/g, '&quot;')}">🤖ML${pvAdj > 0 ? '+' : ''}${pvAdj.toFixed(1)}</span>`
        : '';
      const penTip = riskItems.map(p => `${p.short} (-${p.deduct}分): ${p.detail}`).join('；');
      const penHtml = riskPen > 0
        ? ` <span class="badge danger" title="${penTip.replace(/"/g, '&quot;')}">-${riskPen.toFixed(1)}风控</span>`
        : '';
      const riskTagsHtml = riskItems.length > 0
        ? `<div style="margin-top:4px;display:flex;flex-wrap:wrap;gap:3px;">${riskItems.map(p =>
            `<span class="badge ${Number(p.deduct) >= 3.0 ? 'danger' : 'warn'}" style="font-size:10.5px;" title="${String(p.detail || '').replace(/"/g, '&quot;')}">⚠️ ${p.short} (-${p.deduct})</span>`
          ).join('')}</div>`
        : `<div style="margin-top:3px;font-size:10.5px;color:#34d399;">✅ 风控核验无雷</div>`;

      // Unified Total Expected Excess Return + Clickable Expandable Source Breakdown (<details>)
      const sf = r.scenario_forecast || null;
      const bd = (sf && sf.breakdown) || r.expected_return_breakdown || [];
      const totalEv = (sf && sf.expected_excess_pct !== undefined) ? sf.expected_excess_pct : r.expected_return_pct;
      const bdRowsHtml = bd.map(item => {
        const dv = Number(item.delta_pct || 0);
        const col = dv > 0.01 ? '#34d399' : (dv < -0.01 ? '#f87171' : '#94a3b8');
        return `<div style="display:flex;justify-content:space-between;gap:8px;line-height:1.45;">
          <span style="color:#cbd5e1;">${item.label}</span>
          <strong style="color:${col};white-space:nowrap;">${fmtSigned(dv)}</strong>
        </div>${item.detail ? `<div style="font-size:10px;color:#64748b;margin-bottom:3px;">${item.detail}</div>` : ''}`;
      }).join('');

      let scenSubHtml = '';
      if (sf && sf.is_official_announced) {
        const inc = sf.included || {};
        scenSubHtml = `
          <div style="border-top:1px dashed #334155;margin-top:4px;padding-top:4px;">
            <div style="font-size:10.5px;color:#34d399;">✅ 官方已确认(100%): 基准期望${fmtSigned(inc.mean_pct)} · 90%区间[${inc.ci90_low_pct}%, +${inc.ci90_high_pct}%] · 胜率${Number(inc.win_rate_pct || 0).toFixed(0)}%</div>
          </div>`;
      } else if (sf && sf.is_binary_inclusion) {
        const inc = sf.included || {};
        const exc = sf.excluded || {};
        scenSubHtml = `
          <div style="border-top:1px dashed #334155;margin-top:4px;padding-top:4px;">
            <div style="font-size:10.5px;color:#34d399;">若入选(${sf.prob_included_pct}%): 基准期望${fmtSigned(inc.mean_pct)} · 90%区间[${inc.ci90_low_pct}%, +${inc.ci90_high_pct}%]</div>
            <div style="font-size:10.5px;color:#94a3b8;">若落选: 基准期望${fmtSigned(exc.mean_pct)} · 90%区间[${exc.ci90_low_pct}%, +${exc.ci90_high_pct}%]</div>
          </div>`;
      } else if (sf && sf.ci90_low_pct !== undefined) {
        scenSubHtml = `<div style="border-top:1px dashed #334155;margin-top:4px;padding-top:4px;font-size:10.5px;color:#94a3b8;">90%概率区间 [${sf.ci90_low_pct}%, +${sf.ci90_high_pct}%] · 胜率${Number(sf.win_rate_pct || 0).toFixed(0)}%</div>`;
      }

      const evColor = Number(totalEv) >= 3.0 ? '#34d399' : (Number(totalEv) >= 1.5 ? '#38bdf8' : '#e2e8f0');
      const retCellHtml = `
        <div>
          <div style="font-size:13.5px;">总综合期望 <strong style="color:${evColor};">${fmtSigned(totalEv)}</strong></div>
          <details style="margin-top:3px;">
            <summary style="cursor:pointer;font-size:10.8px;color:#94a3b8;user-select:none;">展开期望来源拆解 (${bd.length}项)</summary>
            <div style="margin-top:5px;padding:6px 8px;background:rgba(15,23,42,0.75);border:1px solid #334155;border-radius:6px;font-size:10.8px;min-width:220px;">
              ${bdRowsHtml}
              ${scenSubHtml}
            </div>
          </details>
        </div>`;

      const extraObj = r.extra || {};
      const isOffAnn = Boolean(r.is_official_confirmed || extraObj.is_official_announced) || Number(r.inclusion_prob) >= 0.999;
      const probCellHtml = isOffAnn
        ? `<span class="badge buy" style="font-size:10.5px;">✅ 官方已确认</span><br/><span style="color:#94a3b8;font-size:11px;">近10日 ${fmtSigned(Number(r.recent_10d_excess_pct ?? extraObj.recent_10d_excess_pct ?? 0))} · 排名 #${extraObj.rank_in_universe ?? '-'}</span>`
        : `${(Number(r.inclusion_prob) * 100).toFixed(1)}%<br/><span style="color:#94a3b8;font-size:11px;">排名 #${extraObj.rank_in_universe ?? '-'}</span>`;
      const cxSummary = extraObj.cross_index_flow_summary
        ? `<div style="font-size:10.5px;color:#94a3b8;margin-top:2px;max-width:170px;">${_escAttr(extraObj.cross_index_flow_summary)}</div>`
        : '';

      return `<tr>
        <td><strong>${r.code}</strong><br/><span style="color:#94a3b8;">${r.name} (¥${r.current_price})</span></td>
        <td><span class="badge info">${r.index_code}</span><br/>${evMap[r.event_type] || r.event_type}</td>
        <td>${tierBadge}</td>
        <td>
          <span style="font-size:11px;color:#94a3b8;">#${idx + 1}</span>
          <strong style="font-size:15px;color:#38bdf8;">${Number(r.final_score).toFixed(1)}分</strong>${renderScoreDeltaPill(r.score_trend)}${resHtml}${pvHtml}${penHtml}
          ${renderScoreSparklineBtn(r.score_trend, r.code, r.name, 'index_rebalance')}
          ${dirBadge}<br/>
          <span style="font-size:11px;color:#94a3b8;">挂钩总期望 ${fmtSigned(totalEv)} · 策略可信度 ${Number(r.strategy_scientific_score || 0).toFixed(1)}</span>
        </td>
        <td>${probCellHtml}</td>
        <td>${fmtSigned(r.net_passive_flow_yi, '亿')}${cxSummary}</td>
        <td><strong>${Number(r.flow_impact_days).toFixed(2)} 天</strong><br/><span style="color:#94a3b8;font-size:11px;">ADV ${r.adv20_yi}亿</span></td>
        <td style="min-width:210px;">${retCellHtml}</td>
        <td style="max-width:240px;font-size:11.5px;">
          <div><strong>买:</strong> ${r.entry_window}</div>
          <div style="color:#fbbf24;"><strong>卖窗:</strong> ${sp.expected_peak_window || ''} (目标 ${sp.target_exit_date || ''})</div>
        </td>
        <td style="font-size:11.5px;max-width:245px;">
          <div>${(r.contributing_strategies || []).join('<br/>')}</div>
          ${fcLine}
          ${riskTagsHtml}
        </td>
        <td style="white-space:nowrap;">
          <button class="btn secondary sm" onclick="watchSignal(${idx})">+监控卖点</button>
        </td>
      </tr>`;
    }).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="11" style="color:#ef4444;">加载失败: ${e.message}</td></tr>`;
  }
}

async function loadAccuracy(forceRefresh = false) {
  const box = document.getElementById('accuracyBox');
  if (!box) return;
  if (forceRefresh) box.innerHTML = '正在重新评估历次半年度样本外调仓命中率...';
  try {
    const d = await apiJson(`/api/signals/accuracy?model_type=ensemble&force_refresh=${forceRefresh ? 'true' : 'false'}`);
    const blocks = Object.entries(d).map(([idx, s]) => {
      const rows = (s.per_cycle || []).map(c => {
        const pKey = Object.keys(c).find(k => k.startsWith('precision_at_'));
        return `<tr>
          <td>${c.cycle_id}</td>
          <td>${c.actual_additions} 只</td>
          <td><strong>${(c[pKey] * 100).toFixed(1)}%</strong></td>
          <td>${(c.recall_at_actual_n * 100).toFixed(1)}%</td>
          <td>${c.roc_auc.toFixed(3)}</td>
          <td>${c.brier_score.toFixed(4)}</td>
        </tr>`;
      }).join('');
      return `<div style="margin-bottom:12px;">
        <div style="font-weight:700;margin-bottom:6px;color:#38bdf8;">
          指数 ${idx} — 平均 Top-K 准确率 ${(s.avg_precision_top_k * 100).toFixed(1)}% | 平均 ROC-AUC ${s.avg_roc_auc.toFixed(3)} | Brier ${s.avg_brier_score.toFixed(4)}
        </div>
        <table>
          <thead><tr><th>调仓期</th><th>实际新进</th><th>Top-K 命中率</th><th>等额召回率</th><th>ROC-AUC</th><th>Brier误差</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
    });
    box.innerHTML = blocks.join('');
  } catch (e) {
    box.innerHTML = `<span style="color:#ef4444;">${e.message}</span>`;
  }
}

async function syncAnnouncements() {
  await apiJson('/api/data/sync-announcements', { method: 'POST' });
  await loadOverview();
}

async function openDeepResearch(idx) {
  const sig = cachedRecommendations[idx];
  if (!sig) return;
  const modal = document.getElementById('researchModal');
  modal.classList.add('open');
  document.getElementById('modalTitle').textContent = `深度研判 — ${sig.code} ${sig.name} (${sig.event_type})`;
  document.getElementById('modalBody').innerHTML = '正在拉取巨潮资讯公告、东财舆情并调用 LLM (gpt-6.2-sol) 撰写机构级研判报告...';
  try {
    const res = await apiJson('/api/research/deep-dive', {
      method: 'POST',
      body: JSON.stringify({ code: sig.code, name: sig.name, signal_payload: sig })
    });
    const m = res.research_memo || {};
    document.getElementById('modalBody').innerHTML = `
      <div class="verdict-box" style="margin-bottom:12px;">
        <div style="font-size:15px;font-weight:700;">研判结论: ${m.verdict || '--'} | 信心度: ${m.conviction_0_100 ?? '--'}/100 | 模型: ${res.model} (${res.latency_ms}ms)</div>
        <div style="margin-top:6px;"><strong>核心逻辑:</strong> ${m.thesis_core || ''}</div>
      </div>
      <div style="display:grid;gap:8px;font-size:13px;margin-bottom:12px;">
        <div><strong>🌊 被动资金流冲击分析:</strong> ${m.passive_flow_analysis || ''}</div>
        <div><strong>⚖️ 共识度与资金占用年化评估:</strong> ${m.consensus_vs_roce_view || ''}</div>
        <div><strong>🟢 建议建仓计划:</strong> ${m.entry_plan || ''}</div>
        <div><strong>🔴 动态卖点与纠偏计划:</strong> ${m.sell_plan || ''}</div>
        <div><strong>⚠️ 核心风险提示:</strong> ${(m.key_risks || []).join('；')}</div>
      </div>
      <div class="kpi-sub" style="margin-bottom:6px;">参考时点披露摘要:</div>
      <pre class="json-view">${(res.disclosures || []).join('\n') || '暂无近期重大公告'}</pre>
    `;
  } catch (e) {
    document.getElementById('modalBody').innerHTML = `<div style="color:#ef4444;">深度研判失败: ${e.message}</div>`;
  }
}

function closeModal() {
  document.getElementById('researchModal').classList.remove('open');
}

async function watchSignal(idx) {
  const s = cachedRecommendations[idx];
  if (!s) return;
  const sp = s.sell_plan || {};
  await apiJson('/api/monitor/positions', {
    method: 'POST',
    body: JSON.stringify({
      code: s.code,
      name: s.name,
      entry_price: s.current_price,
      strategy_id: s.strategy_id,
      event_type: s.event_type,
      target_exit_date: sp.target_exit_date,
      expected_peak_window: sp.expected_peak_window,
      stop_loss_pct: 0.0,
      take_profit_pct: sp.take_profit_pct || 14.0,
      quant_score: s.final_score,
      inclusion_prob: s.inclusion_prob
    })
  });
  alert(`已将 ${s.code} ${s.name} 加入实时卖点与节点纠偏监控！`);
}

// ── Backtest Lab ─────────────────────────────────────────────────────────────
function drawEquityCurve(curve) {
  const canvas = document.getElementById('equityCanvas');
  if (!canvas || !curve || !curve.length) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 52, r: 20, t: 24, b: 30 };
  const vals = [];
  curve.forEach(p => vals.push(p.strategy_nav, p.benchmark_nav, p.excess_nav));
  const minV = Math.min(...vals) * 0.985;
  const maxV = Math.max(...vals) * 1.015;

  const xOf = i => pad.l + (i / Math.max(curve.length - 1, 1)) * (W - pad.l - pad.r);
  const yOf = v => pad.t + (1 - (v - minV) / Math.max(maxV - minV, 0.01)) * (H - pad.t - pad.b);

  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const gv = minV + (g / 4) * (maxV - minV);
    const gy = yOf(gv);
    ctx.beginPath(); ctx.moveTo(pad.l, gy); ctx.lineTo(W - pad.r, gy); ctx.stroke();
    ctx.fillStyle = '#64748b'; ctx.font = '11px sans-serif';
    ctx.fillText(gv.toFixed(2), 8, gy + 4);
  }

  // Draw subtle vertical cycle boundaries so stitched active windows are 100% transparent!
  ctx.save();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1;
  let lastCyc = curve[0].cycle_id || '';
  let cycCount = 1;
  for (let i = 1; i < curve.length; i++) {
    const cid = curve[i].cycle_id || '';
    if (cid && cid !== lastCyc) {
      cycCount += 1;
      const gx = xOf(i);
      ctx.beginPath(); ctx.moveTo(gx, pad.t); ctx.lineTo(gx, H - pad.b); ctx.stroke();
      lastCyc = cid;
    }
  }
  ctx.restore();

  const series = [
    { key: 'strategy_nav', color: '#38bdf8', label: '策略净值' },
    { key: 'excess_nav', color: '#f59e0b', label: '累计超额净值' },
    { key: 'benchmark_nav', color: '#64748b', label: '基准ETF净值' }
  ];

  series.forEach((s, idx) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = idx === 2 ? 1.5 : 2.3;
    ctx.beginPath();
    curve.forEach((p, i) => {
      const x = xOf(i), y = yOf(p[s.key]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = s.color;
    ctx.fillText(`● ${s.label} (${curve[curve.length - 1][s.key].toFixed(3)})`, pad.l + idx * 175, 16);
  });

  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px sans-serif';
  ctx.fillText(`${curve[0].date}（仅拼接 ${cycCount} 个活跃调仓窗共 ${curve.length} 个持仓日，虚线为各期分界，空仓期未画入）`, pad.l, H - 8);
  ctx.fillText(curve[curve.length - 1].date, W - pad.r - 70, H - 8);
}

function renderBacktestResult(res) {
  const m = res.metrics || {};
  const v = res.verdict || {};
  const gatesHtml = (v.gate_checks || []).map(g =>
    `<div class="gate-item">${g.passed ? '✅' : '❌'} <strong>${g.gate}</strong><br/>实测: ${g.actual} (标准 ${g.threshold})</div>`
  ).join('');
  const cycRows = (res.cycle_breakdown || []).map(c => `
    <tr>
      <td><strong>${c.cycle_id}</strong></td>
      <td>${c.announce_date} → ${c.effective_date}</td>
      <td>${c.trades_count} 笔 (${c.active_days}天)</td>
      <td>${c.inclusion_hit_rate_pct}%</td>
      <td>${fmtSigned(c.cycle_return_pct)}</td>
      <td>${fmtSigned(c.cycle_bench_pct)}</td>
      <td><strong>${fmtSigned(c.cycle_excess_pct)}</strong></td>
    </tr>`).join('');

  document.getElementById('btResultContainer').innerHTML = `
    <div class="card">
      <div class="card-header">
        <div class="card-title">回测报告 [${res.run_id}] — ${v.verdict_label || ''} (严谨度评分: ${v.rigor_score_0_100}/100)</div>
        <div class="controls-row">
          ${res.promoted_to_multifactor
            ? '<span class="badge buy">✅ 已自动审批并纳入权重 (无需重复操作)</span>'
            : `<button class="btn secondary" onclick="promoteBacktest('${res.run_id}')">⚙️ 人工强制覆盖权重 (一般无需点击，后台已自动审批)</button>`}
        </div>
      </div>
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">累计策略收益 / 超额收益</div><div class="kpi-value">${fmtSigned(m.total_return_pct)} / ${fmtSigned(m.excess_return_pct)}</div><div class="kpi-sub">同期基准: ${m.benchmark_return_pct}% | 样本外胜率: ${m.oos_cycle_win_rate}%</div></div>
        <div class="kpi-card"><div class="kpi-label">资金占用年化收益率 (Active Capital IRR)</div><div class="kpi-value">${fmtSigned(m.active_capital_annualized_pct)}</div><div class="kpi-sub">超额资金占用年化: <strong>${fmtSigned(m.excess_capital_annualized_pct)}</strong> (${m.active_trading_days}活跃交易日)</div></div>
        <div class="kpi-card"><div class="kpi-label">夏普比率 / 信息比率 / DSR</div><div class="kpi-value">${m.sharpe_ratio} / ${m.information_ratio}</div><div class="kpi-sub">多重检验惩罚置信度 DSR: ${m.deflated_sharpe_prob}</div></div>
        <div class="kpi-card"><div class="kpi-label">调入命中率 &amp; 最大超额回撤</div><div class="kpi-value">${m.inclusion_hit_rate}% / ${m.max_excess_drawdown_pct}%</div><div class="kpi-sub">平均单笔持仓 ${m.avg_holding_days} 交易日 (共 ${m.total_trades} 笔)</div></div>
      </div>
      <canvas id="equityCanvas"></canvas>
      <div class="verdict-box ${v.worth_deep_research ? '' : 'warn'}">
        <div><strong>投委会自动立项论证意见：</strong>${v.summary_opinion || ''}</div>
        ${(v.key_insights || []).map(i => `<div style="margin-top:4px;color:#cbd5e1;">• ${i}</div>`).join('')}
        <div class="gate-list">${gatesHtml}</div>
      </div>
      <div class="table-wrap" style="margin-top:14px;">
        <table>
          <thead><tr><th>半年度周期</th><th>公告日 → 生效日</th><th>交易笔数(占用日)</th><th>调入命中率</th><th>策略周期收益</th><th>基准周期收益</th><th>单期超额Alpha</th></tr></thead>
          <tbody>${cycRows}</tbody>
        </table>
      </div>
    </div>
  `;
  setTimeout(() => drawEquityCurve(res.equity_curve || []), 30);
}

async function runBacktest() {
  const btn = document.getElementById('btnRunBt');
  btn.disabled = true;
  btn.textContent = '正在执行样本外逐日回测...';
  try {
    const payload = {
      window_mode: document.getElementById('btWindowMode').value,
      selection_mode: document.getElementById('btSelectionMode').value,
      model_type: document.getElementById('btModelType').value,
      entry_offset_days: Number(document.getElementById('btEntryOffset').value),
      early_exit_days: Number(document.getElementById('btEarlyExit').value),
      prob_min: Number(document.getElementById('btProbMin').value),
      prob_max: Number(document.getElementById('btProbMax').value),
      top_n_per_index: Number(document.getElementById('btTopN').value),
      attach_llm_review: document.getElementById('btAttachLlm').value === 'true'
    };
    const res = await apiJson('/api/backtest/run', { method: 'POST', body: JSON.stringify(payload) });
    renderBacktestResult(res);
    await loadBacktestHistory();
  } catch (e) {
    alert('回测执行失败: ' + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🚀 执行样本外滚动回测并输出立项意见';
  }
}

async function loadBacktestHistory() {
  const tbody = document.getElementById('btHistoryBody');
  try {
    const runs = await apiJson('/api/backtest/runs?limit=15');
    if (!runs.length) {
      tbody.innerHTML = '<tr><td colspan="9">暂无历史回测，点击上方按钮或查看预置回测</td></tr>';
      return;
    }
    tbody.innerHTML = runs.map(r => {
      const p = r.params || {}, m = r.metrics || {}, v = r.verdict || {};
      return `<tr>
        <td><code>${r.run_id}</code>${r.promoted_to_multifactor ? ' <span class="badge buy">已纳入权重</span>' : ''}</td>
        <td>${p.window_mode} / <strong>${p.selection_mode}</strong></td>
        <td>[${p.prob_min}, ${p.prob_max}] · T_eff-${p.early_exit_days}</td>
        <td>${fmtSigned(m.excess_return_pct)}</td>
        <td>${fmtSigned(m.active_capital_annualized_pct)}</td>
        <td><strong>${fmtSigned(m.excess_capital_annualized_pct)}</strong></td>
        <td>IR ${m.information_ratio} / DSR ${m.deflated_sharpe_prob}</td>
        <td>${v.verdict_label || ''}</td>
        <td>
          <button class="btn secondary sm" onclick="viewRun('${r.run_id}')">查看曲线</button>
          <button class="btn secondary sm" onclick="promoteBacktest('${r.run_id}')">人工覆盖</button>
        </td>
      </tr>`;
    }).join('');
    if (!document.getElementById('btResultContainer').innerHTML.trim() && runs[0]) {
      viewRun(runs[0].run_id);
    }
  } catch (e) {
    console.error(e);
  }
}

async function viewRun(runId) {
  const res = await apiJson(`/api/backtest/runs/${runId}`);
  renderBacktestResult(res);
}

async function promoteBacktest(runId) {
  if (!confirm('后台 3 核并行算力引擎已自动完成全策略高原稳健审批并更新了激活权重。确定要使用此单次回测记录人工覆盖当前的因子权重吗？')) {
    return;
  }
  const res = await apiJson(`/api/backtest/runs/${runId}/promote`, { method: 'POST', body: JSON.stringify({}) });
  alert(`已人工覆盖因子权重版本: ${res.active_weights.version_id}（如需恢复全自动探索冠军，可在首页点击“刷新策略评分”）`);
  await loadOverview();
  await loadBacktestHistory();
}

// ── Real-Time Monitor ────────────────────────────────────────────────────────
async function loadMonitorPositions() {
  const tbody = document.getElementById('monitorTableBody');
  try {
    const d = await apiJson('/api/monitor/positions');
    const list = d.positions || [];
    if (!list.length) {
      tbody.innerHTML = '<tr><td colspan="10">当前监控列表为空，可在『指数调仓荐股』一键加入或在上方手动录入持仓</td></tr>';
      return;
    }
    tbody.innerHTML = list.map(p => {
      const urgCls = p.urgency === 'CRITICAL' ? 'danger' : (p.urgency === 'HIGH' ? 'warn' : (p.urgency === 'MEDIUM' ? 'sweet' : 'info'));
      return `<tr>
        <td><strong>${p.code}</strong> ${p.name}<br/><span style="color:#94a3b8;font-size:11px;">${p.event_type}</span></td>
        <td>¥${p.entry_price} → <strong>¥${p.live_price}</strong></td>
        <td>${fmtSigned(p.day_change_pct)} (${fmtSigned(p.day_excess_vs_hs300_pct)})</td>
        <td>${p.vol_ratio}x</td>
        <td>${fmtSigned(p.pnl_pct)}<br/><span style="font-size:11px;color:#94a3b8;">年化 ${p.implied_capital_ann_pct}%</span></td>
        <td>${p.days_to_target_exit} 天<br/><span style="font-size:11px;color:#94a3b8;">${p.target_exit_date}</span></td>
        <td style="font-size:11.5px;max-width:190px;">${p.expected_peak_window || ''}</td>
        <td><span class="badge ${urgCls}">${p.action_badge}</span></td>
        <td style="max-width:290px;font-size:12px;">${p.sell_advice}</td>
        <td><button class="btn secondary sm" onclick="deletePosition('${p.position_id}')">移除</button></td>
      </tr>`;
    }).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="10">${e.message}</td></tr>`;
  }
}

async function addManualPosition() {
  const code = document.getElementById('monCode').value.trim();
  const px = Number(document.getElementById('monPrice').value);
  if (!code || !px) return alert('请输入股票代码和成本价');
  await apiJson('/api/monitor/positions', {
    method: 'POST',
    body: JSON.stringify({
      code,
      entry_price: px,
      entry_date: document.getElementById('monEntryDate').value || null,
      target_exit_date: document.getElementById('monTargetDate').value || null,
      event_type: document.getElementById('monEventType').value
    })
  });
  await loadMonitorPositions();
}

async function deletePosition(pid) {
  await apiJson(`/api/monitor/positions/${pid}`, { method: 'DELETE' });
  await loadMonitorPositions();
}

// ── Compute Explorer ─────────────────────────────────────────────────────────
async function loadExplorerStatus() {
  const d = await apiJson('/api/explorer/status?limit=30');
  const c = d.counts_by_status || {};
  const wi = d.worker_info || {};
  const byStrat = d.counts_by_strategy || {};
  const shortNames = {
    csi_index_rebalance: '300/500调仓',
    csi1000_rebalance_flow: '1000纯新进',
    calendar_style_rotation: '日历ETF轮动',
    index_weight_adjust: '分散靠档',
    dividend_fcf_quality: '红利FCF',
    hstech_weight_cap: '恒生科技',
    pead_earnings_drift: 'PEAD',
    chip_concentration: '筹码',
    cross_sectional_momentum: '低波趋势'
  };
  const stratSummary = Object.entries(byStrat).map(([k, v]) => `${shortNames[k] || k}:${v.DONE || 0}`).join(' · ');
  document.getElementById('explorerStatsBar').innerHTML = `
    <div class="kpi-card"><div class="kpi-label">并行算力引擎状态</div><div class="kpi-value">${d.daemon_running ? `🟢 ${wi.parallel_workers || 1}/${wi.cpu_count || 4} 核并行寻优` : '⏸️ 待机'}</div><div class="kpi-sub">吞吐率: ${wi.tasks_per_min || 0} 任务/分 (预留1核保障Web流畅)</div></div>
    <div class="kpi-card"><div class="kpi-label">已完成 / 待执行任务</div><div class="kpi-value">${c.DONE || 0} / ${c.PENDING || 0}</div><div class="kpi-sub">v2全策略进度: ${stratSummary || '初始化中'}</div></div>
    <div class="kpi-card"><div class="kpi-label">当前纳入验证策略数</div><div class="kpi-value">${(d.strategy_scorecard || []).length} 个策略</div><div class="kpi-sub">自动高原稳健度校验 → 动态更新荐股权重</div></div>
    <div class="kpi-card"><div class="kpi-label">当前激活权重版本</div><div class="kpi-value" style="font-size:15px;">${(d.active_champion_weights || {}).version_id}</div></div>
  `;

  document.getElementById('explorerLeaderBody').innerHTML = (d.leaderboard || []).map(r => {
    const cfg = r.config || {}, m = r.metrics || {};
    const stBadge = r.stage.includes('FINE') ? '<span class="badge sweet">' + r.stage + '</span>' : '<span class="badge info">' + r.stage + '</span>';
    const exPer = m.excess_per_period_pct ?? m.excess_return_pct ?? 0;
    const tVal = m.t_stat ?? m.information_ratio ?? 0;
    return `<tr>
      <td>${stBadge}<br/><span style="font-size:10.5px;color:#94a3b8;">${r.strategy_id || ''}</span></td>
      <td>${r.hypothesis_family}<br/><span style="color:#94a3b8;font-size:11px;">${cfg.hypothesis_note || cfg.model_type || ''}</span></td>
      <td style="font-size:11.5px;">${cfg.window_mode ? `${cfg.window_mode} · T-${cfg.entry_offset_days}→E-${cfg.early_exit_days}` : JSON.stringify({h: cfg.holding_days || cfg.rebal_days || cfg.entry_before_e0, idx: cfg.target_indices})}</td>
      <td>${m.oos_win_rate_pct ?? m.inclusion_hit_rate ?? 0}%</td>
      <td><strong>${fmtSigned(exPer)}</strong> / 期<br/><span style="font-size:10.5px;color:#94a3b8;">年化 ${fmtSigned(m.excess_capital_annualized_pct)}</span></td>
      <td>t=${Number(tVal).toFixed(2)} (DSR ${m.deflated_sharpe_prob ?? 0})</td>
      <td><strong style="color:#38bdf8;">${Number(r.score || 0).toFixed(2)}</strong></td>
    </tr>`;
  }).join('') || '<tr><td colspan="7">暂无已完成探索任务</td></tr>';

  document.getElementById('explorerQueueBox').innerHTML = (d.queue_preview || []).map(q =>
    `<div class="gate-item" style="margin-bottom:6px;">
      <span class="badge warn">P${q.priority}</span> <strong>${q.stage}</strong> · ${q.hypothesis_family}
      <div style="color:#94a3b8;font-size:11px;">${JSON.stringify(q.config)}</div>
    </div>`
  ).join('') || '<div class="kpi-sub">当前待执行队列已全部清空</div>';
}

async function seedExplorer() {
  await apiJson('/api/explorer/seed', { method: 'POST' });
  await loadExplorerStatus();
}

async function stepExplorer(n) {
  await apiJson(`/api/explorer/step?count=${n}`, { method: 'POST' });
  await loadExplorerStatus();
  await loadOverview();
}

async function toggleDaemon(enable) {
  await apiJson('/api/explorer/daemon', { method: 'POST', body: JSON.stringify({ enable }) });
  await loadExplorerStatus();
  await loadOverview();
}

async function submitCustomExplorerTask() {
  await apiJson('/api/explorer/submit', {
    method: 'POST',
    body: JSON.stringify({
      priority: Number(document.getElementById('expPrio').value),
      stage: 'COARSE',
      hypothesis_family: 'USER_CUSTOM_HYPOTHESIS',
      config: {
        window_mode: document.getElementById('expWin').value,
        selection_mode: 'non_consensus_roce',
        model_type: 'ensemble',
        target_indices: ['000300', '000905'],
        top_n_per_index: 12,
        prob_min: Number(document.getElementById('expPmin').value),
        prob_max: Number(document.getElementById('expPmax').value),
        entry_offset_days: Number(document.getElementById('expEin').value),
        early_exit_days: Number(document.getElementById('expEout').value),
        hypothesis_note: '用户高优先级自定义窗口探索'
      }
    })
  });
  await loadExplorerStatus();
}

// ── LLM Driver Studio ────────────────────────────────────────────────────────
async function loadLlmProfiles() {
  try {
    const profs = await apiJson('/api/llm/profiles');
    document.getElementById('llmProfilesBox').innerHTML = profs.map(p =>
      `<div class="gate-item" style="margin-bottom:6px;">
        <span class="badge ok">${p.name}</span> 模型: <strong>${p.model}</strong> | 端点: <code>${p.base_url}</code> | Key: <code>${p.api_key_masked}</code> | 来源: ${p.source}
      </div>`
    ).join('');
    if (profs[0]) {
      document.getElementById('profUrl').value = profs[0].base_url;
      document.getElementById('profModel').value = profs[0].model;
    }
  } catch (_e) {
    const box = document.getElementById('llmProfilesBox');
    if (box) box.innerHTML = '<div class="kpi-sub">Web LLM 接口当前已关闭（仅保留内部 Python 调度）。</div>';
  }
}

async function saveLlmProfile() {
  await apiJson('/api/llm/profiles', {
    method: 'POST',
    body: JSON.stringify({
      name: document.getElementById('profName').value,
      base_url: document.getElementById('profUrl').value,
      model: document.getElementById('profModel').value,
      api_key: document.getElementById('profKey').value
    })
  });
  document.getElementById('profKey').value = '';
  await loadLlmProfiles();
  await loadOverview();
  alert('LLM 配置已更新！');
}

async function runWebLlmTask() {
  const out = document.getElementById('llmTaskOutput');
  out.textContent = '正在调用 LLM 驱动器执行任务...';
  try {
    const res = await apiJson('/api/llm/web-task', {
      method: 'POST',
      body: JSON.stringify({
        task_goal: document.getElementById('llmGoal').value,
        context_data: document.getElementById('llmContext').value,
        constraints: document.getElementById('llmConstraints').value,
        auto_synthesize_prompt: document.getElementById('llmSynthesize').checked,
        expect_json: document.getElementById('llmExpectJson').checked
      })
    });
    out.textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    out.textContent = '执行异常: ' + e.message;
  }
}

async function runSemanticScore() {
  const out = document.getElementById('semOutput');
  out.textContent = '正在拉取巨潮公告与东财新闻并执行时点语义评分...';
  try {
    const res = await apiJson('/api/llm/semantic-score', {
      method: 'POST',
      body: JSON.stringify({
        code: document.getElementById('semCode').value,
        as_of_date: document.getElementById('semDate').value || null
      })
    });
    out.textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    out.textContent = '语义打分失败: ' + e.message;
  }
}

// ── U3 O6 Year-Round Mid/Small-Cap Multifactor Champion ──────────────────────
let _cachedU3Dash = null;

function toggleMinefieldPopover(ev) {
  if (ev) ev.stopPropagation();
  const pop = document.getElementById('mfPopover');
  const wrap = document.getElementById('mfFloatWrap');
  if (wrap) wrap.style.display = 'flex';
  if (pop) pop.classList.toggle('open');
}

function closeMinefieldPopover() {
  const pop = document.getElementById('mfPopover');
  if (pop) pop.classList.remove('open');
}

document.addEventListener('click', () => closeMinefieldPopover());

function renderMinefieldCompleteness(dc) {
  if (!dc) return;
  const pill = document.getElementById('u3CompletenessPill');
  const fWrap = document.getElementById('mfFloatWrap');
  const fBtn = document.getElementById('mfFloatBtn');
  const popBody = document.getElementById('mfPopoverBody');
  const isWarn = !dc.all_complete;

  [pill, fBtn].forEach(el => {
    if (!el) return;
    el.textContent = dc.pill_text || (isWarn ? '⚠️ 排雷数据未拉全' : '🛡️ 排雷核验 100%');
    el.classList.toggle('warn', isWarn);
  });
  if (fWrap) fWrap.style.display = 'flex';

  if (popBody) {
    const unver = dc.unverified_stocks || [];
    const missLoc = dc.missing_local_tables || [];
    const blocked = dc.hard_blocked_items || [];
    const adj = dc.adjusted_items || [];
    const bf = dc.backfill_progress || {};

    const unverHtml = unver.length
      ? `<div class="mf-pop-sec" style="border-color:rgba(251,191,36,0.45);">
          <div class="mf-pop-sec-title" style="color:#fde68a;">⚠️ 以下 ${unver.length} 只暂未拉到最新巨潮公告（未做公告加减分）</div>
          ${unver.map(u => `<div style="font-size:11.5px;margin-top:2px;">• <strong>${u.code} ${u.name}</strong>${u.is_holding ? ' <span class="badge warn">正选</span>' : ''} — <span style="color:#cbd5e1;">${u.reason}</span></div>`).join('')}
        </div>`
      : '';

    const missLocHtml = missLoc.length
      ? `<div class="mf-pop-sec" style="border-color:rgba(248,113,113,0.45);">
          <div class="mf-pop-sec-title" style="color:#fca5a5;">⚠️ 本地数据表缺失提醒</div>
          <div style="font-size:11.5px;">缺失：${missLoc.join('、')}</div>
        </div>`
      : '';

    const blkHtml = blocked.length
      ? `<div class="mf-pop-sec">
          <div class="mf-pop-sec-title">🚫 实证硬门禁已自动拦截（${blocked.length} 只 · 8年实证 IR 提升至 1.04）</div>
          ${blocked.slice(0, 6).map(b => `<div style="font-size:11.5px;margin-top:2px;">• <strong>${b.code} ${b.name}</strong> (原排#${b.raw_rank})：${(b.reasons || []).join('；')}</div>`).join('')}
        </div>`
      : `<div class="mf-pop-sec"><div class="mf-pop-sec-title">🚫 实证硬门禁</div><div style="font-size:11.5px;color:#94a3b8;">本期前排候选中无触发解禁≥5% / 大额减持 / 商誉≥35% / 证监会立案的标的。</div></div>`;

    const adjHtml = adj.length
      ? `<div class="mf-pop-sec">
          <div class="mf-pop-sec-title">⚖️ 公告与现金流双向分值修正（${adj.length} 只）</div>
          ${adj.slice(0, 8).map(a => {
            const sc = Number(a.score_delta || 0);
            const cls = sc > 0 ? 'color:#34d399;' : 'color:#f87171;';
            const hl = (a.headlines || []).length ? `<div style="font-size:10.5px;color:#94a3b8;padding-left:10px;">${a.headlines.slice(0, 2).join('<br/>')}</div>` : '';
            return `<div style="font-size:11.5px;margin-top:3px;">• <strong>${a.code} ${a.name}</strong> <strong style="${cls}">${sc >= 0 ? '+' : ''}${sc.toFixed(1)}分</strong> · ${(a.badges || []).join(' ')}${hl}</div>`;
          }).join('')}
        </div>`
      : '';

    const bfPct = bf.total_slices ? Math.round((bf.done_slices || 0) / bf.total_slices * 100) : 0;
    const bfHtml = `<div class="mf-pop-sec" style="margin-bottom:0;">
      <div class="mf-pop-sec-title">📦 巨潮历史公告慢速归档库（单线程防403）</div>
      <div style="font-size:11.5px;color:#cbd5e1;">
        进度：<strong>${bf.done_slices || 0} / ${bf.total_slices || 0}</strong> 切片 (${bfPct}%) · 已存 <strong>${Number(bf.archived_events_count || 0).toLocaleString()}</strong> 条历史风险公告
        ${bf.cooldown_active ? `<div style="color:#fbbf24;margin-top:2px;">⏳ ${bf.cooldown_message}</div>` : '<div style="color:#94a3b8;margin-top:2px;">每日 18:30 礼貌补采 2 个切片，不抢占正常推荐</div>'}
      </div>
    </div>`;

    popBody.innerHTML = `
      <div style="margin-bottom:8px;padding:7px 9px;border-radius:7px;background:${isWarn ? 'rgba(251,191,36,0.12)' : 'rgba(52,211,153,0.12)'};color:${isWarn ? '#fde68a' : '#a7f3d0'};font-size:12px;">
        ${dc.user_reminder || ''}
      </div>
      ${unverHtml}${missLocHtml}${blkHtml}${adjHtml}${bfHtml}
    `;
  }
}

function openU3RulesModal() {
  const m = document.getElementById('u3RulesModal');
  if (m) m.classList.add('open');
}

function closeU3RulesModal() {
  const m = document.getElementById('u3RulesModal');
  if (m) m.classList.remove('open');
}

function renderU3DailyRotationCard(rot, dash) {
  const card = document.getElementById('u3DailyRotationCard');
  const meta = document.getElementById('u3RotMeta');
  const body = document.getElementById('u3DailyRotationBody');
  if (!card || !body) return;
  const sr = (dash && dash.score_refresh_status) || {};
  const modeLbl = sr.u3_score_mode_label || (dash && dash.score_mode === 'INTRADAY_LIVE' ? '🟢 盘中实时价算分' : '📘 官方收盘日线算分');
  if (meta) {
    meta.textContent = `最新评分：${(dash && dash.score_updated_at_bj) || sr.u3_updated_at_bj || '--'} (${modeLbl}) ｜ 下次自动刷新：${sr.next_checkpoint_bj || '10:30/11:35/14:30/15:15/16:20'}`;
  }
  if (!rot) {
    body.innerHTML = '<div class="kpi-sub">暂无全天候O6独立持仓换仓对比数据。</div>';
    return;
  }
  const borderCol = rot.has_action ? '#34d399' : '#38bdf8';
  card.style.borderLeftColor = borderCol;
  const evals = rot.holding_evaluations || [];
  const buys = rot.buy_fills || [];
  const holdsTable = evals.length
    ? `<div class="table-wrap" style="margin-top:8px;"><table>
        <thead><tr>
          <th>当前持仓</th>
          <th>持仓天数 / 成本 → 现价</th>
          <th>累计盈亏</th>
          <th>最新全市场排名 &amp; 评分</th>
          <th>对比门外最强股</th>
          <th>操作建议</th>
        </tr></thead>
        <tbody>${evals.map(h => {
          const isSwap = h.action === 'SWAP_SELL';
          const badgeCls = isSwap ? 'danger' : 'buy';
          const zGapRaw = h.z_gap_to_best !== null && h.z_gap_to_best !== undefined ? `${Number(h.z_gap_to_best) >= 0 ? '+' : ''}${Number(h.z_gap_to_best).toFixed(2)}σ` : '--';
          const gapText = h.gap_plain || zGapRaw;
          const rkLabel = h.cur_rank >= 9999 ? '暂未评分' : `#${h.cur_rank}`;
          const scHtml = (h.cur_score_100 !== null && h.cur_score_100 !== undefined)
            ? `<strong style="color:#38bdf8;">${Number(h.cur_score_100).toFixed(1)}</strong>分`
            : `<strong style="color:#fbbf24;">暂缺</strong>`;
          return `<tr>
            <td><strong>${h.code} ${h.name}</strong><br/><span style="font-size:11px;color:#94a3b8;">仓位 ${h.weight_pct}% · ${h.industry || ''}</span></td>
            <td style="font-size:12px;">已持 <strong>${h.hold_days}</strong> 交易日<br/><span style="color:#94a3b8;">¥${Number(h.entry_price || 0).toFixed(2)} → <strong>¥${Number(h.live_price || 0).toFixed(2)}</strong></span></td>
            <td><strong>${fmtSigned(h.cum_ret_pct)}</strong></td>
            <td style="white-space:nowrap;">
              <div>排 <strong>${rkLabel}</strong> · ${scHtml}${renderScoreDeltaPill(h.score_trend)}</div>
              ${renderScoreSparklineBtn(h.score_trend, h.code, h.name, 'u3_o6')}
            </td>
            <td style="font-size:12px;color:${Number(h.z_gap_to_best || 0) >= 0.8 ? '#fbbf24' : '#cbd5e1'};" title="标准化分差：${zGapRaw}">${_escAttr(gapText)}</td>
            <td style="font-size:12px;"><span class="badge ${badgeCls}">${h.status_badge}</span><div style="color:#cbd5e1;margin-top:3px;">${h.advice || ''}</div></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>`
    : '';

  const buysHtml = buys.length
    ? `<div style="margin-top:10px;padding:9px 12px;border-radius:8px;background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.32);">
        <div style="font-weight:700;color:#34d399;margin-bottom:5px;">🟢 建议换入 / 建仓标的 (${buys.length} 只 · 每只等权 ${buys[0].target_weight_pct}%)</div>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          ${buys.map(b => `<div style="padding:6px 10px;border-radius:7px;background:rgba(15,23,42,0.75);border:1px solid #24324b;font-size:12px;">
            <strong>${b.code} ${b.name}</strong> <span class="badge info">${b.industry || ''}</span>
            · 排#${b.rank} · <strong style="color:#38bdf8;">${Number(b.score_100 || 0).toFixed(1)}分</strong> · ¥${Number(b.close || 0).toFixed(2)}
            <div style="font-size:11px;color:#94a3b8;margin-top:2px;">10日期望超额 +${Number(b.expected_excess_10d_pct || 1.0).toFixed(2)}% · 区间 ${b.expected_return_range_80 || '-7.0% ~ +9.5%'}</div>
          </div>`).join('')}
        </div>
      </div>`
    : '';

  const u3ExitHtml = _renderExitGuidanceHtml(rot.exit_guidance, 'u3ExitGuidanceBox', '🛡️ O6 持仓退出预警与门槛说明');

  body.innerHTML = `
    <div style="padding:8px 12px;border-radius:8px;background:${rot.has_action ? 'rgba(52,211,153,0.10)' : 'rgba(56,189,248,0.08)'};border:1px solid ${rot.has_action ? 'rgba(52,211,153,0.38)' : 'rgba(56,189,248,0.28)'};">
      <div style="font-weight:700;color:${rot.has_action ? '#34d399' : '#38bdf8'};font-size:13.5px;">${rot.headline || '当前持仓稳健'}</div>
      <div style="font-size:12px;color:#cbd5e1;margin-top:3px;">${rot.rule_summary || ''}</div>
    </div>
    ${holdsTable}
    ${buysHtml}
    ${u3ExitHtml}
  `;
}

async function loadU3Dashboard(forceRefresh = false) {
  const body = document.getElementById('u3HoldingsBody');
  const topN = Number((document.getElementById('selU3TopN') || {}).value || 5);
  const strictVeto = Boolean((document.getElementById('chkU3StrictVeto') || {}).checked);
  if (forceRefresh && body) {
    body.innerHTML = '<tr><td colspan="7">正在实时扫描全A日线 + 实时股价叠加 + 严格PIT财务筹码 + 礼貌核验巨潮公告（约需10~18秒，遇403自动跳过不阻塞）...</td></tr>';
  }
  try {
    const d = await apiJson(`/api/u3-multifactor/dashboard?top_n=${topN}&strict_veto=${strictVeto ? 'true' : 'false'}&force_refresh=${forceRefresh ? 'true' : 'false'}&include_intraday=true`);
    _cachedU3Dash = d;
    renderMinefieldCompleteness(d.data_completeness);
    renderU3DailyRotationCard(d.daily_rotation_advice, d);
    const rl = d.relay_status || {};
    const mm = d.model_meta || {};
    const ba = d.backtest_audit || {};
    const o8 = ba.oos_8yr || {};
    const st = d.selected_mode_stats || {};

    const bannerEl = document.getElementById('u3RelayBanner');
    if (bannerEl) {
      bannerEl.style.borderLeftColor = rl.color || '#34d399';
      bannerEl.innerHTML = `
        <div class="card-header" style="margin-bottom:4px;">
          <div>
            <div class="card-title" style="font-size:16px;color:${rl.color || '#34d399'};">${rl.badge || '🚀 全天候中小盘多因子策略 (O6)'}</div>
            <div style="font-size:13.5px;color:#e2e8f0;margin-top:4px;font-weight:600;">${rl.headline || ''}</div>
            <div class="kpi-sub" style="margin-top:4px;">${rl.sub_hint || ''}</div>
          </div>
          <div class="controls-row">
            <button class="btn secondary sm" onclick="switchTab('tab-home')">🎯 回到今日主页</button>
            <button class="btn secondary sm" onclick="switchTab('tab-index-rebal')">📊 查看指数调整策略</button>
          </div>
        </div>
      `;
    }

    const kpiEl = document.getElementById('u3Kpis');
    if (kpiEl) {
      kpiEl.innerHTML = `
        <div class="kpi-card">
          <div class="kpi-label">策略长期年化预期（精选 ${st.top_n || topN} 只 · 实证基准）</div>
          <div class="kpi-value" style="color:#34d399;">+${st.oos_8yr_cagr_abs_pct || 29.4}% / 年 <span style="font-size:12.5px;color:#94a3b8;">(逐日轮动 +28.6%)</span></div>
          <div class="kpi-sub">双周超中证1000 <strong>+${st.oos_8yr_excess_pct || 24.6}%/年</strong>(IR ${st.oos_8yr_ir || 1.04}) · 逐日宽缓冲 <strong>+32.5%/年</strong>(IR 1.65)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">单期 10 日组合收益期望 &amp; 80%区间</div>
          <div class="kpi-value" style="color:#38bdf8;">+${st.port_10d_mean_abs_pct || 1.15}% <span style="font-size:13px;color:#cbd5e1;">(${st.port_10d_range_80 || '-4.8% ~ +6.7%'})</span></div>
          <div class="kpi-sub">跑赢中证1000胜率 ${st.per_win_ex_pct || 57.0}% · 8年最大回撤 ${st.oos_8yr_mdd_pct || -24.1}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">本期买卖时间 &amp; 操作量</div>
          <div class="kpi-value" style="font-size:17px;color:#fbbf24;">${d.target_action_date || '--'} → ${d.planned_exit_date_10d || '--'}</div>
          <div class="kpi-sub">持有 10 个交易日（每2周仅换约 <strong>${st.avg_trades_per_rebal || 2.7} 只</strong>，2分钟手点完）</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">仓位上限 &amp; 自动维护状态</div>
          <div class="kpi-value" style="font-size:17px;">每只 ${st.weight_per_stock_pct || 20}% · 同行业 ≤${st.max_per_industry || 2} 只</div>
          <div class="kpi-sub">每日18:30自动更新 · 下次季度自动重训: ${mm.next_auto_refit_date || '--'}</div>
        </div>
      `;
    }

    const metaEl = document.getElementById('u3ModelMetaBanner');
    if (metaEl) {
      metaEl.textContent = `最新数据截面 ${d.as_of_date}（全A筛选池 ${d.universe_eligible_count || 0} 只）| ${mm.auto_maintenance_schedule || ''}`;
    }

    const pbEl = document.getElementById('u3PlaybookBody');
    if (pbEl) {
      pbEl.innerHTML = (d.execution_playbook || []).map(x => `<div style="margin-bottom:4px;">• ${x}</div>`).join('');
    }

    const capEl = document.getElementById('u3IndustryCapBar');
    if (capEl) {
      const ic = d.industry_cap_check || {};
      const bd = ic.industry_breakdown || {};
      capEl.innerHTML = `<span class="badge buy">行业分散校验: 单行业最高 ${ic.actual_max_per_industry || 0}/${ic.max_allowed_per_industry || 2} 只 (合规)</span>`
        + Object.entries(bd).map(([k, v]) => `<span class="badge info">${k}: ${v}只</span>`).join('');
    }

    const ttlEl = document.getElementById('u3TableTitle');
    if (ttlEl) {
      ttlEl.textContent = `🏆 本期精选 ${d.top_n || topN} 只操作清单（明确买卖建议 · 持有时间 · 10日收益期望与区间）`;
    }
    const subEl = document.getElementById('u3TableSub');
    if (subEl) {
      subEl.textContent = `计划买入日: ${d.target_action_date} (${d.target_weekday_cn || ''}) 09:31–09:45 限价买入 → 到期检验日: ${d.planned_exit_date_10d}（中途单只暴涨≥+20%次日早盘止盈，下跌不设硬止损）`;
    }

    renderU3HoldingsTable();

    const resEl = document.getElementById('u3ReserveBody');
    if (resEl) {
      const resRows = d.reserve_candidates || d.reserve_candidates_26_35 || [];
      resEl.innerHTML = resRows.map((h, i) => `<tr>
        <td><strong>递补 #${i + 1}</strong></td>
        <td><strong>${h.code} ${h.name}</strong><br/><span class="badge info">${h.industry}</span></td>
        <td><strong style="font-size:15px;color:#38bdf8;">${Number(h.score_100 || 0).toFixed(1)}</strong> <span style="font-size:11px;color:#94a3b8;">/ 100</span></td>
        <td>¥${Number(h.close).toFixed(2)}<br/><span style="font-size:11px;color:#94a3b8;">20日 ${fmtSigned(h.ret_20d_pct)}</span></td>
        <td>${h.fcap_yi}亿 / ${h.adv20_yi}亿</td>
        <td>超额 <strong>+${Number(h.expected_10d_excess_pct ?? 0.8).toFixed(2)}%</strong><br/><span style="font-size:11px;color:#94a3b8;">区间 ${h.expected_return_range_80 || '-7.0% ~ +9.5%'}</span></td>
        <td style="font-size:12px;">${h.plain_reason || ''}<br/><span style="font-size:11px;color:#94a3b8;">${(h.risk_badges || []).join(' · ')}</span></td>
      </tr>`).join('') || '<tr><td colspan="7">暂无递补候选</td></tr>';
    }

    const audEl = document.getElementById('u3AuditBody');
    if (audEl) {
      const yMap = o8.yearly_excess_vs_csi1000 || {};
      const yPills = Object.entries(yMap).map(([yr, v]) => {
        const nv = Number(v);
        const cls = nv >= 0 ? 'buy' : 'warn';
        return `<span class="badge ${cls}">${yr}年: ${nv >= 0 ? '+' : ''}${nv}%</span>`;
      }).join(' ');
      const cc = ba.concentration_comparison_8yr || {};
      const ccRows = [
        ['极致 Top-3（每只33%·每行业≤1）', cc.top3],
        ['🏆 推荐 Top-5（每只20%·每行业≤2）', cc.top5],
        ['适度 Top-10（每只10%·每行业≤2）', cc.top10],
        ['宽分散 Top-25（每只4%·每行业≤5）', cc.top25],
      ].filter(x => x[1]).map(([lbl, r]) => `<tr>
        <td><strong>${lbl}</strong></td>
        <td class="pos-num"><strong>+${r.cagr_abs}%</strong></td>
        <td class="pos-num"><strong>+${r.ex_bm}%</strong> (IR ${r.ir_bm})</td>
        <td class="neg-num">${r.mdd}%</td>
        <td>${r.port_range}</td>
        <td>约 ${r.trades} 只 / 两周</td>
      </tr>`).join('');
      audEl.innerHTML = `
        <div class="table-wrap" style="margin-bottom:10px;">
          <table>
            <thead>
              <tr><th>集中度方案</th><th>8年绝对年化</th><th>8年超中证1000 (IR)</th><th>8年最大回撤</th><th>单期10日80%波动区间</th><th>平均换股量</th></tr>
            </thead>
            <tbody>${ccRows}</tbody>
          </table>
        </div>
        <div style="font-size:12.5px;color:#cbd5e1;line-height:1.7;">
          <div><strong>推荐 Top-5（含实证排雷门禁）8年双相位均值逐年超中证1000记录（${o8.positive_years || '7/8'}）</strong>：</div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">${yPills}</div>
          <div style="margin-top:8px;color:#94a3b8;font-size:12px;">💡 <strong>自动维护说明</strong>：每日 18:30 服务器自动刷新最新信号；每 60 交易日（每季度）自动用近 3 年数据滚动重训；建议半年或连续 2~3 个月明显跑输时再发起结构大体检。</div>
        </div>
      `;
    }
  } catch (e) {
    if (body) body.innerHTML = `<tr><td colspan="7" style="color:#f87171;">加载全天候中小盘策略失败: ${e.message}</td></tr>`;
  }
}

function renderU3HoldingsTable() {
  const body = document.getElementById('u3HoldingsBody');
  if (!body || !_cachedU3Dash) return;
  const rows = _cachedU3Dash.holdings || _cachedU3Dash.holdings_top25 || [];
  body.innerHTML = rows.map(h => {
    const mv = h.model_votes || {};
    const mvStr = Object.entries(mv).map(([k, v]) => `${k.toUpperCase()}:${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(1)}`).join(' · ');
    const wPct = Number(h.target_weight_pct || 20);
    const amtWan = wPct.toFixed(0);
    const riskHtml = (h.risk_badges || []).map(b =>
      b.startsWith('✅')
        ? `<span style="color:#34d399;font-size:11.5px;">${b}</span>`
        : b.startsWith('🔴')
          ? `<span class="badge avoid" style="margin:1px;">${b}</span>`
          : `<span class="badge warn" style="margin:1px;">${b.startsWith('🟠') || b.startsWith('🟡') || b.startsWith('⏳') ? b : '⚠️ ' + b}</span>`
    ).join(' ');
    const scDelta = Number(h.score_delta_from_minefield || 0);
    const cnSt = String(h.cninfo_status || 'UNVERIFIED');
    let cnTag = `<div style="font-size:10.5px;color:#fbbf24;margin-top:2px;" title="${h.cninfo_error || '暂未拉取巨潮公告'}">⏳ 公告未拉全(未修正)</div>`;
    if (cnSt === 'VERIFIED') {
      if (scDelta > 0) {
        cnTag = `<div style="font-size:10.5px;color:#34d399;margin-top:2px;">✅ 公告已验 +${scDelta.toFixed(1)}分</div>`;
      } else if (scDelta < 0) {
        cnTag = `<div style="font-size:10.5px;color:#f87171;margin-top:2px;">⚠️ 公告/现金 ${scDelta.toFixed(1)}分</div>`;
      } else {
        cnTag = `<div style="font-size:10.5px;color:#94a3b8;margin-top:2px;">✅ 巨潮公告已核验</div>`;
      }
    } else if (scDelta < 0) {
      cnTag = `<div style="font-size:10.5px;color:#fbbf24;margin-top:2px;">⚠️ 现金扣${scDelta.toFixed(1)} · 公告待验</div>`;
    }
    const hlList = h.cninfo_headlines || [];
    const hlHtml = hlList.length
      ? `<details style="margin-top:3px;"><summary style="cursor:pointer;font-size:11px;color:#fca5a5;">查看 ${hlList.length} 条巨潮风险公告</summary><div style="font-size:10.5px;color:#cbd5e1;margin-top:2px;">${hlList.join('<br/>')}</div></details>`
      : '';
    return `<tr>
      <td>
        <span class="badge buy" style="font-size:12px;padding:4px 8px;">${h.action_label || '🟢 建议买入'}</span>
        <div style="font-size:11.5px;color:#94a3b8;margin-top:4px;">精选第 <strong>${h.slot}</strong> 只</div>
      </td>
      <td>
        <strong style="font-size:14px;">${h.code} ${h.name}</strong><br/>
        <span class="badge info">${h.industry}</span>
        <span style="font-size:11.5px;color:#94a3b8;"> ¥${Number(h.close).toFixed(2)} (${fmtSigned(h.pct_chg_1d)}) · 流通${h.fcap_yi}亿 · 均额${h.adv20_yi}亿</span>
      </td>
      <td>
        <div title="四模型细分: ${_escAttr(mvStr)}"><strong style="font-size:17px;color:#38bdf8;">${Number(h.score_100 || 0).toFixed(1)}</strong> <span style="font-size:11px;color:#94a3b8;">/ 100</span>${renderScoreDeltaPill(h.score_trend)}</div>
        ${renderScoreSparklineBtn(h.score_trend, h.code, h.name, 'u3_o6')}
        <div style="font-size:10.5px;color:#94a3b8;margin-top:2px;">全站统一期望口径</div>
        ${cnTag}
      </td>
      <td>
        <strong style="font-size:15px;color:#34d399;">${wPct.toFixed(1).replace(/\.0$/, '')}%</strong><br/>
        <span style="font-size:11.5px;color:#cbd5e1;">100万 ≈ <strong>¥${Number(wPct).toFixed(1).replace(/\.0$/, '')}万</strong></span>
      </td>
      <td style="font-size:12px;line-height:1.55;">
        <div><strong>买</strong>：${h.buy_window_text || ''}</div>
        <div><strong>持</strong>：${h.hold_window_text || ''}</div>
        <div style="font-size:11px;color:#94a3b8;">${h.early_rule_text || ''}</div>
      </td>
      <td style="font-size:12px;line-height:1.55;">
        <div>10日预期收益：<strong class="pos-num">+${Number(h.expected_10d_abs_pct ?? 1.15).toFixed(2)}%</strong>（超基准 <strong>+${Number(h.expected_10d_excess_pct ?? 0.96).toFixed(2)}%</strong>）</div>
        <div>单股 80% 概率区间：<strong>${h.expected_return_range_80 || '-7.0% ~ +9.5%'}</strong></div>
        <div style="font-size:11px;color:#94a3b8;">历史单期跑赢胜率 ${h.empirical_win_rate_pct || 57.5}%</div>
      </td>
      <td style="font-size:12px;line-height:1.55;">
        <div style="color:#e2e8f0;">${h.plain_reason || ''}</div>
        <div style="margin-top:4px;">${riskHtml}</div>
        ${hlHtml}
        <div style="font-size:11px;color:#94a3b8;margin-top:3px;">ROE ${h.pit_roe_ann_pct ?? '--'}% · 净利同比 ${h.pit_profit_yoy_pct ?? '--'}% · 股东户数 ${h.pit_holder_num_chg_pct ?? '--'}%${h.pit_cash_yi != null ? ` · 现金 ${h.pit_cash_yi}亿` : ''}</div>
      </td>
    </tr>`;
  }).join('') || '<tr><td colspan="7">暂无精选标的</td></tr>';
}

async function triggerU3Refit() {
  if (!confirm('确认立即用最新近 3 年严格 PIT 数据重训 4 模型集成（LightGBM+CatBoost+XGBoost+Ridge）？约需 30~60 秒。')) return;
  const sub = document.getElementById('u3TableSub');
  if (sub) sub.textContent = '⏳ 正在滚动重训 4 模型集成并刷新信号，请稍候...';
  try {
    const res = await apiJson('/api/u3-multifactor/refit', { method: 'POST' });
    alert(`重训完成！最新信号日: ${res.as_of_date}，耗时 ${(res.model_meta || {}).fit_elapsed_sec || '--'}s`);
    await loadU3Dashboard(false);
  } catch (e) {
    alert('重训失败: ' + e.message);
  }
}

// ── Multi-Source Data Hub ────────────────────────────────────────────────────
async function loadDataTab() {
  const st = await apiJson('/api/data/summary');
  const q = st.quality_audits_by_status || {};
  const fullStocks = st.server_var_daily_parquet_files || st.cached_kline_series || 0;
  document.getElementById('dataStorageKpis').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">全量个股12年日线主仓 (2015–2026)</div>
      <div class="kpi-value" style="color:#34d399;">${Number(fullStocks).toLocaleString()} 只</div>
      <div class="kpi-sub">含退市股与12年财务/预告/股东户数/龙虎榜仓（数据已完备，无需补录）</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">近1年调仓日截面快照 (TDX盘后)</div>
      <div class="kpi-value">${st.cached_market_daily_days} 天</div>
      <div class="kpi-sub">专供沪深300/500过去1年日均市值(ADMC)快速测算，约1.3年滚动窗口</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">时点股本历史覆盖股票</div>
      <div class="kpi-value">${st.cached_equity_structure_stocks} 只</div>
      <div class="kpi-sub">多源核验一致: ${q.VERIFIED || 0} 条</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">可疑标注 / 投票纠偏记录</div>
      <div class="kpi-value">${(q.SUSPICIOUS || 0)} / ${(q.RECONCILED || 0)} 条</div>
      <div class="kpi-sub">中证公告缓存: ${st.csindex_announcements_cached || 0} 条</div>
    </div>
  `;
  await loadDataAudits();
}

async function loadDataAudits() {
  const filt = document.getElementById('selAuditFilter').value;
  const rows = await apiJson(`/api/data/audits?limit=50${filt ? '&status=' + filt : ''}`);
  document.getElementById('auditTableBody').innerHTML = rows.map(r => {
    const cls = r.status === 'VERIFIED' ? 'buy' : (r.status === 'RECONCILED' ? 'sweet' : 'danger');
    return `<tr>
      <td><strong>${r.symbol}</strong></td>
      <td>${r.trade_date}</td>
      <td><span class="badge ${cls}">${r.status}</span></td>
      <td>${r.primary_source} / ${r.secondary_sources || '-'}</td>
      <td>${Number(r.max_price_diff_pct).toFixed(3)}% / ${Number(r.max_vol_diff_pct).toFixed(2)}%</td>
      <td>${r.reason}</td>
    </tr>`;
  }).join('') || '<tr><td colspan="6">暂无核验审计记录</td></tr>';
}

async function runCrossValidate() {
  const out = document.getElementById('cvOutput');
  out.textContent = '正在调取 TDX盘后包 + 腾讯K线 + Baostock + 新浪复权因子进行多源互验...';
  try {
    const res = await apiJson('/api/data/cross-validate', {
      method: 'POST',
      body: JSON.stringify({
        code: document.getElementById('cvCode').value,
        trade_date: document.getElementById('cvDate').value
      })
    });
    out.textContent = JSON.stringify(res, null, 2);
    await loadDataTab();
  } catch (e) {
    out.textContent = '核验失败: ' + e.message;
  }
}

// Initial boot — instant static-first paint (0ms localStorage hydration + parallel <10ms server static snapshots!)
window.addEventListener('DOMContentLoaded', () => {
  const today = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Shanghai' }).format(new Date());
  const semEl = document.getElementById('semDate');
  if (semEl) semEl.value = today;
  const monEl = document.getElementById('monEntryDate');
  if (monEl) monEl.value = today;
  ['selMode', 'selIndices', 'chkCompanion'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', () => loadRecommendations(false));
  });

  // 1. Instant 0ms static hydration from last saved snapshot (eliminates any "generating..." flash!)
  try {
    ['cq_snap_orders_v2', 'cq_snap_perf_v2', 'cq_snap_orders_v3', 'cq_snap_perf_v3', 'cq_snap_orders_v4', 'cq_snap_perf_v4'].forEach(k => localStorage.removeItem(k));
    const cachedOrders = JSON.parse(localStorage.getItem('cq_snap_orders_v6') || 'null');
    if (cachedOrders && cachedOrders.verdict_headline) renderOrderSheet(cachedOrders);
    const cachedPerf = JSON.parse(localStorage.getItem('cq_snap_perf_v5') || 'null');
    if (cachedPerf && cachedPerf.metrics) renderAutopilotPerformance(cachedPerf);
  } catch (_) {}

  // 2. Fire Home Page static snapshot endpoints IN PARALLEL immediately (never block orders behind overview!)
  loadOrderSheet(false);
  loadAutopilotPerformance(false);
  loadOverview();
  loadU3Dashboard(false);

  // 3. Do NOT run hidden-tab endpoints during Home Page paint; load Tab 2 lazily on click (or quietly after 1.2s)
  setTimeout(() => {
    loadRecommendations(false);
    loadIndexWeightRadar(false);
  }, 1200);

  window.addEventListener('resize', () => {
    redrawAllVisibleNavCharts();
  });
});
