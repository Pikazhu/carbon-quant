/* CarbonQuant V2 — Architectural Paper & Ink Frontend */

let _v2Orders = null;
let _v2Perf = null;
let _v2Overview = null;
let _v2RecBundle = null;
let _v2Recs = [];
let _v2DisplayedRecs = [];
let _v2RecStrategyFilter = 'ALL';
let _v2OfficialFlows = null;
let _v2HkRadar = null;
let _v2HkCands = [];
let _v2IpoRadar = null;
let _v2IpoCands = [];
let _v2U3Dash = null;
let _v2U3Buys = [];
let _v2U3Reserves = [];
let _v2U3TopN = 5;
let _v2LedgerTrack = 'combined';
let _v2ChartView = 'all';
let _v2TabFetchedAt = {};
let _v2IncludeOptIpo = true;
try {
  if (localStorage.getItem('cq_include_ipo_v2') === '0') _v2IncludeOptIpo = false;
} catch (_) {}

const _esc = s => String(s || '')
  .replace(/&/g, '&amp;')
  .replace(/"/g, '&quot;')
  .replace(/'/g, '&#39;')
  .replace(/</g, '&lt;');

const EVENT_TYPE_CN = {
  FRESH_CSI300_ADD: '沪深300 新进备选',
  FRESH_CSI500_ADD: '中证500 新进备选',
  FRESH_CSI1000_ADD: '中证1000 新进备选',
  PROMOTION_500_TO_300: '中证500 晋升沪深300',
  PROMOTION_1000_TO_500: '中证1000 晋升中证500',
  STAR50_ADD: '科创50 季调新进',
  CHINEXT_ADD: '创业板指 半年新进',
  CSI300_ADD: '沪深300 正式新纳入',
  CSI500_ADD: '中证500 正式新纳入',
  CSI1000_ADD: '中证1000 正式新纳入',
  HSTECH_WEIGHT_CAP: '恒科 8% 权重重置',
  HSTECH_ADD: '恒生科技新纳入 (港股通)',
  HSTECH_WEIGHT_CAP_UP: '恒科 8% 上限回补增配',
  HSTECH_WEIGHT_CAP_WATCH: '恒科 8% 回补预监测',
  BUYBACK_EVENT: '注销式/护盘回购',
  DIVIDEND_FCF: '高分红自由现金流',
  PEAD_SURPRISE: '业绩超预期跳空',
  CHIP_CONCENTRATION: '筹码季度趋中',
  FUTURES_BASIS: '股指期现套利日历',
  CALENDAR_BETA_ETF: '日历宽基效应 ETF',
  U3_O6_PICK: '全天候中小盘 O6 精选',
  IPO_6M_INST_LOCKUP_CLEARING: '6个月网下机构解禁出清',
  IPO_NEAR_ISSUE_WASHOUT: '次新破发/近发行价缩量洗盘',
  IPO_6M_LOCKUP_WATCH: '6个月机构解禁观察哨',
  IPO_NEAR_ISSUE_WATCH: '破发缩量潜伏观察哨',
};

const STATUS_CN = {
  VALIDATED_CHAMPION: '核心主力策略',
  VALIDATED_CORE: '核心实证有效',
  VALIDATED: '实证有效',
  VALIDATED_RESEARCH: '实证有效(辅助)',
  VALIDATED_YEAR_ROUND: '全天候有效',
  VALIDATED_SATELLITE: '卫星有效策略',
  VALIDATED_SEASONAL: '季节窗口有效',
  VALIDATED_OPTIONAL_SATELLITE: '正交盲区卫星',
  VALIDATED_COMPANION: '日常补充策略',
  VALIDATED_BENCHMARK: '基准对照',
  WEAK_DEMOTED: '已自动冻结(仅观察)',
  UNVERIFIED_SATELLITE: '样本不足(仅观察)',
  WATCH_ONLY: '仅观察控风险',
  CONSOLIDATE_NEEDED: '样本待补',
};

const STRATEGY_LABEL_CN = {
  csi_index_rebalance: '沪深300 / 中证500 半年度调仓',
  csi1000_rebalance_flow: '中证1000 纯新进调仓',
  index_weight_adjust: '沪深300/500 分散解禁靠档上调',
  star50_chinext_rebal: '科创50 / 创业板指调仓',
  hstech_weight_cap: '港股通恒生科技季检调权',
  u3_midsmall_multifactor: '全天候中小盘多因子 O6',
  ipo_subnew_contrarian: '注册制新股次新反转',
  calendar_style_rotation: '法定披露日历·宽基 ETF 轮动',
  dividend_fcf_quality: '红利自由现金流低波多因子',
  pead_earnings_drift: '财报超预期跳空漂移',
  chip_concentration: '股东户数骤降(已冻结)',
  cross_sectional_momentum: '低波趋势多因子(已冻结)',
  share_buyback_event: '回购注销事件(已冻结)',
  pv_rebalance_ml: '调仓量价ML实验(已冻结)',
};

function mapStrategyLabelCn(sid) {
  const k = String(sid || '');
  return STRATEGY_LABEL_CN[k] || k;
}

const HARVEST_MODE_CN = {
  E2_E1_FRONT_HARVEST: '到期策略：E-2~E-1 提前逢高兑现',
  E0_CLOSING_AUCTION_SNIPE: '到期策略：E-0 14:57 尾盘竞价交割',
};

const HARVEST_MODE_SHORT_CN = {
  E2_E1_FRONT_HARVEST: 'E-2~E-1 提前逢高兑现',
  E0_CLOSING_AUCTION_SNIPE: 'E-0 14:57 尾盘竞价交割',
};

function mapEventCn(ev) {
  const k = String(ev || '');
  return EVENT_TYPE_CN[k] || k.replace(/_/g, ' ');
}

function mapStatusCn(st) {
  const k = String(st || '');
  return STATUS_CN[k] || k;
}

function mapHarvestCn(hm) {
  const k = String(hm || '');
  return HARVEST_MODE_CN[k] || '';
}

function mapHarvestShortCn(hm) {
  const k = String(hm || '');
  return HARVEST_MODE_SHORT_CN[k] || '';
}

function shouldShowInlineCatchup(txt) {
  const s = String(txt || '').trim();
  if (!s) return false;
  return s.includes('临近兑现收割窗');
}

function renderRiskTierBadge(code, label) {
  const txt = String(label || '').trim();
  if (!txt) return '';
  let cls = 'balanced';
  if (code === 'LOW_VOL_STEADY') cls = 'steady';
  else if (code === 'HIGH_BETA_AGGRESSIVE') cls = 'highvol';
  return `<span class="risk-badge ${cls}">${_esc(txt)}</span>`;
}

function _ccySymbol(item) {
  if (!item) return '¥';
  const m = String(item.market || '');
  const c = String(item.code || '').toUpperCase();
  return (m === 'HK' || m === 'HK_CONNECT' || c.endsWith('.HK')) ? 'HK$' : '¥';
}

function fmtSigned(val, suffix = '%') {
  const n = Number(val || 0);
  const cls = n > 0 ? 'up-num' : (n < 0 ? 'down-num' : '');
  const sign = n > 0 ? '+' : '';
  return `<span class="tnum ${cls}">${sign}${n.toFixed(2)}${suffix}</span>`;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  });
  if (!resp.ok) {
    const txt = await resp.text();
    throw new Error(txt || resp.statusText);
  }
  return await resp.json();
}

// ── Scroll Masthead Separation ──
window.addEventListener('scroll', () => {
  const mh = document.getElementById('v2Masthead');
  if (mh) mh.classList.toggle('scrolled', window.scrollY > 8);
}, { passive: true });

// ── Tab Switching ──
function switchV2Tab(tabId) {
  document.querySelectorAll('.nav-link').forEach(b => {
    const active = b.dataset.tab === tabId;
    b.classList.toggle('active', active);
    if (active && typeof b.scrollIntoView === 'function') {
      b.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
    }
  });
  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === tabId);
  });
  const isFresh = (Date.now() - (_v2TabFetchedAt[tabId] || 0)) < 30000;
  if (tabId === 'tab-home') {
    if (!isFresh || !_v2Orders || !_v2Perf) {
      Promise.all([loadV2Orders(false), loadV2Performance(false)]).then(() => {
        _v2TabFetchedAt['tab-home'] = Date.now();
      });
    }
  } else if (tabId === 'tab-index-rebal') {
    if (!isFresh || !_v2Overview || !_v2Recs.length || !_v2OfficialFlows || !_v2HkRadar) {
      Promise.all([
        loadV2Overview(),
        loadV2Recommendations(false),
        loadV2OfficialFlows(false),
        loadV2HkConnectRadar(false),
        loadV2Accuracy(false),
      ]).then(() => {
        _v2TabFetchedAt['tab-index-rebal'] = Date.now();
      });
    }
    if (!_v2Perf) loadV2Performance(false);
    else renderV2PerfCharts(_v2Perf);
  } else if (tabId === 'tab-u3-o6') {
    if (!isFresh || !_v2U3Dash) {
      loadV2U3Dashboard(false).then(() => {
        _v2TabFetchedAt['tab-u3-o6'] = Date.now();
      });
    }
    if (!_v2Perf) loadV2Performance(false);
    else renderV2PerfCharts(_v2Perf);
  } else if (tabId === 'tab-ipo-subnew') {
    syncV2OptIpoControls();
    if (!isFresh || !_v2IpoRadar) {
      loadV2IpoRadar(false).then(() => {
        _v2TabFetchedAt['tab-ipo-subnew'] = Date.now();
      });
    }
  } else if (tabId === 'tab-ops') {
    if (!isFresh) {
      loadV2OpsTab(false);
    }
  }
  requestAnimationFrame(() => redrawAllV2Charts());
}

document.querySelectorAll('.nav-link').forEach(btn => {
  btn.addEventListener('click', () => {
    switchV2Tab(btn.dataset.tab);
    window.scrollTo(0, 0);
  });
});

function openV2ModalById(id) {
  const m = document.getElementById(id);
  if (!m) return;
  m.classList.add('open');
  document.body.classList.add('modal-open');
}

function closeV2Modal(id) {
  const m = document.getElementById(id);
  if (m) m.classList.remove('open');
  if (!document.querySelector('.modal-backdrop.open')) {
    document.body.classList.remove('modal-open');
  }
}

document.addEventListener('keydown', ev => {
  if (ev.key === 'Escape') {
    document.querySelectorAll('.modal-backdrop.open').forEach(m => m.classList.remove('open'));
    document.body.classList.remove('modal-open');
  }
});

function renderScoreDeltaInline(trend) {
  if (!trend || Number(trend.points_count || 0) < 2) return '';
  const d1 = Number(trend.score_delta_1d ?? trend.score_delta_prev ?? 0);
  const dSpan = Number(trend.score_delta_span ?? 0);
  const showD = Math.abs(d1) >= 0.05 ? d1 : dSpan;
  const cls = showD >= 0.15 ? 'up-num' : (showD <= -0.15 ? 'down-num' : '');
  const arrow = showD >= 0.15 ? '↑' : (showD <= -0.15 ? '↓' : '');
  const sign = showD > 0 ? '+' : '';
  return `<span class="delta-text tnum ${cls}" title="较前日评分变动">${arrow}${sign}${showD.toFixed(1)}</span>`;
}

function renderScoreHistoryTrigger(trend, code, name, group = 'index_rebalance') {
  const cnt = trend && Number(trend.points_count || 0);
  const lbl = cnt >= 2 ? `评分轨迹 (${cnt}点)` : '评分轨迹';
  return `<div><button type="button" class="text-action" style="font-size:13px;" onclick="openV2ScoreHistModal('${_esc(code)}','${_esc(name)}','${_esc(group)}')">${lbl}</button></div>`;
}

function buildMobileDecisionCard(cfg) {
  const tone = cfg.tone || 'hold';
  const hasScore = cfg.score !== null && cfg.score !== undefined && cfg.score !== '--' && !Number.isNaN(Number(cfg.score));
  const scoreVal = hasScore ? Number(cfg.score).toFixed(1) : '--';
  const deltaHtml = cfg.scoreTrend ? renderScoreDeltaInline(cfg.scoreTrend) : '';
  const scoreInner = `
    <div class="m-score-main">
      <span class="m-score-num">${scoreVal}</span>${hasScore ? '<span class="m-score-denom">/100</span>' : ''}${deltaHtml}
    </div>
    <div class="m-score-meta">${_esc(cfg.scoreMeta || (cfg.scoreGroup ? '统一口径 · 轨迹 ›' : '全站统一口径'))}</div>
  `;
  const scoreBlock = cfg.scoreGroup
    ? `<button type="button" class="m-score-btn" onclick="openV2ScoreHistModal('${_esc(cfg.code)}','${_esc(cfg.name)}','${_esc(cfg.scoreGroup)}')">${scoreInner}</button>`
    : (hasScore ? `<div class="m-score-box">${scoreInner}</div>` : '');

  const barHtml = (cfg.actionLabel || cfg.posNote || cfg.barRightHtml) ? `
    <div class="m-card-bar">
      <div class="m-card-bar-left">
        ${cfg.actionLabel ? `<span class="status-cell ${_esc(cfg.actionCls || 'info')}">${_esc(cfg.actionLabel)}</span>` : ''}
        ${cfg.posNote ? `<span class="m-card-pos-amt">${_esc(cfg.posNote)}</span>` : ''}
      </div>
      ${cfg.barRightHtml ? `<div class="m-card-bar-right">${cfg.barRightHtml}</div>` : ''}
    </div>
  ` : '';

  const gridHtml = (cfg.leftValueHtml || cfg.rightValueHtml || cfg.leftTitle || cfg.rightTitle) ? `
    <div class="m-card-grid">
      <div class="m-kv">
        <div class="m-kv-lbl">${_esc(cfg.leftLabel || '时间与退出窗')}</div>
        <div class="m-kv-val">${cfg.leftValueHtml || _esc(cfg.leftTitle || '--')}</div>
        ${cfg.leftSub ? `<div class="m-kv-sub">${cfg.leftSub}</div>` : ''}
      </div>
      <div class="m-kv">
        <div class="m-kv-lbl">${_esc(cfg.rightLabel || '单期预期与区间')}</div>
        <div class="m-kv-val">${cfg.rightValueHtml || _esc(cfg.rightTitle || '--')}</div>
        ${cfg.rightSub ? `<div class="m-kv-sub">${cfg.rightSub}</div>` : ''}
      </div>
    </div>
  ` : '';

  const tagsHtml = (cfg.warnTagsHtml) ? `<div class="m-card-tags">${cfg.warnTagsHtml}</div>` : '';
  const footHtml = (cfg.reasonText || cfg.detailOnClick) ? `
    <div class="m-card-foot">
      <div class="m-card-reason">${_esc(cfg.reasonText || '')}</div>
      ${cfg.detailOnClick ? `<button type="button" class="m-detail-btn" onclick="${cfg.detailOnClick}">${_esc(cfg.detailLabel || '依据拆解 ›')}</button>` : ''}
    </div>
  ` : '';

  return `<article class="m-card tone-${_esc(tone)}">
    <div class="m-card-top">
      <div class="m-card-ident">
        <div class="m-card-title-row">
          <span class="m-card-title tnum">${_esc(cfg.code || '')} ${_esc(cfg.name || '')}</span>
          ${cfg.riskBadgeHtml || ''}
        </div>
        ${cfg.subLine ? `<div class="m-card-sub tnum">${cfg.subLine}</div>` : ''}
      </div>
      ${scoreBlock}
    </div>
    ${barHtml}
    ${gridHtml}
    ${tagsHtml}
    ${footHtml}
  </article>`;
}

// ── Shared Exit & Risk Guidance Renderer ──
function buildExitGuidanceHtml(eg, boxId, title) {
  if (!eg || !eg.status_code) {
    return `<div id="${boxId}" class="exit-strip status-clear"><div class="exit-head"><span class="exit-title">${_esc(title)}</span><span class="exit-headline">当前持仓稳健，暂无触发退出条件</span></div></div>`;
  }
  const stCls = eg.status_code === 'ACTION_EXIT' ? 'status-exit' : (eg.status_code === 'CAUTION_WATCH' ? 'status-watch' : 'status-clear');
  const exits = Array.isArray(eg.immediate_exits) ? eg.immediate_exits : [];
  const warns = Array.isArray(eg.warning_watch) ? eg.warning_watch : [];
  const downs = Array.isArray(eg.downgraded_candidates) ? eg.downgraded_candidates : [];
  const rules = Array.isArray(eg.exit_rules_summary) ? eg.exit_rules_summary : [];
  const u3Al = eg.u3_independent_alert || null;

  const cleanTxt = s => String(s || '').replace(/[\u{1F300}-\u{1FAFF}✅⚠️🔴🟡🟢💧🎯📉⏰🛡️🚀]/gu, '').trim();

  const exitsHtml = exits.length ? `<div class="exit-list">${exits.map(e => {
    const eScoreHtml = (e.quant_score !== undefined && e.quant_score !== null)
      ? ` · <span class="tnum">评分 ${Number(e.quant_score).toFixed(1)}/100</span>`
      : '';
    return `
    <div class="exit-row">
      <div><strong>${_esc(e.code)} ${_esc(e.name)}</strong> · <span class="up-num">${_esc(cleanTxt(e.badge || e.action_label || '卖出退出'))}</span>${eScoreHtml} · ${_esc(e.timing || '')}</div>
      <div class="cell-sub">${_esc(e.reason || '')}</div>
      ${e.replacement_text ? `<div class="cell-sub" style="color:var(--accent);">${_esc(e.replacement_text)}</div>` : ''}
      ${e.settlement_note ? `<div class="cell-sub">${_esc(cleanTxt(e.settlement_note))}</div>` : ''}
    </div>
  `;
  }).join('')}</div>` : '';

  const warnsHtml = warns.length ? `<div class="exit-list">${warns.map(w => `
    <div class="exit-row">
      <div><strong>${_esc(w.code)} ${_esc(w.name)}</strong> · <span style="color:var(--warn-ink);font-weight:600;">${_esc(cleanTxt(w.badge || '边界提示'))}</span></div>
      <div class="cell-sub">${_esc(w.note || '')}</div>
    </div>
  `).join('')}</div>` : '';

  const u3NoteHtml = u3Al
    ? `<div class="exit-row" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
        <span><strong>全天候中小盘 O6 独立提示：</strong>${_esc(cleanTxt(u3Al.headline || ''))}</span>
        <button type="button" class="text-action" onclick="switchV2Tab('tab-u3-o6')">前往 O6 页面查看</button>
      </div>`
    : '';

  const downsHtml = downs.length
    ? `<details style="margin-top:10px;">
        <summary style="cursor:pointer;font-size:13px;color:var(--ink-secondary);font-weight:600;">查看因风险降级移出推荐池的标的 (${downs.length} 只)</summary>
        <div class="exit-list">${downs.map(d => `
          <div class="exit-row"><strong>${_esc(d.code)} ${_esc(d.name)}</strong> (${Number(d.score || 0).toFixed(1)} 分): ${_esc(d.reason || '')}</div>
        `).join('')}</div>
      </details>`
    : '';

  const rulesHtml = rules.length
    ? `<ul class="exit-rules">${rules.map(r => `<li>${_esc(r)}</li>`).join('')}</ul>`
    : '';

  return `<div id="${boxId}" class="exit-strip ${stCls}">
    <div class="exit-head">
      <span class="exit-title">${_esc(title)}</span>
      <span class="exit-headline">${_esc(cleanTxt(eg.headline || ''))}</span>
    </div>
    ${exitsHtml}
    ${warnsHtml}
    ${u3NoteHtml}
    ${downsHtml}
    ${rulesHtml}
  </div>`;
}

// ── Tab 1: Home Orders & Metrics ──
function renderV2HomeMetrics() {
  const el = document.getElementById('v2HomeMetrics');
  if (!el) return;
  const p = _v2Perf;
  const m = (p && p.metrics) || {};
  const tracks = (p && p.tracks) || {};
  const idxM = (tracks.index_rebalance && tracks.index_rebalance.metrics) || {};
  const u3M = (tracks.u3_all_weather && tracks.u3_all_weather.metrics) || {};
  const exp = (p && p.strategy_expectations) || (_v2Orders && _v2Orders.strategy_expectations) || {};
  const expC = exp.combined || {};
  const expU3 = exp.u3_all_weather || {};

  const navVal = m.current_nav !== undefined ? Number(m.current_nav).toFixed(4) : '--';
  const totRet = p ? fmtSigned(m.total_return_pct) : '--';
  const exHs = p ? fmtSigned(m.excess_return_pct) : '--';
  const exSh = p ? fmtSigned(m.excess_sh_return_pct ?? (Number(m.total_return_pct || 0) - Number(m.sh_index_return_pct || 0))) : '--';
  const idxRet = tracks.index_rebalance ? fmtSigned(idxM.total_return_pct) : '--';
  const idxEx = tracks.index_rebalance ? fmtSigned(idxM.excess_return_pct) : '--';
  const u3Ret = tracks.u3_all_weather ? fmtSigned(u3M.total_return_pct) : '--';
  const u3Ex1k = tracks.u3_all_weather ? fmtSigned(u3M.excess_1000_return_pct) : '--';

  el.innerHTML = `
    <div class="metric-cell">
      <div class="metric-label">整体主账户累计净值与收益</div>
      <div class="metric-value">${navVal} (${totRet})</div>
      <div class="metric-detail">起始 ${(p && p.inception_date) || '--'} · 沪深 300 ${p ? fmtSigned(m.hs300_return_pct) : '--'} · 最大回撤 ${Number(m.max_drawdown_pct ?? 0).toFixed(2)}%</div>
      <div class="metric-expect">长期年化预期：绝对 ${expC.annual_abs_label || '+28% ~ +34% / 年'} · 超沪深 300 ${expC.annual_excess_label || '+30% ~ +35% / 年'}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">整体相对双基准超额</div>
      <div class="metric-value">${exHs}</div>
      <div class="metric-detail">相对沪深 300 超额 · 相对上证指数 ${exSh}</div>
      <div class="metric-expect">已平仓胜率 ${m.closed_win_rate_pct !== null && m.closed_win_rate_pct !== undefined ? Number(m.closed_win_rate_pct).toFixed(1) + '%' : '待首个调仓周期兑现'}</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">指数调整策略 (独立账户)</div>
      <div class="metric-value">${idxRet} (超 ${idxEx})</div>
      <div class="metric-detail">纯事件窗口仓位 ${Number(idxM.invested_pct ?? 0).toFixed(0)}% · 每年仅出手约 35 天</div>
      <div class="metric-expect">全年落袋超额 +8%~+12% (持仓期年化速度 +55%~+75%)</div>
    </div>
    <div class="metric-cell">
      <div class="metric-label">全天候中小盘 O6 (独立账户)</div>
      <div class="metric-value">${u3Ret} (超中证1000 ${u3Ex1k})</div>
      <div class="metric-detail">一直跟买 Top-5 · 仓位 ${Number(u3M.invested_pct ?? 0).toFixed(0)}% · vs 沪深300 ${tracks.u3_all_weather ? fmtSigned(u3M.excess_return_pct) : '--'}</div>
      <div class="metric-expect">长期年化预期：绝对 ${expU3.annual_abs_label || '+28.6%~+29.4%/年'} · 超中证 1000 ${expU3.annual_excess_label || '+24.6%~+32.5%/年'}</div>
    </div>
  `;
}

function renderV2Orders(os) {
  _v2Orders = os;
  const hv = document.getElementById('v2HomeVerdict');
  const meta = document.getElementById('v2OrdersMeta');
  const sheet = document.getElementById('v2HomeOrdersSheet');
  const exitBox = document.getElementById('v2HomeExitBox');
  const freshBtn = document.getElementById('v2BtnFreshTop4Inline');
  if (!os || !sheet) return;

  const tc = os.trading_context || {};
  const cs = os.cash_summary || {};
  const sells = os.sell_orders || [];
  const buys = os.buy_orders || [];
  const holds = os.hold_positions || [];
  const fresh4 = os.fresh_top4_plan || [];
  const locks = cs.active_cash_locks || [];

  const cleanTitle = String(os.verdict_headline || '今日操作指令').replace(/[\u{1F300}-\u{1FAFF}🎯🟢🟡🔴🔵✅]/gu, '').trim();
  const cleanSummary = String(os.summary_line || '').replace(/[\u{1F300}-\u{1FAFF}]/gu, '').trim();

  if (hv) {
    const offNote = os.is_official_confirmed ? '中证官方名单已确认，停止猜概率，按剩余赔率与被动资金买盘排序（最多 4 只，看好的老持仓可直接加仓）。' : (tc.reopen_hint || '');
    hv.innerHTML = `
      <div class="verdict-main">
        <h1 class="verdict-h1">${_esc(cleanTitle)}</h1>
        <p class="verdict-sub">${_esc(cleanSummary)}${offNote ? ` <span class="desk-inline">${_esc(offNote)}</span>` : ''}</p>
      </div>
      <div class="verdict-links">
        ${fresh4.length ? `<button type="button" class="text-action" onclick="openV2FreshTop4Modal()">空仓参考 4 只方案</button>` : ''}
        <button type="button" class="text-action" onclick="openV2InfoModal()">规则与运行状态</button>
      </div>
    `;
  }
  if (freshBtn) freshBtn.style.display = fresh4.length ? 'inline-block' : 'none';
  if (meta) {
    meta.textContent = `执行后总仓位 ${cs.invested_after_pct ?? 0}% · A 股可用现金 ${cs.ashare_available_cash_after_pct ?? 100}% · 下个关键节点：${os.next_milestone || '--'}`;
  }

  let html = '';

  if (sells.length) {
    const sellCardsHtml = sells.map((s, idx) => {
      const ccy = _ccySymbol(s);
      const pxTxt = s.current_price ? `现价 ${ccy}${Number(s.current_price).toFixed(2)}` : '';
      const evTxt = (s.expected_return_pct !== undefined && s.expected_return_pct !== null)
        ? `剩余期望 ${fmtSigned(s.expected_return_pct)}`
        : '触发规则退出';
      return buildMobileDecisionCard({
        tone: 'sell',
        code: s.code,
        name: s.name,
        subLine: `${_esc(s.plain_tag || s.market_label || 'A股')}${pxTxt ? ' · ' + pxTxt : ''}`,
        score: s.quant_score,
        scoreTrend: s.score_trend,
        scoreGroup: (s.quant_score !== undefined && s.quant_score !== null) ? (s.score_group || 'index_rebalance') : '',
        actionLabel: s.action_label || '卖出',
        actionCls: 'danger',
        posNote: s.sell_weight_pct ? `卖出 ${s.sell_weight_pct}%` : '',
        barRightHtml: s.current_price ? `参考价 <strong>${ccy}${Number(s.current_price).toFixed(2)}</strong>` : '',
        leftLabel: '卖出时机',
        leftValueHtml: _esc(s.timing || '开盘/尾盘执行'),
        leftSub: _esc(s.settlement_note || ''),
        rightLabel: '退出评估',
        rightValueHtml: evTxt,
        reasonText: s.reason || '',
        detailOnClick: `openV2DetailModal('sell', ${idx})`,
      });
    }).join('');
    html += `<div class="sheet-block">
      <h3 class="block-h3" style="color:var(--danger-ink);">卖出清单 (${sells.length} 只)</h3>
      <div class="table-scroll desk-only"><table>
        <thead><tr><th>股票</th><th>操作</th><th>量化综合评分</th><th>参考价</th><th>卖出时机</th><th>卖出原因与资金规则</th><th>详细分析</th></tr></thead>
        <tbody>${sells.map((s, idx) => {
          const hasSc = s.quant_score !== undefined && s.quant_score !== null;
          const qScore = hasSc ? Number(s.quant_score).toFixed(1) : '--';
          const evSub = (s.expected_return_pct !== undefined && s.expected_return_pct !== null)
            ? `剩余期望 ${fmtSigned(s.expected_return_pct)} · `
            : '';
          return `<tr>
          <td><div class="cell-main">${_esc(s.code)} ${_esc(s.name)}</div><div class="cell-sub">${_esc(s.plain_tag || s.market_label || 'A股')}</div></td>
          <td><span class="status-cell danger">${_esc(s.action_label)}</span></td>
          <td class="tnum">
            <div><span class="score-num">${qScore}</span>${hasSc ? ' / 100' : ''} ${renderScoreDeltaInline(s.score_trend)}</div>
            <div class="cell-sub">${evSub}${_esc(s.score_basis_label || '全站统一期望口径')}</div>
            ${renderScoreHistoryTrigger(s.score_trend, s.code, s.name, s.score_group || 'index_rebalance')}
          </td>
          <td class="tnum">${s.current_price ? '¥' + Number(s.current_price).toFixed(2) : '--'}</td>
          <td>${_esc(s.timing || '')}</td>
          <td><div>${_esc(s.reason || '')}</div><div class="cell-sub">${_esc(s.settlement_note || '')}</div></td>
          <td><button type="button" class="text-action" onclick="openV2DetailModal('sell', ${idx})">查看依据</button></td>
        </tr>`;
        }).join('')}</tbody>
      </table></div>
      <div class="m-card-list mob-only">${sellCardsHtml}</div>
    </div>`;
  }

  if (buys.length) {
    const buyCardsHtml = buys.map((b, idx) => {
      const wNum = Number(b.buy_weight_pct ?? 0);
      const refWan200 = b.ref_amount_200w_wan !== undefined ? Number(b.ref_amount_200w_wan) : (b.ref_amount_100w_wan !== undefined ? Number(b.ref_amount_100w_wan) * 2.0 : wNum * 2.0);
      const ccy = _ccySymbol(b);
      const winTxt = b.return_interval_win_pct ? ` · 胜率 ${Number(b.return_interval_win_pct).toFixed(0)}%` : '';
      const harvestShort = mapHarvestShortCn(b.harvest_mode);
      const warnTags = [b.dividend_tax_warning, b.deletion_shield_warning, harvestShort]
        .filter(Boolean)
        .map(w => `<span class="warn-pill-inline">${_esc(w)}</span>`)
        .join('');
      const pxTxt = b.current_price ? ` · 现价 ${ccy}${Number(b.current_price).toFixed(2)}` : '';
      const limRight = b.suggested_buy_limit_price
        ? `<span style="color:var(--accent);font-weight:600;">限价 ≤${ccy}${Number(b.suggested_buy_limit_price).toFixed(2)}</span>`
        : '';
      return buildMobileDecisionCard({
        tone: 'buy',
        code: b.code,
        name: b.name,
        riskBadgeHtml: renderRiskTierBadge(b.risk_tier_code, b.risk_tier_badge),
        subLine: `${_esc(b.strategy_label || b.plain_tag || '')}${pxTxt}`,
        score: b.quant_score,
        scoreTrend: b.score_trend,
        scoreGroup: b.score_group || 'index_rebalance',
        actionLabel: b.action_label || `买入 ${wNum}%`,
        actionCls: b.is_add_on ? 'info' : 'ok',
        posNote: `200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万`,
        barRightHtml: limRight,
        leftLabel: '买入窗口与退出日',
        leftValueHtml: _esc(b.timing || '盘中限价买入'),
        leftSub: `退出 ${_esc(b.planned_exit_date || '--')} (${_esc(b.capital_occupancy_label || ((b.expected_holding_days || '--') + '交易日'))})`,
        rightLabel: '单期期望与实证区间',
        rightValueHtml: `期望 ${fmtSigned(b.expected_return_pct)}${winTxt}`,
        rightSub: `区间 ${_esc(b.return_interval_label || '-6.0% ~ +12.0%')}`,
        warnTagsHtml: warnTags,
        reasonText: b.plain_tag || b.reason || '',
        detailOnClick: `openV2DetailModal('buy', ${idx})`,
      });
    }).join('');
    html += `<div class="sheet-block">
      <h3 class="block-h3" style="color:var(--ok-ink);">买入与加仓清单 (${buys.length} 只)</h3>
      <div class="table-scroll desk-only"><table>
        <thead><tr>
          <th>股票与看点</th>
          <th>操作与仓位 (200万参考)</th>
          <th>量化综合评分</th>
          <th>买入窗口 · 限价 · 退出日</th>
          <th>单期期望与大概率区间</th>
          <th>详细分析</th>
        </tr></thead>
        <tbody>${buys.map((b, idx) => {
          const wNum = Number(b.buy_weight_pct ?? 0);
          const refWan200 = b.ref_amount_200w_wan !== undefined ? Number(b.ref_amount_200w_wan) : (b.ref_amount_100w_wan !== undefined ? Number(b.ref_amount_100w_wan) * 2.0 : wNum * 2.0);
          const qScore = b.quant_score !== undefined ? Number(b.quant_score).toFixed(1) : '--';
          const ann = Number(b.capital_annualized_return_pct ?? 0);
          const winTxt = b.return_interval_win_pct ? ` · 胜率 ${Number(b.return_interval_win_pct).toFixed(0)}%` : '';
          const riskHtml = renderRiskTierBadge(b.risk_tier_code, b.risk_tier_badge);
          const ccy = _ccySymbol(b);
          const limPxHtml = b.suggested_buy_limit_price
            ? `<div class="limit-px-note">建议最高买入限价：${ccy}${Number(b.suggested_buy_limit_price).toFixed(2)}</div>`
            : '';
          const warnTags = [b.dividend_tax_warning, b.deletion_shield_warning, mapHarvestCn(b.harvest_mode)]
            .filter(Boolean)
            .map(w => `<div class="warn-pill-inline">${_esc(w)}</div>`)
            .join(' ');
          return `<tr>
            <td>
              <div class="cell-main">${_esc(b.code)} ${_esc(b.name)} ${b.current_price ? `<span style="font-weight:400;color:var(--ink-secondary);">${ccy}${Number(b.current_price).toFixed(2)}</span>` : ''}${riskHtml}</div>
              <div class="cell-sub">${_esc(b.plain_tag || b.strategy_label || '')}</div>
              ${warnTags}
            </td>
            <td class="tnum">
              <span class="status-cell ${b.is_add_on ? 'info' : 'ok'}">${_esc(b.action_label || `买入 ${wNum}%`)}</span>
              <div class="cell-sub">200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万${b.target_weight_label ? ' · ' + _esc(b.target_weight_label) : ''}</div>
            </td>
            <td class="tnum">
              <div><span class="score-num">${qScore}</span> / 100 ${renderScoreDeltaInline(b.score_trend)}</div>
              <div class="cell-sub">${_esc(b.score_basis_label || '全站统一期望口径')}</div>
              ${renderScoreHistoryTrigger(b.score_trend, b.code, b.name, b.score_group || 'index_rebalance')}
            </td>
            <td class="tnum">
              <div>${_esc(b.timing || '盘中限价买入')}</div>
              ${limPxHtml}
              <div class="cell-sub">${_esc(b.gap_up_score_rule || '')}</div>
              <div class="cell-sub">计划卖出：${_esc(b.planned_exit_date || '--')} (${_esc(b.capital_occupancy_label || ((b.expected_holding_days || '--') + '交易日'))})</div>
            </td>
            <td class="tnum">
              <div>剩余期望 ${fmtSigned(b.expected_return_pct)} (占资年化 ${ann >= 0 ? '+' : ''}${ann.toFixed(0)}%)</div>
              <div class="cell-sub">区间 ${_esc(b.return_interval_label || '-6.0% ~ +12.0%')}${winTxt}</div>
            </td>
            <td><button type="button" class="text-action" onclick="openV2DetailModal('buy', ${idx})">查看依据</button></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>
      <div class="m-card-list mob-only">${buyCardsHtml}</div>
    </div>`;
  }

  if (holds.length) {
    const totHold = holds.reduce((s, x) => s + Number(x.weight_pct || 0), 0);
    const holdCardsHtml = holds.map((h, idx) => {
      const wNum = Number(h.weight_pct ?? 0);
      const refWan200 = h.ref_amount_200w_wan !== undefined ? Number(h.ref_amount_200w_wan) : (h.ref_amount_100w_wan !== undefined ? Number(h.ref_amount_100w_wan) * 2.0 : wNum * 2.0);
      const winTxt = h.return_interval_win_pct ? ` · 胜率 ${Number(h.return_interval_win_pct).toFixed(0)}%` : '';
      const remTd = h.remaining_trading_days !== null && h.remaining_trading_days !== undefined ? `剩 ${h.remaining_trading_days} 交易日` : (h.capital_occupancy_label || '--');
      const ccyH = _ccySymbol(h);
      const ePxTxt = h.entry_price ? `${ccyH}${Number(h.entry_price).toFixed(2)}` : '--';
      const cPxTxt = h.current_price ? `${ccyH}${Number(h.current_price).toFixed(2)}` : '--';
      const harvestShort = mapHarvestShortCn(h.harvest_mode);
      const warnTags = [h.dividend_tax_warning, h.deletion_shield_warning, harvestShort]
        .filter(Boolean)
        .map(w => `<span class="warn-pill-inline">${_esc(w)}</span>`)
        .join('');
      const urgentCatchup = shouldShowInlineCatchup(h.catchup_advice) ? h.catchup_advice : '';
      const reasonMain = urgentCatchup || h.plain_tag || h.reason || h.strategy_label || '';
      const hasCondEv = h.is_official_confirmed && h.empirical_cond_ev_pct !== null && h.empirical_cond_ev_pct !== undefined;
      const condWinTxt = h.empirical_cond_win_rate_pct ? ` · 胜率 ${Number(h.empirical_cond_win_rate_pct).toFixed(0)}%` : winTxt;
      const remWinDays = h.remaining_trading_days_to_exit ?? h.remaining_trading_days ?? '--';
      return buildMobileDecisionCard({
        tone: 'hold',
        code: h.code,
        name: h.name,
        riskBadgeHtml: renderRiskTierBadge(h.risk_tier_code, h.risk_tier_badge),
        subLine: `${_esc(h.strategy_label || h.market_label || 'A股')}${h.has_addon_order ? ` · 加仓后 ${h.target_weight_after_pct}%` : ''}`,
        score: h.quant_score,
        scoreTrend: h.score_trend,
        scoreGroup: h.score_group || 'index_rebalance',
        actionLabel: h.action_label || `继续持有 ${wNum}%`,
        actionCls: 'info',
        posNote: `200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万`,
        barRightHtml: `${ePxTxt} → <strong>${cPxTxt}</strong> · 浮盈 ${fmtSigned(h.pnl_pct)}`,
        leftLabel: '剩余时间与退出日',
        leftValueHtml: _esc(remTd),
        leftSub: `计划退出 ${_esc(h.planned_exit_date || '--')}`,
        rightLabel: hasCondEv ? '剩余窗口实证期望' : '剩余期望与实证区间',
        rightValueHtml: hasCondEv
          ? `剩${_esc(remWinDays)}日期望 ${fmtSigned(h.empirical_cond_ev_pct)}${condWinTxt}`
          : `期望 ${fmtSigned(h.expected_return_pct)}${winTxt}`,
        rightSub: hasCondEv
          ? `折15日口径 ${fmtSigned(h.expected_return_pct)} · 区间 ${_esc(h.return_interval_label || '-6.0% ~ +12.0%')}`
          : `区间 ${_esc(h.return_interval_label || '-6.0% ~ +12.0%')}`,
        warnTagsHtml: warnTags,
        reasonText: reasonMain,
        detailOnClick: `openV2DetailModal('hold', ${idx})`,
      });
    }).join('');
    html += `<div class="sheet-block">
      <h3 class="block-h3">当前持仓清单 (${holds.length} 只 · 合计仓位 ${totHold.toFixed(1).replace(/\.0$/, '')}%)</h3>
      <div class="table-scroll desk-only"><table>
        <thead><tr>
          <th>股票与看点</th>
          <th>现有仓位 (200万参考)</th>
          <th>量化综合评分</th>
          <th>成本与最新价</th>
          <th>剩余时间与退出日</th>
          <th>单期期望与大概率区间</th>
          <th>详细分析</th>
        </tr></thead>
        <tbody>${holds.map((h, idx) => {
          const wNum = Number(h.weight_pct ?? 0);
          const refWan200 = h.ref_amount_200w_wan !== undefined ? Number(h.ref_amount_200w_wan) : (h.ref_amount_100w_wan !== undefined ? Number(h.ref_amount_100w_wan) * 2.0 : wNum * 2.0);
          const qScore = h.quant_score !== undefined ? Number(h.quant_score).toFixed(1) : '--';
          const ann = Number(h.capital_annualized_return_pct ?? 0);
          const winTxt = h.return_interval_win_pct ? ` · 胜率 ${Number(h.return_interval_win_pct).toFixed(0)}%` : '';
          const remTd = h.remaining_trading_days !== null && h.remaining_trading_days !== undefined ? `剩 ${h.remaining_trading_days} 交易日` : (h.capital_occupancy_label || '--');
          const riskHtml = renderRiskTierBadge(h.risk_tier_code, h.risk_tier_badge);
          const warnTags = [h.dividend_tax_warning, h.deletion_shield_warning, mapHarvestCn(h.harvest_mode)]
            .filter(Boolean)
            .map(w => `<div class="warn-pill-inline">${_esc(w)}</div>`)
            .join(' ');
          const ccyH = _ccySymbol(h);
          const inlineCatchup = shouldShowInlineCatchup(h.catchup_advice)
            ? `<div class="cell-sub" style="color:var(--warn-ink);">${_esc(h.catchup_advice)}</div>`
            : '';
          const hasCondEv = h.is_official_confirmed && h.empirical_cond_ev_pct !== null && h.empirical_cond_ev_pct !== undefined;
          const condWinTxt = h.empirical_cond_win_rate_pct ? ` · 胜率 ${Number(h.empirical_cond_win_rate_pct).toFixed(0)}%` : winTxt;
          const remWinDays = h.remaining_trading_days_to_exit ?? h.remaining_trading_days ?? '--';
          return `<tr>
            <td>
              <div class="cell-main">${_esc(h.code)} ${_esc(h.name)}${riskHtml}</div>
              <div class="cell-sub">${_esc(h.plain_tag || h.strategy_label || '')}</div>
              ${inlineCatchup}
              ${warnTags}
            </td>
            <td class="tnum">
              <span class="status-cell info">${_esc(h.action_label || `持有 ${wNum}%`)}</span>
              <div class="cell-sub">200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万${h.has_addon_order ? ` (加仓后 ${h.target_weight_after_pct}%)` : ''}</div>
            </td>
            <td class="tnum">
              <div><span class="score-num">${qScore}</span> / 100 ${renderScoreDeltaInline(h.score_trend)}</div>
              <div class="cell-sub">${_esc(h.score_basis_label || '全站统一期望口径')}</div>
              ${renderScoreHistoryTrigger(h.score_trend, h.code, h.name, h.score_group || 'index_rebalance')}
            </td>
            <td class="tnum">
              <div>${h.entry_price ? ccyH + Number(h.entry_price).toFixed(2) : '--'} → <strong>${h.current_price ? ccyH + Number(h.current_price).toFixed(2) : '--'}</strong></div>
              <div class="cell-sub">浮盈 ${fmtSigned(h.pnl_pct)}</div>
            </td>
            <td class="tnum">
              <div><strong>${_esc(remTd)}</strong></div>
              <div class="cell-sub">计划退出：${_esc(h.planned_exit_date || '--')}</div>
            </td>
            <td class="tnum">
              ${hasCondEv
                ? `<div>剩${_esc(remWinDays)}日实证期望 <strong>${fmtSigned(h.empirical_cond_ev_pct)}</strong>${condWinTxt}</div>
                   <div class="cell-sub">折15日评分口径 ${fmtSigned(h.expected_return_pct)} · 区间 ${_esc(h.return_interval_label || '-6.0% ~ +12.0%')}</div>`
                : `<div>剩余期望 ${fmtSigned(h.expected_return_pct)} (占资年化 ${ann >= 0 ? '+' : ''}${ann.toFixed(0)}%)</div>
                   <div class="cell-sub">区间 ${_esc(h.return_interval_label || '-6.0% ~ +12.0%')}${winTxt}</div>`}
            </td>
            <td><button type="button" class="text-action" onclick="openV2DetailModal('hold', ${idx})">查看依据</button></td>
          </tr>`;
        }).join('')}</tbody>
      </table></div>
      <div class="m-card-list mob-only">${holdCardsHtml}</div>
    </div>`;
  } else if (!buys.length && !sells.length) {
    html += `<p class="empty-note">当前为空仓观望状态，暂无买卖指令。</p>`;
  }

  if (locks.length) {
    html += `<div class="exit-strip status-watch" style="margin-top:16px;">
      <strong>港股通卖出 T+2 锁定中资金 (${cs.hk_t2_locked_cash_after_pct}%)：</strong>
      ${locks.map(l => `${_esc(l.source_code)} ${_esc(l.source_name)} ${l.amount_pct}% (${_esc(l.sell_date)}卖 → ${_esc(l.ashare_unlock_date)} 解锁买A股)`).join('；')}
    </div>`;
  }

  sheet.innerHTML = html;
  renderV2HomeOptionalIpo(os.optional_ipo_overlay);
  if (exitBox) {
    exitBox.innerHTML = buildExitGuidanceHtml(os.exit_guidance, 'v2HomeExitStrip', '退出预警与风险边界指引');
  }
  renderV2HomeMetrics();
}

function syncV2OptIpoControls() {
  const chk = document.getElementById('v2ChkIncludeOptIpo');
  if (chk) chk.checked = Boolean(_v2IncludeOptIpo);
  const btn = document.getElementById('v2BtnToggleHomeIpo');
  if (btn) btn.textContent = `联动纳入主页推荐：${_v2IncludeOptIpo ? '已开启' : '已关闭'}`;
}

function toggleV2OptionalIpo(explicitVal) {
  _v2IncludeOptIpo = (explicitVal === undefined) ? !_v2IncludeOptIpo : Boolean(explicitVal);
  try { localStorage.setItem('cq_include_ipo_v2', _v2IncludeOptIpo ? '1' : '0'); } catch (_) {}
  syncV2OptIpoControls();
  loadV2Orders(false);
}

function renderV2HomeOptionalIpo(ov) {
  const box = document.getElementById('v2HomeOptIpoBox');
  if (!box) return;
  if (!_v2IncludeOptIpo || !ov) {
    box.innerHTML = '';
    return;
  }
  const orders = ov.suggested_orders || [];
  if (!orders.length) {
    box.innerHTML = `<div class="exit-strip status-clear" style="margin-top:12px;">
      <div class="exit-head">
        <span class="exit-title">新股次新反转卫星（已默认开启）</span>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span class="status-cell ok">值守中·暂无过门槛买点</span>
          <button type="button" class="text-action" onclick="switchV2Tab('tab-ipo-subnew')">查看解禁与潜伏池</button>
        </div>
      </div>
      <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">${_esc(ov.summary || '今日暂无评分超越主策略门槛的新股错杀买点，建议100%维持主策略持仓')}（对比 ${_esc(ov.competing_strategy_label || '主策略')} 门槛 ${Number(ov.hurdle_score || 65.7).toFixed(1)} 分）</div>
    </div>`;
    return;
  }
  const optIpoCardsHtml = orders.map(o => buildMobileDecisionCard({
    tone: 'buy',
    code: o.code,
    name: o.name,
    riskBadgeHtml: renderRiskTierBadge(o.risk_tier_code, o.risk_tier_badge),
    subLine: `新股次新反转 · 现价 ¥${Number(o.current_price || 0).toFixed(2)}`,
    score: o.quant_score,
    scoreMeta: '全站统一期望口径',
    actionLabel: o.action_label,
    actionCls: 'ok',
    posNote: `200万约 ¥${Number(o.ref_amount_200w_wan || 0).toFixed(0)}万`,
    barRightHtml: o.suggested_buy_limit_price ? `<span style="color:var(--accent);font-weight:600;">限价 ≤¥${Number(o.suggested_buy_limit_price).toFixed(2)}</span>` : '',
    leftLabel: '买入窗口与退出日',
    leftValueHtml: _esc(o.entry_window || '--'),
    leftSub: `持有 ${o.expected_holding_days || 15} 交易日 · 退出 ${_esc(o.planned_exit_date || '--')}`,
    rightLabel: '15日预期与实证区间',
    rightValueHtml: `${fmtSigned(o.expected_return_pct)} · 胜率 ${Number(o.win_rate_pct || 63.6).toFixed(0)}%`,
    rightSub: _esc(o.return_interval_label || '-8.5% ~ +14.8%'),
    reasonText: o.plain_reason || '',
  })).join('');
  box.innerHTML = `<div class="paper-sheet" style="margin-top:14px;">
    <div class="sec-head" style="margin-bottom:8px;">
      <div>
        <h3 class="block-h3" style="margin:0;">卫星增配 · 新股/次新深度错杀买点</h3>
        <div class="cell-sub">${_esc(ov.summary || '')}</div>
      </div>
      <button type="button" class="text-action" onclick="switchV2Tab('tab-ipo-subnew')">进入新股专页</button>
    </div>
    <div class="table-scroll desk-only"><table>
      <thead><tr><th>操作建议与分级</th><th>标的与现价</th><th>统一评分</th><th>买卖窗口与限价</th><th>15日预期与区间</th><th>依据</th></tr></thead>
      <tbody>${orders.map(o => {
        const limHtml = o.suggested_buy_limit_price ? `<div class="limit-px-note">限价 ≤¥${Number(o.suggested_buy_limit_price).toFixed(2)}</div>` : '';
        return `<tr>
          <td><span class="status-cell ok">${_esc(o.action_label)}</span>${renderRiskTierBadge(o.risk_tier_code, o.risk_tier_badge)}<div class="cell-sub tnum">200万约 ¥${Number(o.ref_amount_200w_wan || 0).toFixed(0)}万</div></td>
          <td class="tnum"><div class="cell-main">${_esc(o.code)} ${_esc(o.name)}</div><div class="cell-sub">现价 ¥${Number(o.current_price || 0).toFixed(2)}</div></td>
          <td class="tnum"><span class="score-num">${Number(o.quant_score || 0).toFixed(1)}</span> / 100<div class="cell-sub">全站统一期望口径</div></td>
          <td class="tnum"><div>${_esc(o.entry_window || '--')}</div>${limHtml}<div class="cell-sub">持有 ${o.expected_holding_days || 15} 交易日 · 退出 ${_esc(o.planned_exit_date || '--')}</div></td>
          <td class="tnum"><div>${fmtSigned(o.expected_return_pct)}</div><div class="cell-sub">${_esc(o.return_interval_label || '-8.5% ~ +14.8%')} · 胜率 ${Number(o.win_rate_pct || 63.6).toFixed(0)}%</div></td>
          <td class="cell-sub">${_esc(o.plain_reason || '')}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>
    <div class="m-card-list mob-only">${optIpoCardsHtml}</div>
  </div>`;
}

async function loadV2Orders(forceRefresh = false) {
  syncV2OptIpoControls();
  try {
    const d = await apiJson(`/api/portfolio/orders?force_refresh=${forceRefresh ? 'true' : 'false'}&include_optional_ipo=${_v2IncludeOptIpo ? 'true' : 'false'}`);
    renderV2Orders(d);
  } catch (e) {
    const sheet = document.getElementById('v2HomeOrdersSheet');
    if (sheet) sheet.innerHTML = `<p class="empty-note" style="color:var(--danger-ink);">加载今日操作指令失败: ${_esc(e.message)}</p>`;
  }
}

// ── Light-Theme High-DPI Performance Charts ──
const V2_AP_SPEC = [
  { key: 'nav', label: '整体策略净值', color: '#0E4D80', width: 2.6, dashed: false, fill: true },
  { key: 'hs300_nav', label: '沪深 300', color: '#B45309', width: 1.8, dashed: false, fill: false },
  { key: 'sh_index_nav', label: '上证指数', color: '#6D28D9', width: 1.7, dashed: true, fill: false },
  { key: 'excess_nav', label: 'vs 沪深 300 超额', color: '#157347', width: 2.0, dashed: false, fill: false },
];

const V2_IDX_SPEC = [
  { key: 'nav', label: '指数调仓净值', color: '#B45309', width: 2.5, dashed: false, fill: true },
  { key: 'hs300_nav', label: '沪深 300', color: '#5E6A63', width: 1.8, dashed: false, fill: false },
  { key: 'sh_index_nav', label: '上证指数', color: '#6D28D9', width: 1.7, dashed: true, fill: false },
  { key: 'excess_nav', label: 'vs 沪深 300 超额', color: '#0E4D80', width: 2.0, dashed: false, fill: false },
];

const V2_U3_SPEC = [
  { key: 'nav', label: '全天候 O6 净值', color: '#157347', width: 2.6, dashed: false, fill: true },
  { key: 'csi1000_nav', label: '中证 1000', color: '#B45309', width: 1.9, dashed: false, fill: false },
  { key: 'hs300_nav', label: '沪深 300', color: '#6D28D9', width: 1.7, dashed: true, fill: false },
  { key: 'excess_1000_nav', label: 'vs 中证 1000 超额', color: '#0E4D80', width: 2.0, dashed: false, fill: false },
];

const V2_CHARTS = {
  v2ChartCombined: { canvasId: 'v2ChartCombined', legendId: 'v2LegendCombined', tipId: 'v2TipCombined', spec: V2_AP_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300' },
  v2ChartIdx: { canvasId: 'v2ChartIdx', legendId: 'v2LegendIdx', tipId: 'v2TipIdx', spec: V2_IDX_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300' },
  v2ChartU3: { canvasId: 'v2ChartU3', legendId: 'v2LegendU3', tipId: 'v2TipU3', spec: V2_U3_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'csi1000' },
  v2TabIdxCanvas: { canvasId: 'v2TabIdxCanvas', legendId: 'v2TabIdxLegend', tipId: 'v2TabIdxTip', spec: V2_IDX_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'hs300' },
  v2TabU3Canvas: { canvasId: 'v2TabU3Canvas', legendId: 'v2TabU3Legend', tipId: 'v2TabU3Tip', spec: V2_U3_SPEC, hidden: new Set(), curve: [], geo: null, bound: false, mode: 'csi1000' },
};

function renderV2ChartLegend(cid, curve) {
  const st = V2_CHARTS[cid];
  if (!st) return;
  const box = document.getElementById(st.legendId);
  if (!box) return;
  const last = (curve && curve.length) ? curve[curve.length - 1] : null;
  box.innerHTML = st.spec.map(s => {
    const muted = st.hidden.has(s.key);
    const val = last && last[s.key] !== undefined && last[s.key] !== null ? Number(last[s.key]) : 1.0;
    const pct = (val - 1.0) * 100.0;
    const pctStr = `${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`;
    return `<button type="button" class="legend-item ${muted ? 'muted' : ''}" onclick="toggleV2Series('${cid}','${s.key}')">
      <span class="legend-swatch ${s.dashed ? 'dashed' : ''}" style="background-color:${s.dashed ? 'transparent' : s.color};color:${s.color};"></span>
      <span>${s.label}</span>
      ${last ? `<strong style="color:${s.color};">${val.toFixed(4)}</strong> <span>(${pctStr})</span>` : ''}
    </button>`;
  }).join('');
}

function toggleV2Series(cid, key) {
  const st = V2_CHARTS[cid];
  if (!st) return;
  if (st.hidden.has(key)) st.hidden.delete(key);
  else if (st.hidden.size < st.spec.length - 1) st.hidden.add(key);
  renderV2ChartLegend(cid, st.curve);
  drawV2NavChart(cid, st.curve);
}

function drawV2NavChart(cid, curve, hoverIdx = -1) {
  const st = V2_CHARTS[cid];
  const canvas = document.getElementById(cid);
  if (!st || !canvas) return;
  st.curve = curve || [];
  if (!st.bound) bindV2ChartHover(cid, canvas);

  const rect = canvas.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = rect.width;
  const H = rect.height;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  if (!curve || !curve.length) {
    ctx.fillStyle = '#5E6A63';
    ctx.font = '13px Inter, sans-serif';
    ctx.fillText('暂无净值点数据', 20, 40);
    return;
  }

  const narrow = W < 500;
  const padL = narrow ? 46 : 60;
  const padR = narrow ? 58 : 136;
  const padT = 18;
  const padB = 28;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);

  const visible = st.spec.filter(s => !st.hidden.has(s.key));
  const vals = [1.0];
  curve.forEach(pt => {
    visible.forEach(s => {
      if (pt[s.key] !== undefined && pt[s.key] !== null) vals.push(Number(pt[s.key]));
    });
  });
  let vMin = Math.min(...vals);
  let vMax = Math.max(...vals);
  const span = Math.max(0.015, vMax - vMin);
  vMin -= span * 0.14;
  vMax += span * 0.16;

  const xOf = i => (curve.length <= 1 ? padL + plotW * 0.5 : padL + (i / (curve.length - 1)) * plotW);
  const yOf = v => padT + (1.0 - (v - vMin) / (vMax - vMin)) * plotH;
  st.geo = { padL, plotW, n: curve.length };

  // Subtle horizontal gridlines
  ctx.strokeStyle = '#E6EAE3';
  ctx.lineWidth = 1;
  ctx.font = '12px Inter, sans-serif';
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const val = vMin + (vMax - vMin) * frac;
    const y = padT + (1 - frac) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = '#5E6A63';
    ctx.fillText(val.toFixed(3), 4, y + 4);
  }

  // Baseline 1.000
  const yOne = yOf(1.0);
  if (yOne >= padT && yOne <= H - padB) {
    ctx.save();
    ctx.strokeStyle = '#C1C7BC';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yOne);
    ctx.lineTo(W - padR, yOne);
    ctx.stroke();
    ctx.restore();
  }

  // Gradient wash under primary visible series
  const prim = visible.find(s => s.fill);
  if (prim && curve.length > 1) {
    ctx.save();
    const grad = ctx.createLinearGradient(0, padT, 0, H - padB);
    grad.addColorStop(0, prim.color + '22');
    grad.addColorStop(1, prim.color + '02');
    ctx.fillStyle = grad;
    ctx.beginPath();
    curve.forEach((pt, i) => {
      const x = xOf(i);
      const y = yOf(Number(pt[prim.key] ?? 1.0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.lineTo(xOf(curve.length - 1), H - padB);
    ctx.lineTo(xOf(0), H - padB);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Draw curves
  const drawOrder = [...st.spec.slice(1).reverse(), st.spec[0]];
  const endpoints = [];
  drawOrder.forEach(s => {
    if (st.hidden.has(s.key)) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width;
    if (s.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    curve.forEach((pt, i) => {
      const x = xOf(i);
      const y = yOf(Number(pt[s.key] ?? 1.0));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    const lv = Number(curve[curve.length - 1][s.key] ?? 1.0);
    const lx = xOf(curve.length - 1);
    const ly = yOf(lv);
    ctx.fillStyle = s.color;
    ctx.beginPath();
    ctx.arc(lx, ly, s.key === 'nav' ? 4.0 : 3.0, 0, Math.PI * 2);
    ctx.fill();

    endpoints.push({
      label: s.label.replace('净值', '').replace('vs ', ''),
      color: s.color,
      pct: (lv - 1.0) * 100.0,
      y: ly,
    });
  });

  // Collision-resolved right endpoint labels
  endpoints.sort((a, b) => a.y - b.y);
  const gap = 16;
  const topB = padT + 8;
  const botB = H - padB - 4;
  for (let i = 0; i < endpoints.length; i++) {
    endpoints[i].y = Math.max(topB, Math.min(botB, endpoints[i].y));
    if (i > 0 && endpoints[i].y - endpoints[i - 1].y < gap) endpoints[i].y = endpoints[i - 1].y + gap;
  }
  for (let i = endpoints.length - 1; i >= 0; i--) {
    if (i === endpoints.length - 1 && endpoints[i].y > botB) endpoints[i].y = botB;
    else if (i < endpoints.length - 1 && endpoints[i + 1].y - endpoints[i].y < gap) endpoints[i].y = endpoints[i + 1].y - gap;
  }
  ctx.font = narrow ? '600 11px Inter, sans-serif' : '600 11.5px Inter, sans-serif';
  endpoints.forEach(ep => {
    ctx.fillStyle = ep.color;
    const pctStr = `${ep.pct >= 0 ? '+' : ''}${ep.pct.toFixed(2)}%`;
    const txt = narrow ? pctStr : `${ep.label} ${pctStr}`;
    ctx.fillText(txt, W - padR + 6, ep.y + 4);
  });

  // Crosshair
  if (hoverIdx >= 0 && hoverIdx < curve.length) {
    const hx = xOf(hoverIdx);
    ctx.save();
    ctx.strokeStyle = '#9CA59E';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, H - padB);
    ctx.stroke();
    ctx.restore();
    visible.forEach(s => {
      const hy = yOf(Number(curve[hoverIdx][s.key] ?? 1.0));
      ctx.fillStyle = '#FFFFFF';
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  // X-axis date ticks (skip cramped middle tick if narrow)
  ctx.fillStyle = '#5E6A63';
  ctx.font = '11.5px Inter, sans-serif';
  const ticks = narrow || curve.length <= 4
    ? (curve.length <= 2 ? curve.map((_, i) => i) : [0, curve.length - 1])
    : [0, Math.floor((curve.length - 1) / 3), Math.floor((curve.length - 1) * 2 / 3), curve.length - 1];
  ticks.forEach(i => {
    const lbl = String(curve[i].date || '').slice(5);
    const x = Math.min(W - padR - 40, Math.max(padL, xOf(i) - 16));
    ctx.fillText(lbl, x, H - 8);
  });
}

function bindV2ChartHover(cid, canvas) {
  const st = V2_CHARTS[cid];
  if (!st || st.bound || !canvas) return;
  st.bound = true;
  const tip = document.getElementById(st.tipId);
  const showAt = clientX => {
    if (!st.curve.length || !st.geo) return;
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const { padL, plotW, n } = st.geo;
    const idx = n <= 1 ? 0 : Math.round(Math.max(0, Math.min(1, (mx - padL) / Math.max(plotW, 1))) * (n - 1));
    drawV2NavChart(cid, st.curve, idx);
    if (tip) {
      const pt = st.curve[idx];
      const navPct = (Number(pt.nav || 1) - 1) * 100;
      const hsPct = (Number(pt.hs300_nav || 1) - 1) * 100;
      const c1kPct = (Number(pt.csi1000_nav ?? 1) - 1) * 100;
      const shPct = (Number(pt.sh_index_nav ?? 1) - 1) * 100;
      let rowsHtml = '';
      if (st.mode === 'csi1000') {
        rowsHtml = `
          <div><strong>${_esc(pt.date)}</strong></div>
          <div>全天候 O6：<strong>${Number(pt.nav || 1).toFixed(4)}</strong> (${fmtSigned(navPct)})</div>
          <div>中证 1000：${Number(pt.csi1000_nav ?? 1).toFixed(4)} (${fmtSigned(c1kPct)})</div>
          <div>沪深 300：${Number(pt.hs300_nav || 1).toFixed(4)} (${fmtSigned(hsPct)})</div>
          <div style="margin-top:4px;padding-top:4px;border-top:1px solid var(--border);">超额：vs中证1000 ${fmtSigned(navPct - c1kPct)} · vs沪深300 ${fmtSigned(navPct - hsPct)}</div>
        `;
      } else {
        rowsHtml = `
          <div><strong>${_esc(pt.date)}</strong></div>
          <div>组合净值：<strong>${Number(pt.nav || 1).toFixed(4)}</strong> (${fmtSigned(navPct)} / 日 ${fmtSigned(pt.daily_ret_pct)})</div>
          <div>沪深 300：${Number(pt.hs300_nav || 1).toFixed(4)} (${fmtSigned(hsPct)})</div>
          <div>上证指数：${Number(pt.sh_index_nav ?? 1).toFixed(4)} (${fmtSigned(shPct)})</div>
          <div style="margin-top:4px;padding-top:4px;border-top:1px solid var(--border);">vs 沪深 300 超额：${fmtSigned(navPct - hsPct)}</div>
        `;
      }
      tip.innerHTML = rowsHtml;
      tip.style.display = 'block';
    }
  };
  canvas.addEventListener('mousemove', ev => showAt(ev.clientX));
  canvas.addEventListener('touchstart', ev => {
    if (ev.touches && ev.touches[0]) showAt(ev.touches[0].clientX);
  }, { passive: true });
  canvas.addEventListener('touchmove', ev => {
    if (ev.touches && ev.touches[0]) showAt(ev.touches[0].clientX);
  }, { passive: true });
  canvas.addEventListener('mouseleave', () => {
    if (tip) tip.style.display = 'none';
    drawV2NavChart(cid, st.curve, -1);
  });
  document.addEventListener('touchstart', ev => {
    if (ev.target !== canvas && tip && tip.style.display === 'block') {
      tip.style.display = 'none';
      drawV2NavChart(cid, st.curve, -1);
    }
  }, { passive: true });
}

function redrawAllV2Charts() {
  Object.keys(V2_CHARTS).forEach(cid => {
    const st = V2_CHARTS[cid];
    if (st.curve && st.curve.length) drawV2NavChart(cid, st.curve, -1);
  });
}

window.addEventListener('resize', () => redrawAllV2Charts());

function setV2ChartView(view) {
  _v2ChartView = view || 'all';
  document.querySelectorAll('#v2ChartViewSeg .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.view === _v2ChartView);
  });
  const pComb = document.getElementById('v2PanelCombined');
  const gridSub = document.getElementById('v2GridSubCharts');
  const pIdx = document.getElementById('v2PanelIdx');
  const pU3 = document.getElementById('v2PanelU3');
  if (pComb) pComb.style.display = (_v2ChartView === 'all' || _v2ChartView === 'combined') ? 'block' : 'none';
  if (gridSub) {
    gridSub.style.display = (_v2ChartView === 'combined') ? 'none' : 'grid';
    gridSub.style.gridTemplateColumns = (_v2ChartView === 'all') ? '' : '1fr';
  }
  if (pIdx) pIdx.style.display = (_v2ChartView === 'all' || _v2ChartView === 'index') ? 'block' : 'none';
  if (pU3) pU3.style.display = (_v2ChartView === 'all' || _v2ChartView === 'u3') ? 'block' : 'none';
  requestAnimationFrame(() => redrawAllV2Charts());
}

function renderTrackMiniStrip(elId, track, isCsi1000) {
  const el = document.getElementById(elId);
  if (!el || !track) return;
  const m = track.metrics || {};
  const bmName = isCsi1000 ? '中证 1000' : '沪深 300';
  const bmRet = isCsi1000 ? (m.csi1000_return_pct ?? 0) : (m.hs300_return_pct ?? 0);
  const exRet = isCsi1000 ? (m.excess_1000_return_pct ?? 0) : (m.excess_return_pct ?? 0);
  const hsExtra = isCsi1000 && m.excess_return_pct !== undefined
    ? `<span>vs沪深300超额 ${fmtSigned(m.excess_return_pct)}</span>`
    : '';
  el.innerHTML = `
    <span>累计收益 ${fmtSigned(m.total_return_pct)}</span>
    <span>vs${bmName}超额 ${fmtSigned(exRet)}</span>
    ${hsExtra}
    <span>${bmName} ${fmtSigned(bmRet)}</span>
    <span>当前仓位 <strong>${Number(m.invested_pct ?? 0).toFixed(0)}%</strong></span>
    <span>成交 <strong>${m.total_trades_count ?? 0}</strong> 笔</span>
  `;
}

function renderV2PerfCharts(d) {
  if (!d) return;
  const tracks = d.tracks || {};
  const comb = tracks.combined || { metrics: d.metrics || {}, nav_curve: d.nav_curve || [] };
  const idx = tracks.index_rebalance || null;
  const u3 = tracks.u3_all_weather || null;

  const combCurve = d.nav_curve || comb.nav_curve || [];
  const subComb = document.getElementById('v2SubCombined');
  if (subComb && combCurve.length) {
    subComb.textContent = `${combCurve[0].date} ~ ${combCurve[combCurve.length - 1].date} (${combCurve.length} 个净值点) · ${d.benchmark_data_source || ''}`;
  }
  const km = d.metrics || {};
  const kComb = document.getElementById('v2KpiCombined');
  if (kComb) {
    kComb.innerHTML = `
      <span>累计收益 ${fmtSigned(km.total_return_pct)}</span>
      <span>vs沪深300超额 ${fmtSigned(km.excess_return_pct)}</span>
      <span>沪深300 ${fmtSigned(km.hs300_return_pct)}</span>
      <span>最大回撤 <strong>${Number(km.max_drawdown_pct ?? 0).toFixed(2)}%</strong></span>
      <span>仓位 <strong>${Number(km.invested_pct ?? 0).toFixed(0)}%</strong></span>
    `;
  }
  renderV2ChartLegend('v2ChartCombined', combCurve);
  drawV2NavChart('v2ChartCombined', combCurve);

  if (idx && Array.isArray(idx.nav_curve)) {
    const ic = idx.nav_curve;
    const subTxt = ic.length ? `${idx.inception_date} ~ ${ic[ic.length - 1].date} (${ic.length}点) · 非调仓窗口空仓持币` : '暂无数据';
    ['v2SubIdx', 'v2TabIdxSub'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = subTxt; });
    renderTrackMiniStrip('v2KpiIdx', idx, false);
    renderTrackMiniStrip('v2TabIdxKpi', idx, false);
    renderV2ChartLegend('v2ChartIdx', ic);
    drawV2NavChart('v2ChartIdx', ic);
    renderV2ChartLegend('v2TabIdxCanvas', ic);
    drawV2NavChart('v2TabIdxCanvas', ic);
  }

  if (u3 && Array.isArray(u3.nav_curve)) {
    const uc = u3.nav_curve;
    const subTxt = uc.length ? `${u3.inception_date} ~ ${uc[uc.length - 1].date} (${uc.length}点) · 一直跟买 Top-5` : '暂无数据';
    ['v2SubU3', 'v2TabU3Sub'].forEach(id => { const el = document.getElementById(id); if (el) el.textContent = subTxt; });
    renderTrackMiniStrip('v2KpiU3', u3, true);
    renderTrackMiniStrip('v2TabU3Kpi', u3, true);
    renderV2ChartLegend('v2ChartU3', uc);
    drawV2NavChart('v2ChartU3', uc);
    renderV2ChartLegend('v2TabU3Canvas', uc);
    drawV2NavChart('v2TabU3Canvas', uc);
  }
}

function selectV2LedgerTrack(trackId) {
  _v2LedgerTrack = trackId || 'combined';
  document.querySelectorAll('#v2LedgerTrackSeg .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.track === _v2LedgerTrack);
  });
  renderV2Ledger(_v2LedgerTrack);
}

function renderV2Ledger(trackId) {
  if (!_v2Perf) return;
  const tracks = _v2Perf.tracks || {};
  const tr = tracks[trackId] || { metrics: _v2Perf.metrics || {}, current_holdings: _v2Perf.current_holdings || [], trade_history: _v2Perf.trade_history || [] };
  const m = tr.metrics || {};
  const holds = tr.current_holdings || [];
  const trades = tr.trade_history || [];
  const lblMap = { combined: '整体量化主账户', index_rebalance: '指数调整独立账户', u3_all_weather: '全天候 O6 独立账户' };
  const hTitle = document.getElementById('v2LedgerHoldTitle');
  const hCnt = document.getElementById('v2LedgerCount');
  const hBody = document.getElementById('v2LedgerHoldBody');
  const tBody = document.getElementById('v2LedgerTradeBody');
  if (hTitle) hTitle.textContent = `当前模拟持仓 (${lblMap[trackId] || trackId})`;
  if (hCnt) hCnt.textContent = `持有 ${holds.length} 只 · 仓位 ${Number(m.invested_pct ?? 0).toFixed(1)}%`;

  if (hBody) {
    hBody.innerHTML = holds.length ? holds.map(h => `<tr>
      <td><div class="cell-main">${_esc(h.code)} ${_esc(h.name)}</div></td>
      <td>${_esc(h.market_label || 'A股')}</td>
      <td class="tnum">${h.weight_pct}%</td>
      <td class="tnum">${_esc(h.entry_date)}<div class="cell-sub">¥${h.entry_price || '--'}</div></td>
      <td class="tnum"><strong>¥${h.live_price || '--'}</strong><div class="cell-sub">今日 ${fmtSigned(h.day_change_pct)}</div></td>
      <td class="tnum">${fmtSigned(h.pnl_pct)}<div class="cell-sub">贡献 ${fmtSigned(h.pnl_contribution_pct)}</div></td>
      <td class="tnum">${_esc(h.planned_exit_date || '--')}${h.remaining_trading_days !== null && h.remaining_trading_days !== undefined ? `<div class="cell-sub">剩 ${h.remaining_trading_days} 交易日</div>` : ''}</td>
      <td>${_esc(h.strategy_label || h.strategy_id || '')}</td>
    </tr>`).join('') : '<tr><td colspan="8">当前为空仓状态</td></tr>';
  }

  if (tBody) {
    tBody.innerHTML = trades.length ? trades.map(t => {
      const isBuy = t.action === 'BUY';
      return `<tr>
        <td class="tnum">${_esc(t.trade_date)}</td>
        <td><span class="status-cell ${isBuy ? 'ok' : 'danger'}">${isBuy ? '买入' : '卖出'}</span></td>
        <td><div class="cell-main">${_esc(t.code)} ${_esc(t.name)}</div></td>
        <td>${t.market === 'HK_CONNECT' ? '港股通' : 'A股'}</td>
        <td class="tnum">${Number(t.weight_pct || 0).toFixed(1)}%</td>
        <td class="tnum">${t.exec_price ? '¥' + Number(t.exec_price).toFixed(3) : '--'}</td>
        <td class="tnum">${Number(t.fee_bps || 0).toFixed(0)} bp</td>
        <td class="tnum">${t.realized_pnl_pct === null || t.realized_pnl_pct === undefined ? '建仓' : fmtSigned(t.realized_pnl_pct)}</td>
        <td class="tnum">${_esc(t.ashare_unlock_date || '--')}</td>
        <td>${_esc(t.reason || '')}</td>
      </tr>`;
    }).join('') : '<tr><td colspan="10">暂无成交流水记录</td></tr>';
  }
}

async function loadV2Performance(forceRefresh = false) {
  try {
    const d = await apiJson(`/api/portfolio/performance?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    _v2Perf = d;
    renderV2HomeMetrics();
    renderV2PerfCharts(d);
    renderV2Ledger(_v2LedgerTrack);
  } catch (e) {
    const sub = document.getElementById('v2PerfSub');
    if (sub) sub.textContent = `加载收益曲线失败: ${e.message}`;
  }
}

// ── Tab 2: Index Rebalance ──
async function loadV2Overview() {
  try {
    const d = await apiJson('/api/overview');
    _v2Overview = d;
    const tc = d.trading_context || {};
    const cyc = d.active_cycle || {};
    const aum = d.passive_etf_aum || {};
    const aum300 = Math.round(Number((aum['000300'] || {}).total_passive_aum_yi || 0)).toLocaleString();
    const aumA500 = Math.round(Number((aum['000510'] || {}).total_passive_aum_yi || 0)).toLocaleString();
    const aum688 = Math.round(Number((aum['000688'] || {}).total_passive_aum_yi || 0)).toLocaleString();
    const aumHst = Math.round(Number((aum['HSTECH'] || {}).total_passive_aum_yi || 0)).toLocaleString();

    const strip = document.getElementById('v2IdxMetrics');
    if (strip) {
      strip.innerHTML = `
        <div class="metric-cell">
          <div class="metric-label">当前执行日 (${_esc(cyc.cycle_id || '')})</div>
          <div class="metric-value">${_esc(tc.target_action_date || '--')}</div>
          <div class="metric-detail">${_esc(tc.target_weekday_cn || '')} · 公告 ${_esc(cyc.announce_date || '--')} · 收割 ${_esc(cyc.rebalance_close_date || '--')}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">沪深 300 / 中证 A500 被动规模</div>
          <div class="metric-value">${aum300} / ${aumA500} 亿</div>
          <div class="metric-detail">上交所/深交所官方份额与联接基金实时估算</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">科创 50 / 恒生科技被动规模</div>
          <div class="metric-value">${aum688} / ${aumHst} 亿</div>
          <div class="metric-detail">纳入跨指数权重越界与港股通 T+2 隔离监控</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">指数调整策略长期年化预期</div>
          <div class="metric-value" style="color:var(--ok-ink);">+8% ~ +12% / 年</div>
          <div class="metric-detail">全年仅持仓约 35 天 (超沪深300) · 持仓期年化速度 +55%~+75%</div>
        </div>
      `;
    }

    const scBody = document.getElementById('v2ScorecardBody');
    if (scBody) {
      const cards = (d.strategy_scorecard || []).slice().sort((a, b) => Number(b.scientific_score || 0) - Number(a.scientific_score || 0));
      scBody.innerHTML = cards.map(c => `<tr>
        <td><div class="cell-main">${_esc(c.display_name || c.strategy_id)}</div></td>
        <td><span class="status-cell ${String(c.status || '').startsWith('VALIDATED') ? 'ok' : 'warn'}">${_esc(mapStatusCn(c.status))}</span></td>
        <td class="tnum"><span class="score-num">${Number(c.scientific_score || 0).toFixed(1)}</span> / 100</td>
        <td class="tnum">${fmtSigned(c.empirical_excess_ret_pct)}<div class="cell-sub">绝对 ${fmtSigned(c.empirical_expected_ret_pct)}</div></td>
        <td class="tnum">${Number(c.empirical_win_rate_pct || 0).toFixed(1)}%</td>
        <td class="tnum">t=${Number(c.t_stat || 0).toFixed(2)} / DSR ${Number(c.dsr_prob || 0).toFixed(2)}</td>
        <td class="tnum">${c.sample_size || 0} 笔 / ${c.empirical_hold_days || 0} 日</td>
      </tr>`).join('');
    }

    const annBox = document.getElementById('v2AnnouncementsBox');
    if (annBox) {
      const anns = d.recent_announcements || [];
      annBox.innerHTML = anns.length
        ? anns.map(a => `<div style="padding:8px 0;border-bottom:1px solid var(--border);font-size:13px;"><strong class="tnum">${_esc(a.publish_date)}</strong> · ${_esc(a.title)}</div>`).join('')
        : '<div class="cell-sub">暂无缓存公告</div>';
    }
  } catch (e) {
    console.error(e);
  }
}

function setV2RecStrategyFilter(stratId) {
  _v2RecStrategyFilter = String(stratId || 'ALL');
  renderV2RecStrategyControls();
  renderV2RecommendationsTable();
}

function jumpToV2StrategyView(stratId, targetTab = 'tab-index-rebal') {
  if (targetTab && targetTab !== 'tab-index-rebal') {
    switchV2Tab(targetTab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
    return;
  }
  _v2RecStrategyFilter = String(stratId || 'ALL');
  switchV2Tab('tab-index-rebal');
  renderV2RecStrategyControls();
  renderV2RecommendationsTable();
  setTimeout(() => {
    const el = document.getElementById('v2RecStrategyPills') || document.getElementById('v2SelRecStrategy');
    if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, 80);
}

function renderV2RecStrategyControls() {
  const sel = document.getElementById('v2SelRecStrategy');
  const pillsBox = document.getElementById('v2RecStrategyPills');
  const banner = document.getElementById('v2RecFilterBanner');
  const pan = (_v2RecBundle && _v2RecBundle.active_strategy_panorama) || [];
  const composerPan = pan.filter(p => p.filter_mode === 'composer');
  const totAll = Number((_v2RecBundle && _v2RecBundle.total_candidates) || _v2Recs.length || 0);

  if (sel) {
    const opts = [`<option value="ALL">全部综合前 24 名 (全市场共 ${_esc(totAll)} 只)</option>`].concat(
      composerPan.map(p => {
        const cntTxt = `${Number(p.total_count || 0)}只${Number(p.total_count || 0) === 0 ? '·空窗' : ''}`;
        return `<option value="${_esc(p.strategy_id)}">${_esc(p.short_pill || p.title_cn)} (${cntTxt})</option>`;
      })
    );
    sel.innerHTML = opts.join('');
    sel.value = _v2RecStrategyFilter;
  }

  if (pillsBox) {
    const pillList = [
      `<button type="button" class="strat-pill ${_v2RecStrategyFilter === 'ALL' ? 'active' : ''}" onclick="setV2RecStrategyFilter('ALL')">全部综合 Top 24 <span class="strat-pill-count">${totAll}</span></button>`,
    ].concat(
      composerPan.map(p => {
        const cnt = Number(p.total_count || 0);
        const cls = _v2RecStrategyFilter === p.strategy_id ? 'active' : (cnt === 0 ? 'muted' : '');
        const scTxt = p.top_score !== null && p.top_score !== undefined ? `·${Number(p.top_score).toFixed(0)}分` : '';
        return `<button type="button" class="strat-pill ${cls}" title="${_esc(p.window_note_cn || p.title_cn)}" onclick="setV2RecStrategyFilter('${_esc(p.strategy_id)}')">${_esc(p.short_pill || p.title_cn)} <span class="strat-pill-count">${cnt}${scTxt}</span></button>`;
      }),
      [
        `<button type="button" class="strat-pill link-pill" onclick="switchV2Tab('tab-u3-o6')">全天候 O6 专页 →</button>`,
        `<button type="button" class="strat-pill link-pill" onclick="switchV2Tab('tab-ipo-subnew')">新股次新专页 →</button>`,
      ]
    );
    pillsBox.innerHTML = pillList.join('');
  }

  if (banner) {
    if (_v2RecStrategyFilter === 'ALL') {
      const hiddenActive = composerPan.filter(p => Number(p.total_count || 0) > 0 && Number(p.min_overall_rank || 0) > 24);
      if (hiddenActive.length) {
        banner.innerHTML = `<div class="exit-strip status-clear" style="margin:0 0 12px 0;">
          <div class="cell-sub" style="color:var(--ink-primary);">
            <strong>为什么下面很多已激活策略默认榜里看不到？</strong> 当前综合总榜前 24 名被沪深300/500高分新进股占满；以下已激活策略今日实际已生成候选，点击上方胶囊即可直达：
            ${hiddenActive.map(p => `<strong>${_esc(p.short_pill)}</strong>(${p.total_count}只·起排#${p.min_overall_rank})`).join('、')}。
          </div>
        </div>`;
      } else {
        banner.innerHTML = '';
      }
    } else {
      const hit = composerPan.find(p => p.strategy_id === _v2RecStrategyFilter);
      if (hit) {
        banner.innerHTML = `<div class="exit-strip ${Number(hit.total_count || 0) > 0 ? 'status-clear' : 'status-watch'}" style="margin:0 0 12px 0;">
          <div class="exit-head">
            <span class="exit-title">${_esc(hit.title_cn)}（${_esc(hit.role_cn)} · 科学评分 ${Number(hit.scientific_score || 0).toFixed(1)}）</span>
            <span class="status-cell ${Number(hit.total_count || 0) > 0 ? 'ok' : 'warn'}">${Number(hit.total_count || 0) > 0 ? `今日候选 ${hit.total_count} 只 / 建议买入 ${hit.buy_count || 0} 只` : '当前窗口无买入标的'}</span>
          </div>
          <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">${_esc(hit.window_note_cn || '')}</div>
        </div>`;
      } else {
        banner.innerHTML = '';
      }
    }
  }
}

function renderV2RecommendationsTable() {
  const tbody = document.getElementById('v2IdxSignalsBody');
  const cardsBox = document.getElementById('v2IdxSignalsCards');
  const thProb = document.getElementById('v2ThIdxProb');
  if (!tbody) return;
  const d = _v2RecBundle || {};
  const pan = d.active_strategy_panorama || [];

  const heldSet = new Set(
    ((_v2Orders && _v2Orders.hold_positions) || []).map(x => String(x.code))
      .concat(((_v2Orders && _v2Orders.sell_orders) || []).map(x => String(x.code)))
  );

  let rowsToRender = [];
  if (_v2RecStrategyFilter === 'ALL') {
    rowsToRender = (_v2Recs || []).filter((r, idx) => {
      const isHeldMark = Boolean(r.included_for_active_holding || heldSet.has(String(r.code)));
      return idx < 24 || isHeldMark;
    });
  } else {
    const panEntry = pan.find(p => p.strategy_id === _v2RecStrategyFilter);
    if (panEntry && Array.isArray(panEntry.top_rows) && panEntry.top_rows.length) {
      rowsToRender = panEntry.top_rows;
    } else {
      rowsToRender = (_v2Recs || []).filter(r =>
        String(r.strategy_id || '') === _v2RecStrategyFilter
        || (Array.isArray(r.contributing_strategies) && r.contributing_strategies.includes(_v2RecStrategyFilter))
      );
    }
  }
  _v2DisplayedRecs = rowsToRender;

  if (thProb) thProb.textContent = '操作建议与仓位 (200万)';
  const cleanTxt = s => String(s || '').replace(/[\u{1F300}-\u{1FAFF}✅⚠️🔴🟡🟢]/gu, '').trim();

  if (!rowsToRender.length) {
    const panEntry = pan.find(p => p.strategy_id === _v2RecStrategyFilter);
    const emptyMsg = panEntry
      ? `${panEntry.title_cn}：${panEntry.window_note_cn || '当前窗口暂无满足门槛的候选标的。'}`
      : '当前筛选下暂无候选标的';
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--ink-secondary);padding:18px 12px;">${_esc(emptyMsg)}</td></tr>`;
    if (cardsBox) cardsBox.innerHTML = `<p class="empty-note">${_esc(emptyMsg)}</p>`;
    return;
  }

  const cardList = [];
  tbody.innerHTML = rowsToRender.map((r, idx) => {
    const isHeldMark = Boolean(r.included_for_active_holding || heldSet.has(String(r.code)));
    const ex = r.extra || {};
    const sf = r.scenario_forecast || {};
    const sp = r.sell_plan || {};
    const ev = (sf && sf.expected_excess_pct !== undefined) ? sf.expected_excess_pct : r.expected_return_pct;
    const isOffRow = Boolean(r.is_official_confirmed || ex.is_official_announced || Number(r.inclusion_prob) >= 0.999);
    const ex2Val = Number(r.recent_2d_excess_pct ?? ex.recent_2d_excess_pct ?? 0);
    const spikeTag = ex2Val > 5.0 ? `<div class="cell-sub tnum" style="color:var(--warn-ink);">近2日超额 ${fmtSigned(ex2Val)} (防追高)</div>` : '';
    const isBuy = String(r.direction || '').includes('BUY');
    const posPct = Number(r.suggested_position_pct || 0);
    const refWan200 = posPct * 2.0;
    const actLabel = isHeldMark ? '持有 / 顺延核查' : (isBuy ? (String(r.direction) === 'STRONG_BUY' ? '强烈建议买入' : '建议买入') : (String(r.direction) === 'VETOED_AVOID' ? '否决规避' : '观察暂不买'));
    const actCls = isBuy || isHeldMark ? 'ok' : 'warn';
    const posNote = posPct > 0
      ? `<div class="cell-sub tnum">参考仓位 ${posPct.toFixed(1).replace(/\.0$/, '')}% (200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万)</div>`
      : `<div class="cell-sub">${isOffRow ? '官方确认·评分/赔率暂未达买点' : `纳入概率 ${(Number(r.inclusion_prob || 0) * 100).toFixed(1)}%`}</div>`;
    const actionCell = `<span class="status-cell ${actCls}">${_esc(actLabel)}</span>${posNote}${spikeTag}`;

    const inc = (sf && sf.included) || {};
    const rngTxt = (inc.ci90_low_pct !== undefined && inc.ci90_high_pct !== undefined)
      ? `${Number(inc.ci90_low_pct).toFixed(1)}% ~ ${Number(inc.ci90_high_pct) >= 0 ? '+' : ''}${Number(inc.ci90_high_pct).toFixed(1)}%`
      : (sf.ci90_low_pct !== undefined && sf.ci90_high_pct !== undefined
          ? `${Number(sf.ci90_low_pct).toFixed(1)}% ~ ${Number(sf.ci90_high_pct) >= 0 ? '+' : ''}${Number(sf.ci90_high_pct).toFixed(1)}%`
          : '-9.0% ~ +22.0%');
    const penList = r.risk_penalties || [];
    const empStats = r.empirical_stats || {};
    const wrVal = r.empirical_cond_win_rate_pct ?? ex.empirical_cond_win_rate_pct ?? sf.empirical_cond_win_rate_pct ?? sf.win_rate_pct ?? empStats.win_rate_pct ?? 58;
    const condEv = r.empirical_cond_ev_pct ?? ex.empirical_cond_ev_pct ?? sf.empirical_cond_ev_pct;
    const remWinD = r.remaining_trading_days_to_exit ?? ex.remaining_trading_days_to_exit ?? sf.remaining_trading_days_to_exit ?? (sp.holding_days || r.expected_holding_days || '--');
    const winLine = (isOffRow && condEv !== null && condEv !== undefined)
      ? `<div class="cell-sub tnum">剩${_esc(remWinD)}日实证期望 ${fmtSigned(condEv)} · 胜率 ${Number(wrVal).toFixed(0)}%</div>`
      : `<div class="cell-sub tnum">历史胜率 ${Number(wrVal).toFixed(0)}%</div>`;

    const hasFlow = Math.abs(Number(r.net_passive_flow_yi || 0)) >= 0.01 || Number(r.flow_impact_days || 0) >= 0.01;
    const flowCell = hasFlow
      ? `${fmtSigned(r.net_passive_flow_yi, '亿')}<div class="cell-sub tnum">冲击 <strong>${Number(r.flow_impact_days || 0).toFixed(2)} 天</strong> · 日均 ${r.adv20_yi || '--'}亿</div><div class="cell-sub">${_esc(ex.cross_index_flow_summary || '')}</div>`
      : `<div>非调仓事件驱动</div><div class="cell-sub tnum">日均成交 ${r.adv20_yi || '--'} 亿</div>`;

    const riskBadge = renderRiskTierBadge(r.risk_tier_code, r.risk_tier_badge);
    const ccy = _ccySymbol(r);
    const limHtml = r.suggested_buy_limit_price ? `<div class="limit-px-note">限价 ≤${ccy}${Number(r.suggested_buy_limit_price).toFixed(2)}</div>` : '';
    const holdD = sp.holding_days || r.expected_holding_days || '';
    const extraWarns = [r.dividend_tax_warning, r.deletion_shield_warning, mapHarvestCn(ex.harvest_mode)]
      .filter(Boolean)
      .map(w => `<div class="warn-pill-inline">${_esc(w)}</div>`)
      .join(' ');

    const mobWarns = [
      r.dividend_tax_warning,
      r.deletion_shield_warning,
      mapHarvestShortCn(ex.harvest_mode),
      ex2Val > 5.0 ? `近2日超额 +${ex2Val.toFixed(1)}% (防追高)` : '',
      penList.length ? cleanTxt(penList[0].short || '有风险扣分') : '',
    ].filter(Boolean).map(w => `<span class="warn-pill-inline">${_esc(w)}</span>`).join('');
    const flowShort = hasFlow
      ? `被动买盘 ${Number(r.net_passive_flow_yi) >= 0 ? '+' : ''}${Number(r.net_passive_flow_yi).toFixed(1)}亿 (${Number(r.flow_impact_days || 0).toFixed(2)}天均量)`
      : `日均成交 ${r.adv20_yi || '--'} 亿 · ${penList.length ? cleanTxt(penList[0].short || '有扣分') : '排雷通过'}`;

    cardList.push(buildMobileDecisionCard({
      tone: isHeldMark ? 'hold' : (isBuy ? 'buy' : 'watch'),
      code: r.code,
      name: r.name,
      riskBadgeHtml: riskBadge,
      subLine: `#${idx + 1} · ${_esc(mapStrategyLabelCn(r.strategy_id))} · ${ccy}${Number(r.current_price || 0).toFixed(2)}${isHeldMark ? ' · 持仓' : ''}`,
      score: r.final_score,
      scoreTrend: r.score_trend,
      scoreGroup: 'index_rebalance',
      actionLabel: actLabel,
      actionCls: actCls,
      posNote: posPct > 0 ? `仓位 ${posPct.toFixed(1).replace(/\.0$/, '')}% (¥${refWan200.toFixed(1).replace(/\.0$/, '')}万)` : (isOffRow ? '未达买点' : `概率 ${(Number(r.inclusion_prob || 0) * 100).toFixed(0)}%`),
      barRightHtml: r.suggested_buy_limit_price ? `<span style="color:var(--accent);font-weight:600;">限价 ≤${ccy}${Number(r.suggested_buy_limit_price).toFixed(2)}</span>` : '',
      leftLabel: '买卖窗口与退出日',
      leftValueHtml: _esc(r.entry_window || '--'),
      leftSub: `${holdD ? `预计 ${holdD} 交易日 · ` : ''}退出 ${_esc(sp.target_exit_date || '--')}`,
      rightLabel: '单期期望与实证区间',
      rightValueHtml: `期望 ${fmtSigned(ev)} · 胜率 ${Number(wrVal).toFixed(0)}%`,
      rightSub: `区间 ${rngTxt}`,
      warnTagsHtml: mobWarns,
      reasonText: flowShort,
      detailOnClick: `openV2RecModal(${idx})`,
      detailLabel: '收益拆解 ›',
    }));

    return `<tr>
      <td><div class="cell-main">${_esc(r.code)} ${_esc(r.name)}${riskBadge}</div><div class="cell-sub tnum">${ccy}${Number(r.current_price || 0).toFixed(2)}${isHeldMark ? ' · 当前持仓' : ''}</div>${extraWarns}</td>
      <td><div class="cell-main">${_esc(mapStrategyLabelCn(r.strategy_id))}</div><div class="cell-sub">${_esc(r.index_code)} · ${_esc(mapEventCn(r.event_type))}</div></td>
      <td class="tnum">
        <div><span class="score-num">${Number(r.final_score || 0).toFixed(1)}</span> / 100 ${renderScoreDeltaInline(r.score_trend)}</div>
        <div class="cell-sub">排 #${idx + 1} · 全站统一期望口径</div>
        ${renderScoreHistoryTrigger(r.score_trend, r.code, r.name, 'index_rebalance')}
      </td>
      <td>${actionCell}</td>
      <td class="tnum">${flowCell}</td>
      <td class="tnum"><div><strong>${fmtSigned(ev)}</strong></div><div class="cell-sub">区间 ${rngTxt}</div>${winLine}</td>
      <td class="tnum"><div>${_esc(r.entry_window || '--')}</div>${limHtml}<div class="cell-sub">${holdD ? `预计 ${holdD} 交易日 · ` : ''}退出 ${_esc(sp.target_exit_date || '--')}</div></td>
      <td>
        <div>${penList.length ? `<span class="status-cell warn">${_esc(cleanTxt(penList[0].short || '有风险扣分'))}</span>` : '<span class="status-cell ok">排雷通过</span>'}</div>
        <div style="margin-top:4px;"><button type="button" class="text-action" onclick="openV2RecModal(${idx})">收益拆解</button></div>
      </td>
    </tr>`;
  }).join('');
  if (cardsBox) cardsBox.innerHTML = cardList.join('');
}

async function loadV2Recommendations(forceRefresh = false) {
  const tbody = document.getElementById('v2IdxSignalsBody');
  const cardsBox = document.getElementById('v2IdxSignalsCards');
  if (!tbody) return;
  try {
    const d = await apiJson(`/api/signals/recommendations?selection_mode=active_champion&indices=000300%2C000905&enable_companion=true&llm_top_n=0&top_k=32&force_refresh=${forceRefresh ? 'true' : 'false'}`);
    _v2RecBundle = d;
    _v2Recs = d.recommendations || [];
    renderV2RecStrategyControls();
    renderV2RecommendationsTable();
    renderV2ActivePanorama();
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--danger-ink);">加载候选评分榜失败: ${_esc(e.message)}</td></tr>`;
    if (cardsBox) cardsBox.innerHTML = `<p class="empty-note" style="color:var(--danger-ink);">加载候选评分榜失败: ${_esc(e.message)}</p>`;
  }
}

function renderV2OfficialFlows() {
  const inBody = document.getElementById('v2OfficialInflowBody');
  const outBody = document.getElementById('v2OfficialOutflowBody');
  const sel = document.getElementById('v2SelFlowFilter');
  if (!inBody || !outBody || !_v2OfficialFlows) return;
  const f = sel ? sel.value : 'ALL';
  const rows = Object.values(_v2OfficialFlows.by_code || {}).filter(r => {
    if (f === 'ALL') return true;
    if (f === 'OVERLAP') return Boolean(r.is_multi_index_overlap);
    return (r.events || []).some(e => e.index_code === f);
  });
  const inflows = rows.filter(r => Number(r.net_passive_flow_yi) > 0).sort((a, b) => Number(b.flow_impact_days) - Number(a.flow_impact_days)).slice(0, 15);
  const outflows = rows.filter(r => Number(r.net_passive_flow_yi) < 0).sort((a, b) => Number(a.flow_impact_days) - Number(b.flow_impact_days)).slice(0, 15);
  const mkRow = r => `<tr>
    <td><div class="cell-main">${_esc(r.code)} ${_esc(r.name)}</div><div class="cell-sub tnum">¥${r.current_price || '--'} · 日均 ${r.adv20_yi}亿</div></td>
    <td class="tnum">${fmtSigned(r.net_passive_flow_yi, '亿')}</td>
    <td class="tnum"><strong>${Number(r.flow_impact_days).toFixed(2)} 天</strong></td>
    <td>${(r.events || []).map(ev => `${_esc(ev.index_name)}(${ev.action === 'add' ? '+' : ''}${Number(ev.flow_yi).toFixed(1)}亿)`).join(' · ')}</td>
  </tr>`;
  inBody.innerHTML = inflows.map(mkRow).join('') || '<tr><td colspan="4">当前筛选下无净流入</td></tr>';
  outBody.innerHTML = outflows.map(mkRow).join('') || '<tr><td colspan="4">当前筛选下无净流出</td></tr>';
}

async function loadV2OfficialFlows(forceRefresh = false) {
  try {
    const d = await apiJson(`/api/index/official-rebalance-flows?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    _v2OfficialFlows = d;
    const sub = document.getElementById('v2OfficialFlowSub');
    if (sub && d.status === 'OK') {
      sub.textContent = `${d.cycle_id} 期官方调样 (公告日 ${d.announce_date} · 执行日 ${d.rebalance_close_date || '--'})：共影响 ${d.unique_stocks_impacted} 只，其中 ${d.multi_index_overlap_count} 只多指数共振。`;
    }
    renderV2OfficialFlows();
  } catch (e) {
    console.error(e);
  }
}

function openV2HkCandModal(idx) {
  const c = _v2HkCands[idx];
  if (!c) return;
  renderV2BreakdownModal({
    code: c.code,
    name: c.name,
    market: 'HK_CONNECT',
    strategy_label: '港股通恒生科技季检调权 (含T+2 + 92bp)',
    quant_score: c.final_score,
    risk_tier_code: c.risk_tier_code,
    risk_tier_badge: c.risk_tier_badge,
    suggested_buy_limit_price: c.suggested_buy_limit_price,
    expected_return_pct: c.expected_return_pct,
    return_interval_label: c.return_interval_label || '-5.5% ~ +12.5%',
    return_interval_win_pct: c.win_rate_pct || 60,
    planned_exit_date: c.planned_exit_date,
    timing: c.entry_window,
    catchup_advice: c.staged_or_rebuy_guidance || '',
    timing_note: c.plain_reason || '',
  });
}

async function loadV2HkConnectRadar(forceRefresh = false) {
  const cBody = document.getElementById('v2HkCandidatesBody');
  const cCards = document.getElementById('v2HkCandidatesCards');
  const qStrip = document.getElementById('v2HkQuarterStrip');
  const banner = document.getElementById('v2HkOverlapBanner');
  const avoidBox = document.getElementById('v2HkAvoidBox');
  const studyBox = document.getElementById('v2HkTimingStudyBody');
  const sub = document.getElementById('v2HkRadarSub');
  if (!cBody) return;
  try {
    const d = await apiJson(`/api/index/hk-connect-radar?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    _v2HkRadar = d;
    const ov = d.schedule_and_overlap || {};
    const hs = ov.current_hstech_cycle || {};
    if (sub && hs.cycle_id) {
      sub.textContent = `当前恒生季检 ${hs.cycle_id}（公告 ${_esc(hs.announce_date || '--')} · 调权收盘 ${_esc(hs.rebalance_close_date || '--')} · 卖出T+2解锁 ${_esc(ov.ashare_t2_unlock_date || '--')}）· ${_esc(hs.phase_label || '')}`;
    }
    if (banner) {
      const cls = Number(ov.recommended_count || 0) > 0 ? 'status-clear' : 'status-watch';
      banner.innerHTML = `<div class="exit-strip ${cls}" style="margin-top:0;">
        <div class="exit-head">
          <span class="exit-title">跨市场同台择优判定 · 当前对照门槛：${_esc(ov.competing_strategy_label || '--')} (${Number(ov.hurdle_score_100 || 0).toFixed(1)}分)</span>
        </div>
        <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">${_esc(ov.verdict_banner || '')}</div>
      </div>`;
    }
    const driftBox = document.getElementById('v2HkDriftBox');
    const sd = d.style_drift_and_etf_flow || {};
    if (driftBox && sd.constituent_count) {
      const redActive = Boolean(sd.redemption_pressure_active);
      const clsD = redActive ? 'status-watch' : 'status-clear';
      const hsFlow = Number(sd.hstech_15d_net_flow_yi || 0);
      const inFlow = Number(sd.hk_internet_5d_net_flow_yi || 0);
      driftBox.innerHTML = `<div class="exit-strip ${clsD}" style="margin-top:0;">
        <div class="exit-head">
          <span class="exit-title">恒生科技成分漂移 (${sd.prior_constituent_count || 30}→${sd.constituent_count}只) 与跨 ETF 资金申赎监测</span>
          <span class="status-cell ${redActive ? 'warn' : 'ok'}">${redActive ? `赎回折损 ${Number(sd.redemption_ev_drag_pct || -0.30).toFixed(2)}% 已生效` : '申赎平稳'}</span>
        </div>
        <div class="cell-sub" style="margin-top:5px;color:var(--ink-primary);">
          ${_esc(sd.style_drift_note || '')}
        </div>
        <div class="cell-sub" style="margin-top:4px;">
          近15日恒科ETF净流动：<strong>${fmtSigned(hsFlow)}亿</strong> · 港股通互联网(931637·15%上限)近5日：<strong>${fmtSigned(inFlow)}亿</strong> · ${_esc(sd.pure_internet_contrast_note || '')}
        </div>
      </div>`;
    }
    if (qStrip) {
      const qs = ov.four_quarters_overview || [];
      qStrip.innerHTML = qs.map(q => `
        <div class="metric-cell">
          <div class="metric-label">${_esc(q.quarter)}</div>
          <div class="metric-value" style="font-size:1rem;color:${q.overlap ? 'var(--warn-ink)' : 'var(--ok-ink)'};">${_esc(q.overlap_badge)}</div>
          <div class="metric-detail">${_esc(q.competing)} · ${_esc(q.rule_note)}</div>
        </div>
      `).join('');
    }
    const cands = d.candidates || [];
    _v2HkCands = cands;
    cBody.innerHTML = cands.map(c => {
      const isBuy = String(c.direction || '').includes('BUY') && Boolean(c.beats_hurdle);
      const badgeCls = isBuy ? 'ok' : (String(c.direction || '').includes('BUY') ? 'info' : 'warn');
      const riskBadge = renderRiskTierBadge(c.risk_tier_code, c.risk_tier_badge);
      const px = Number(c.current_price || 0);
      const lim = Number(c.suggested_buy_limit_price || 0);
      const refWan = Number(c.ref_amount_200w_wan || 0);
      const wPct = Number(c.target_weight_pct || 0);
      return `<tr>
        <td>
          <span class="status-cell ${badgeCls}">${_esc(c.action_label || '观察')}</span>${riskBadge}
          <div class="cell-sub tnum">${wPct > 0 ? `参考仓位 ${wPct}% (200万约 ¥${refWan.toFixed(0)}万)` : '暂不占用A股仓位'}</div>
        </td>
        <td class="tnum">
          <div class="cell-main">${_esc(c.code)} ${_esc(c.name)}</div>
          <div class="cell-sub">现价 ${px > 0 ? 'HK$' + px.toFixed(2) : '--'} · 权重变化 ${fmtSigned(c.est_weight_delta_pct)}</div>
        </td>
        <td class="tnum">
          <div><span class="score-num">${Number(c.final_score || 0).toFixed(1)}</span> / 100</div>
          <div class="cell-sub">全站统一口径 (扣92bp + T+2)</div>
        </td>
        <td class="tnum">
          <div>${_esc(c.entry_window || '--')}</div>
          ${lim > 0 ? `<div class="limit-px-note">建议最高限价：HK$${lim.toFixed(2)}</div>` : ''}
          <div class="cell-sub">占资 ${_esc(c.occupied_days_label || '--')} · 计划退出 ${_esc(c.planned_exit_date || '--')}</div>
        </td>
        <td class="tnum">
          <div>净期望 ${fmtSigned(c.expected_return_pct)}</div>
          <div class="cell-sub">区间 ${_esc(c.return_interval_label || '-5.5% ~ +12.5%')} · 胜率 ${Number(c.win_rate_pct || 60).toFixed(0)}%</div>
        </td>
        <td>
          <div>${_esc(c.plain_reason || '')}</div>
          ${c.staged_or_rebuy_guidance ? `<div class="cell-sub" style="color:var(--accent);">${_esc(c.staged_or_rebuy_guidance)}</div>` : ''}
        </td>
      </tr>`;
    }).join('') || '<tr><td colspan="6">当前非恒生季度调权发布/漂移期，暂无活跃港股通调权候选</td></tr>';
    if (cCards) {
      cCards.innerHTML = cands.length ? cands.map((c, idx) => {
        const isBuy = String(c.direction || '').includes('BUY') && Boolean(c.beats_hurdle);
        const badgeCls = isBuy ? 'ok' : (String(c.direction || '').includes('BUY') ? 'info' : 'warn');
        const px = Number(c.current_price || 0);
        const lim = Number(c.suggested_buy_limit_price || 0);
        const refWan = Number(c.ref_amount_200w_wan || 0);
        const wPct = Number(c.target_weight_pct || 0);
        return buildMobileDecisionCard({
          tone: isBuy ? 'buy' : 'watch',
          code: c.code,
          name: c.name,
          riskBadgeHtml: renderRiskTierBadge(c.risk_tier_code, c.risk_tier_badge),
          subLine: `现价 ${px > 0 ? 'HK$' + px.toFixed(2) : '--'} · 权重变化 ${fmtSigned(c.est_weight_delta_pct)}`,
          score: c.final_score,
          scoreMeta: '统一口径(扣92bp+T+2)',
          actionLabel: c.action_label || '观察',
          actionCls: badgeCls,
          posNote: wPct > 0 ? `仓位 ${wPct}% (¥${refWan.toFixed(0)}万)` : '暂不占A股仓位',
          barRightHtml: lim > 0 ? `<span style="color:var(--accent);font-weight:600;">限价 ≤HK$${lim.toFixed(2)}</span>` : '',
          leftLabel: '窗口与退出日',
          leftValueHtml: _esc(c.entry_window || '--'),
          leftSub: `占资 ${_esc(c.occupied_days_label || '--')} · 退出 ${_esc(c.planned_exit_date || '--')}`,
          rightLabel: '净期望与实证区间',
          rightValueHtml: `期望 ${fmtSigned(c.expected_return_pct)} · 胜率 ${Number(c.win_rate_pct || 60).toFixed(0)}%`,
          rightSub: `区间 ${_esc(c.return_interval_label || '-5.5% ~ +12.5%')}`,
          reasonText: c.plain_reason || '',
          detailOnClick: `openV2HkCandModal(${idx})`,
        });
      }).join('') : '<p class="empty-note">当前非恒生季度调权发布/漂移期，暂无活跃港股通调权候选</p>';
    }

    const trims = d.avoid_trims || [];
    if (avoidBox) {
      avoidBox.innerHTML = trims.length
        ? `<div class="exit-strip status-watch" style="margin-top:0;">
            <div class="exit-head"><span class="exit-title">港股通权重越界压仓 / 剔除规避名单 (E-0 前实证跑输 -1.58%)</span></div>
            <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">
              ${trims.slice(0, 6).map(t => `<strong>${_esc(t.code)} ${_esc(t.name)}</strong> (${_esc(t.index_name)} ${t.current_weight_pct}%→${t.cap_pct ?? t.target_cap_pct ?? 8}%, 估卖${Math.abs(Number(t.est_passive_flow_yi || 0)).toFixed(0)}亿)`).join(' · ')}
            </div>
          </div>`
        : '';
    }

    const emp = d.empirical_study || {};
    const empRows = emp.comparison_rows || [];
    if (studyBox) {
      const l26 = emp.live_2026_12_cycle || {};
      const l26Note = l26.available
        ? `<div class="cell-sub" style="margin-bottom:10px;color:var(--accent);"><strong>本期实盘检验 (${_esc(l26.announced_at || '2026-11-20')} 恒科30→50扩编)：</strong>20只新纳入股自公告次日(11-23)开盘至 ${l26.latest_bar || '--'} 平均跑赢恒科 <strong>${fmtSigned(l26.adds_mean_ex_pct)}</strong>；实证表明首波未上车者中后段直接追高胜率骤降，必须严格等待回踩≥3%或留守A股。</div>`
        : '';
      studyBox.innerHTML = empRows.length ? `
        ${l26Note}
        <div class="table-scroll"><table>
          <thead>
            <tr><th>交易模式 / 窗口期</th><th>适用池</th><th>样本数</th><th>毛超额</th><th>扣92bp后净超额</th><th>含T+2占资天</th><th>O6机会成本</th><th>相对O6净增值</th><th>命中胜率</th><th>核心结论</th></tr>
          </thead>
          <tbody>${empRows.map(r => `<tr>
            <td><strong>${_esc(r.strategy_label)}</strong></td>
            <td>${_esc(r.pool)}</td>
            <td class="tnum">${r.n}</td>
            <td class="tnum">${fmtSigned(r.gross_pct)}</td>
            <td class="tnum">${fmtSigned(r.net_pct)}</td>
            <td class="tnum">${Number(r.occ_days || 0).toFixed(1)} 天</td>
            <td class="tnum">-${Number(r.opp_o6_pct || 0).toFixed(2)}%</td>
            <td class="tnum"><strong>${fmtSigned(r.nva_o6_pct)}</strong></td>
            <td class="tnum">${Number(r.win_rate_pct || 0).toFixed(1)}%</td>
            <td class="cell-sub">${_esc(r.note || '')}</td>
          </tr>`).join('')}</tbody>
        </table></div>
      ` : '<div class="cell-sub">暂无港股通多窗口实证对比缓存</div>';
    }

    const instBox = document.getElementById('v2InstParamStudyBody');
    const inst = d.institutional_param_study || {};
    const instRows = inst.rows || [];
    if (instBox) {
      instBox.innerHTML = instRows.length ? `
        <div class="table-scroll"><table>
          <thead>
            <tr><th>实验编号与主题</th><th>最优方案</th><th>样本外核心实证表现</th><th>制度策略升级决策</th></tr>
          </thead>
          <tbody>${instRows.map(r => `<tr>
            <td><strong>${_esc(r.exp_id)} · ${_esc(r.title)}</strong></td>
            <td><span class="status-cell ok">${_esc(r.best_variant)}</span></td>
            <td class="tnum">${_esc(r.metric_summary)}</td>
            <td class="cell-sub">${_esc(r.vs_baseline)}</td>
          </tr>`).join('')}</tbody>
        </table></div>
      ` : '<div class="cell-sub">暂无制度策略参数网格优化缓存（可通过服务端研究脚本生成）</div>';
    }
  } catch (e) {
    cBody.innerHTML = `<tr><td colspan="6" style="color:var(--danger-ink);">加载港股通雷达失败: ${_esc(e.message)}</td></tr>`;
    if (cCards) cCards.innerHTML = `<p class="empty-note" style="color:var(--danger-ink);">加载港股通雷达失败: ${_esc(e.message)}</p>`;
  }
}

async function loadV2Accuracy(forceRefresh = false) {
  const box = document.getElementById('v2AccuracyBox');
  if (!box) return;
  try {
    const d = await apiJson(`/api/signals/accuracy?model_type=ensemble&force_refresh=${forceRefresh ? 'true' : 'false'}`);
    box.innerHTML = Object.entries(d).map(([idx, s]) => `
      <div style="margin-bottom:12px;">
        <div class="cell-main tnum">指数 ${idx}：平均 Top-K 命中率 ${(s.avg_precision_top_k * 100).toFixed(1)}% · ROC-AUC ${s.avg_roc_auc.toFixed(3)}</div>
        <div class="cell-sub tnum">${(s.per_cycle || []).slice(-4).map(c => {
          const pk = Object.keys(c).find(k => k.startsWith('precision_at_'));
          return `${c.cycle_id} (${(c[pk] * 100).toFixed(0)}%)`;
        }).join(' · ')}</div>
      </div>
    `).join('');
  } catch (e) {
    box.textContent = `加载失败: ${e.message}`;
  }
}

// ── Tab 3: U3 O6 Dashboard ──
function setV2U3TopN(n) {
  _v2U3TopN = Number(n || 5);
  document.querySelectorAll('#v2U3TopNSeg .seg-btn').forEach(b => {
    b.classList.toggle('active', Number(b.dataset.topn) === _v2U3TopN);
  });
  loadV2U3Dashboard(false);
}

function renderV2U3Rotation(rot, dash) {
  const body = document.getElementById('v2U3RotationBody');
  const exitBox = document.getElementById('v2U3ExitBox');
  const meta = document.getElementById('v2U3RotMeta');
  if (!body) return;
  const cleanTxt = s => String(s || '').replace(/[\u{1F300}-\u{1FAFF}✅⚠️🔴🟡🟢🔒🔄🎯📘]/gu, '').trim();
  const modeLbl = (dash && dash.score_mode === 'INTRADAY_LIVE') ? '盘中实时价算分' : '官方收盘日线算分';
  if (meta) meta.textContent = `最新评分：${(dash && dash.score_updated_at_bj) || '--'} (${modeLbl}) · 满 3 交易日按宽缓冲防摩擦换弱留强`;
  if (!rot) {
    body.innerHTML = '<p class="empty-note">暂无全天候 O6 在持换仓体检数据。</p>';
    return;
  }
  const evals = rot.holding_evaluations || [];
  const buys = rot.buy_fills || [];
  const rotCardsHtml = evals.length ? evals.map(h => {
    const isSwap = h.action === 'SWAP_SELL';
    const isMiss = h.status_code === 'DATA_UNAVAILABLE';
    const stCls = isSwap ? 'danger' : (isMiss ? 'warn' : 'ok');
    const rkTxt = h.cur_rank >= 9999 ? '暂未评分' : `#${h.cur_rank}`;
    const ePx = Number(h.entry_price || 0).toFixed(2);
    const lPx = Number(h.live_price || 0).toFixed(2);
    return buildMobileDecisionCard({
      tone: isSwap ? 'sell' : 'hold',
      code: h.code,
      name: h.name,
      subLine: `${_esc(h.industry || '')} · 排 ${rkTxt}`,
      score: h.cur_score_100,
      scoreTrend: h.score_trend,
      scoreGroup: 'u3_o6',
      actionLabel: cleanTxt(h.status_badge || '拿稳不动'),
      actionCls: stCls,
      posNote: `仓位 ${h.weight_pct}%`,
      barRightHtml: `¥${ePx} → <strong>¥${lPx}</strong> · ${fmtSigned(h.cum_ret_pct)}`,
      leftLabel: '持有天数',
      leftValueHtml: `已持 ${h.hold_days} 交易日`,
      rightLabel: '对比门外最强股',
      rightValueHtml: _esc(h.gap_plain || '--'),
      reasonText: h.advice || '',
    });
  }).join('') : '';
  const holdsHtml = evals.length ? `<div class="table-scroll desk-only"><table>
    <thead><tr>
      <th>当前持仓</th>
      <th>持仓天数与价格</th>
      <th>累计盈亏</th>
      <th>最新排名与评分</th>
      <th>对比门外最强股</th>
      <th>操作建议</th>
    </tr></thead>
    <tbody>${evals.map(h => {
      const isSwap = h.action === 'SWAP_SELL';
      const isMiss = h.status_code === 'DATA_UNAVAILABLE';
      const stCls = isSwap ? 'danger' : (isMiss ? 'warn' : 'ok');
      const rkTxt = h.cur_rank >= 9999 ? '暂未评分' : `#${h.cur_rank}`;
      const scHtml = (h.cur_score_100 !== null && h.cur_score_100 !== undefined)
        ? `<span class="score-num">${Number(h.cur_score_100).toFixed(1)}</span> 分`
        : `<strong style="color:var(--warn-ink);">暂缺</strong>`;
      return `<tr>
        <td><div class="cell-main">${_esc(h.code)} ${_esc(h.name)}</div><div class="cell-sub tnum">仓位 ${h.weight_pct}% · ${_esc(h.industry || '')}</div></td>
        <td class="tnum">已持 ${h.hold_days} 交易日<div class="cell-sub">¥${Number(h.entry_price || 0).toFixed(2)} → ¥${Number(h.live_price || 0).toFixed(2)}</div></td>
        <td class="tnum">${fmtSigned(h.cum_ret_pct)}</td>
        <td class="tnum"><div>排 <strong>${rkTxt}</strong> · ${scHtml} ${renderScoreDeltaInline(h.score_trend)}</div>${renderScoreHistoryTrigger(h.score_trend, h.code, h.name, 'u3_o6')}</td>
        <td class="tnum">${_esc(h.gap_plain || '--')}</td>
        <td><span class="status-cell ${stCls}">${_esc(cleanTxt(h.status_badge || '拿稳不动'))}</span><div class="cell-sub">${_esc(h.advice || '')}</div></td>
      </tr>`;
    }).join('')}</tbody>
  </table></div>
  <div class="m-card-list mob-only">${rotCardsHtml}</div>` : '';

  const buysHtml = buys.length ? `<div class="sheet-block">
    <h3 class="block-h3">建议同步换入标的 (${buys.length} 只)</h3>
    <div class="exit-list">${buys.map(b => `
      <div class="exit-row tnum">
        <strong>${_esc(b.code)} ${_esc(b.name)}</strong> (${_esc(b.industry || '')}) · 排 #${b.rank} · <strong>${Number(b.score_100 || 0).toFixed(1)} 分</strong> · ¥${Number(b.close || 0).toFixed(2)} · 10 日预期超额 ${fmtSigned(b.expected_10d_excess_pct ?? 1.0)}
      </div>
    `).join('')}</div>
  </div>` : '';

  body.innerHTML = `
    <div style="padding-bottom:12px;border-bottom:1px solid var(--border);margin-bottom:12px;">
      <div class="cell-main">${_esc(cleanTxt(rot.headline || '当前持仓稳健'))}</div>
      <div class="cell-sub">${_esc(rot.rule_summary || '')}</div>
    </div>
    ${holdsHtml}
    ${buysHtml}
  `;
  if (exitBox) {
    exitBox.innerHTML = buildExitGuidanceHtml(rot.exit_guidance, 'v2U3ExitStrip', 'O6 持仓退出预警与门槛说明');
  }
}

function openV2U3CandModal(kind, idx) {
  const h = kind === 'reserve' ? _v2U3Reserves[idx] : _v2U3Buys[idx];
  if (!h) return;
  const mv = h.model_votes || {};
  const bd = Object.entries(mv).map(([k, v]) => ({
    label: `子模型 ${k.toUpperCase()} 投票分`,
    detail: `行业 ${_esc(h.industry || '--')} · 流通市值 ${h.fcap_yi || '--'}亿`,
    delta_pct: Number(v || 0),
  }));
  const cleanTxt = s => String(s || '').replace(/[\u{1F300}-\u{1FAFF}✅⚠️🔴🟠🟡⏳🟢]/gu, '').trim();
  const badgesTxt = (h.risk_badges || []).map(cleanTxt).filter(Boolean).join(' · ');
  renderV2BreakdownModal({
    code: h.code,
    name: h.name,
    market: 'A_SHARE',
    score_group: 'u3_o6',
    strategy_label: `全天候中小盘 O6 · ${_esc(h.industry || '')}`,
    quant_score: h.score_100,
    risk_tier_code: h.risk_tier_code,
    risk_tier_badge: h.risk_tier_badge,
    suggested_buy_limit_price: h.suggested_buy_limit_price,
    current_price: h.close,
    expected_return_pct: h.expected_10d_excess_pct ?? 0.96,
    return_interval_label: h.expected_return_range_80 || '-7.0% ~ +9.5%',
    return_interval_win_pct: h.empirical_win_rate_pct || 57.5,
    planned_exit_date: h.hold_window_text || (_v2U3Dash && _v2U3Dash.planned_exit_date_10d) || '--',
    timing: h.buy_window_text || '',
    timing_note: [h.plain_reason, badgesTxt].filter(Boolean).join('；'),
    ev_breakdown: bd,
  });
}

async function loadV2U3Dashboard(forceRefresh = false) {
  const strict = Boolean((document.getElementById('v2ChkU3Strict') || {}).checked);
  const body = document.getElementById('v2U3BuyBody');
  const cardsBox = document.getElementById('v2U3BuyCards');
  const resCardsBox = document.getElementById('v2U3ReserveCards');
  try {
    const d = await apiJson(`/api/u3-multifactor/dashboard?top_n=${_v2U3TopN}&strict_veto=${strict ? 'true' : 'false'}&force_refresh=${forceRefresh ? 'true' : 'false'}&include_intraday=true`);
    _v2U3Dash = d;
    const st = d.selected_mode_stats || {};
    const mm = d.model_meta || {};

    const strip = document.getElementById('v2U3Metrics');
    if (strip) {
      strip.innerHTML = `
        <div class="metric-cell">
          <div class="metric-label">策略长期年化预期 (精选 ${st.top_n || _v2U3TopN} 只)</div>
          <div class="metric-value" style="color:var(--ok-ink);">+${st.oos_8yr_cagr_abs_pct || 29.4}% / 年</div>
          <div class="metric-detail">双周超中证 1000 +${st.oos_8yr_excess_pct || 24.6}%/年 (IR ${st.oos_8yr_ir || 1.04}) · 逐日宽缓冲轮动 +32.5%/年 (IR 1.65)</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">单期 10 日组合期望与 80% 区间</div>
          <div class="metric-value">+${st.port_10d_mean_abs_pct || 1.15}%</div>
          <div class="metric-detail">区间 ${st.port_10d_range_80 || '-4.8% ~ +6.7%'} · 跑赢胜率 ${st.per_win_ex_pct || 57.0}% · 最大回撤 ${st.oos_8yr_mdd_pct || -24.1}%</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">本期买卖窗口与换手量</div>
          <div class="metric-value">${_esc(d.target_action_date || '--')}</div>
          <div class="metric-detail">计划到期检验：${_esc(d.planned_exit_date_10d || '--')} · 每期仅换约 ${st.avg_trades_per_rebal || 2.7} 只</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">仓位纪律与自动维护</div>
          <div class="metric-value">每只 ${st.weight_per_stock_pct || 20}% · 同行业 ≤${st.max_per_industry || 2} 只</div>
          <div class="metric-detail">工作日 18:30 自动更新 · 下次季度重训 ${_esc(mm.next_auto_refit_date || '--')}</div>
        </div>
      `;
    }

    renderV2U3Rotation(d.daily_rotation_advice, d);

    const ttl = document.getElementById('v2U3BuyTitle');
    const sub = document.getElementById('v2U3BuySub');
    if (ttl) ttl.textContent = `本期精选 ${d.top_n || _v2U3TopN} 只买入清单`;
    if (sub) sub.textContent = `建议买入：${d.target_action_date} 09:31 到 09:45 限价 · 检验日：${d.planned_exit_date_10d}（暴涨且排名转弱才止盈，主升浪续持，不设机械价格止损）`;

    const relayEl = document.getElementById('v2U3RelayBanner');
    if (relayEl && d.relay_status) {
      const rs = d.relay_status;
      const cls = rs.status_code === 'INDEX_HARVEST' ? 'status-watch' : (rs.status_code === 'INDEX_WINDOW' ? 'status-clear' : 'status-clear');
      relayEl.innerHTML = `<div class="exit-strip ${cls}" style="margin-top:0;margin-bottom:14px;">
        <div class="exit-head"><span class="exit-title">${_esc(rs.headline || '全天候接力状态')}</span></div>
        <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">${_esc(rs.detail || '')}</div>
      </div>`;
    }

    const dc = d.data_completeness || {};
    const cPill = document.getElementById('v2CninfoPill');
    const cPop = document.getElementById('v2CninfoPopover');
    if (cPill) {
      cPill.textContent = dc.pill_text || `公告排雷 ${dc.cninfo_verified_count || 0}/${dc.cninfo_total_count || 0}`;
      cPill.style.borderColor = dc.all_complete ? 'var(--ok-ink)' : 'var(--warn-ink)';
      cPill.style.color = dc.all_complete ? 'var(--ok-ink)' : 'var(--warn-ink)';
    }
    if (cPop) {
      const unv = dc.unverified_stocks || [];
      const blocked = dc.hard_blocked_items || [];
      cPop.innerHTML = `
        <div><strong>巨潮公告与多表排雷体检</strong></div>
        <div class="cell-sub" style="margin-top:4px;">${_esc(dc.user_reminder || '已核验全部精选标的')}</div>
        ${blocked.length ? `<div class="cell-sub" style="margin-top:6px;color:var(--danger-ink);">硬门禁自动剔除 (${dc.hard_blocked_count || blocked.length} 只)：${blocked.slice(0, 5).map(b => `${_esc(b.code)} ${_esc(b.name)}(${_esc(b.reason)})`).join('；')}</div>` : ''}
        ${unv.length ? `<div class="cell-sub" style="margin-top:6px;color:var(--warn-ink);">暂缺近30日巨潮直连 (${unv.length} 只 · 仅按本地表评分)：${unv.slice(0, 5).map(u => `${_esc(u.code)} ${_esc(u.name)}`).join('、')}</div>` : ''}
      `;
    }

    if (body) {
      const rows = d.holdings || d.holdings_top25 || [];
      _v2U3Buys = rows;
      const cleanTxt = s => String(s || '').replace(/[\u{1F300}-\u{1FAFF}✅⚠️🔴🟠🟡⏳🟢]/gu, '').trim();
      body.innerHTML = rows.map(h => {
        const wPct = Number(h.target_weight_pct || 20);
        const refWan200 = wPct * 2.0;
        const mv = h.model_votes || {};
        const mvTip = Object.entries(mv).map(([k, v]) => `${k.toUpperCase()}:${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(1)}`).join(' · ');
        const limPx = Number(h.suggested_buy_limit_price || (Number(h.close || 0) > 0 ? Number(h.close) * 1.03 : 0));
        const ex10 = h.expected_10d_excess_pct ?? 0.96;
        const riskHtml = renderRiskTierBadge(h.risk_tier_code, h.risk_tier_badge);
        return `<tr>
          <td><span class="status-cell ok">${_esc(cleanTxt(h.action_label || '建议买入'))}</span><div class="cell-sub tnum">第 ${h.slot} 只</div></td>
          <td><div class="cell-main">${_esc(h.code)} ${_esc(h.name)}${riskHtml}</div><div class="cell-sub tnum">${_esc(h.industry)} · ¥${Number(h.close || 0).toFixed(2)} (${fmtSigned(h.pct_chg_1d)}) · 流通 ${h.fcap_yi}亿</div>${limPx > 0 ? `<div class="limit-px-note">建议最高买入限价：¥${limPx.toFixed(2)}</div>` : ''}</td>
          <td class="tnum" title="${_esc(mvTip)}">
            <div><span class="score-num">${Number(h.score_100 || 0).toFixed(1)}</span> / 100 ${renderScoreDeltaInline(h.score_trend)}</div>
            <div class="cell-sub">全站统一期望口径</div>
            ${renderScoreHistoryTrigger(h.score_trend, h.code, h.name, 'u3_o6')}
          </td>
          <td class="tnum"><strong>${wPct.toFixed(0)}%</strong><div class="cell-sub">200万约 ¥${refWan200.toFixed(0)}万</div></td>
          <td class="tnum"><div>买：${_esc(h.buy_window_text || '')}</div><div class="cell-sub">持：${_esc(h.hold_window_text || '')}</div></td>
          <td class="tnum"><div>10日预期 ${fmtSigned(h.expected_10d_abs_pct ?? 1.15)} (超 ${fmtSigned(ex10)})</div><div class="cell-sub">区间 ${_esc(h.expected_return_range_80 || '-7.0% ~ +9.5%')} · 胜率 ${h.empirical_win_rate_pct || 57.5}%</div></td>
          <td><div>${_esc(h.plain_reason || '')}</div><div class="cell-sub">${(h.risk_badges || []).map(cleanTxt).join(' · ')}</div></td>
        </tr>`;
      }).join('') || '<tr><td colspan="7">暂无精选标的</td></tr>';
      if (cardsBox) {
        cardsBox.innerHTML = rows.length ? rows.map((h, idx) => {
          const wPct = Number(h.target_weight_pct || 20);
          const refWan200 = wPct * 2.0;
          const limPx = Number(h.suggested_buy_limit_price || (Number(h.close || 0) > 0 ? Number(h.close) * 1.03 : 0));
          const ex10 = h.expected_10d_excess_pct ?? 0.96;
          return buildMobileDecisionCard({
            tone: 'buy',
            code: h.code,
            name: h.name,
            riskBadgeHtml: renderRiskTierBadge(h.risk_tier_code, h.risk_tier_badge),
            subLine: `#${h.slot} · ${_esc(h.industry)} · ¥${Number(h.close || 0).toFixed(2)} (${fmtSigned(h.pct_chg_1d)})`,
            score: h.score_100,
            scoreTrend: h.score_trend,
            scoreGroup: 'u3_o6',
            actionLabel: cleanTxt(h.action_label || '建议买入'),
            actionCls: 'ok',
            posNote: `${wPct.toFixed(0)}% (¥${refWan200.toFixed(0)}万)`,
            barRightHtml: limPx > 0 ? `<span style="color:var(--accent);font-weight:600;">限价 ≤¥${limPx.toFixed(2)}</span>` : '',
            leftLabel: '买卖与持有窗口',
            leftValueHtml: _esc(h.buy_window_text || '--'),
            leftSub: _esc(h.hold_window_text || ''),
            rightLabel: '10日预期与区间',
            rightValueHtml: `超 ${fmtSigned(ex10)} · 胜率 ${h.empirical_win_rate_pct || 57.5}%`,
            rightSub: `区间 ${_esc(h.expected_return_range_80 || '-7.0% ~ +9.5%')}`,
            reasonText: h.plain_reason || '',
            detailOnClick: `openV2U3CandModal('buy', ${idx})`,
          });
        }).join('') : '<p class="empty-note">暂无精选标的</p>';
      }
    }

    const resBody = document.getElementById('v2U3ReserveBody');
    if (resBody) {
      const resRows = (d.reserve_candidates || d.reserve_candidates_26_35 || []).slice(0, 5);
      _v2U3Reserves = resRows;
      resBody.innerHTML = resRows.map((h, i) => {
        const limPx = Number(h.suggested_buy_limit_price || (Number(h.close || 0) > 0 ? Number(h.close) * 1.03 : 0));
        const ex10 = h.expected_10d_excess_pct ?? 0.8;
        return `<tr>
          <td class="tnum"><strong>递补 #${i + 1}</strong></td>
          <td><div class="cell-main">${_esc(h.code)} ${_esc(h.name)}</div><div class="cell-sub">${_esc(h.industry || '')} · 流通 ${h.fcap_yi || '--'}亿</div></td>
          <td class="tnum"><span class="score-num">${Number(h.score_100 || 0).toFixed(1)}</span> / 100</td>
          <td class="tnum">¥${Number(h.close || 0).toFixed(2)}${limPx > 0 ? `<div class="limit-px-note">限价 ≤¥${limPx.toFixed(2)}</div>` : ''}</td>
          <td class="tnum">递补替代仓<div class="cell-sub">200万约 ¥30~40万</div></td>
          <td class="tnum"><div>超额 ${fmtSigned(ex10)}</div><div class="cell-sub">区间 ${_esc(h.expected_return_range_80 || '-7.0% ~ +9.5%')}</div></td>
          <td><div>${_esc(h.plain_reason || '')}</div><div class="cell-sub">${(h.risk_badges || []).join(' · ')}</div></td>
        </tr>`;
      }).join('') || '<tr><td colspan="7">暂无递补候选</td></tr>';
      if (resCardsBox) {
        resCardsBox.innerHTML = resRows.length ? resRows.map((h, i) => {
          const limPx = Number(h.suggested_buy_limit_price || (Number(h.close || 0) > 0 ? Number(h.close) * 1.03 : 0));
          const ex10 = h.expected_10d_excess_pct ?? 0.8;
          return buildMobileDecisionCard({
            tone: 'watch',
            code: h.code,
            name: h.name,
            subLine: `递补 #${i + 1} · ${_esc(h.industry || '')} · ¥${Number(h.close || 0).toFixed(2)}`,
            score: h.score_100,
            scoreGroup: 'u3_o6',
            actionLabel: `递补 #${i + 1}`,
            actionCls: 'info',
            posNote: '200万约 ¥30~40万',
            barRightHtml: limPx > 0 ? `<span style="color:var(--accent);font-weight:600;">限价 ≤¥${limPx.toFixed(2)}</span>` : '',
            leftLabel: '流通规模',
            leftValueHtml: `${h.fcap_yi || '--'} 亿`,
            rightLabel: '10日超额与区间',
            rightValueHtml: fmtSigned(ex10),
            rightSub: _esc(h.expected_return_range_80 || '-7.0% ~ +9.5%'),
            reasonText: h.plain_reason || '',
            detailOnClick: `openV2U3CandModal('reserve', ${i})`,
          });
        }).join('') : '<p class="empty-note">暂无递补候选</p>';
      }
    }
  } catch (e) {
    if (body) body.innerHTML = `<tr><td colspan="7" style="color:var(--danger-ink);">加载全天候精选失败: ${_esc(e.message)}</td></tr>`;
    if (cardsBox) cardsBox.innerHTML = `<p class="empty-note" style="color:var(--danger-ink);">加载全天候精选失败: ${_esc(e.message)}</p>`;
  }
}

// ── Modals ──
function openV2DetailModal(kind, idx) {
  if (!_v2Orders) return;
  const listMap = { sell: _v2Orders.sell_orders || [], buy: _v2Orders.buy_orders || [], hold: _v2Orders.hold_positions || [], fresh4: _v2Orders.fresh_top4_plan || [] };
  const item = (listMap[kind] || [])[idx];
  if (!item) return;
  renderV2BreakdownModal(item);
}

function openV2RecModal(idx) {
  const r = _v2DisplayedRecs[idx] || _v2Recs[idx];
  if (!r) return;
  const sf = r.scenario_forecast || {};
  const sp = r.sell_plan || {};
  const ex = r.extra || {};
  renderV2BreakdownModal({
    code: r.code,
    name: r.name,
    market: r.market,
    strategy_label: mapStrategyLabelCn(r.strategy_id) + ' · ' + (r.index_code || ''),
    quant_score: r.final_score,
    risk_tier_code: r.risk_tier_code,
    risk_tier_badge: r.risk_tier_badge,
    suggested_buy_limit_price: r.suggested_buy_limit_price,
    gap_up_score_rule: r.gap_up_score_rule,
    dividend_tax_warning: r.dividend_tax_warning,
    deletion_shield_warning: r.deletion_shield_warning,
    expected_return_pct: sf.expected_excess_pct ?? r.expected_return_pct,
    capital_annualized_return_pct: r.capital_annualized_return_pct || 60,
    ev_breakdown: sf.breakdown || r.expected_return_breakdown || [],
    risk_penalties: r.risk_penalties || [],
    net_passive_flow_yi: r.net_passive_flow_yi,
    flow_impact_days: r.flow_impact_days,
    planned_exit_date: sp.target_exit_date,
    timing: r.entry_window,
    recent_10d_abs_pct: r.recent_10d_abs_pct ?? ex.recent_10d_abs_pct ?? 0,
    recent_10d_excess_pct: r.recent_10d_excess_pct ?? ex.recent_10d_excess_pct ?? 0,
    recent_2d_abs_pct: r.recent_2d_abs_pct ?? ex.recent_2d_abs_pct ?? 0,
    recent_2d_excess_pct: r.recent_2d_excess_pct ?? ex.recent_2d_excess_pct ?? 0,
    spike_2d_ev_penalty_pct: r.spike_2d_ev_penalty_pct ?? ex.spike_2d_ev_penalty_pct ?? 0,
    ann_pulse_abs_pct: r.ann_pulse_abs_pct ?? ex.ann_pulse_abs_pct ?? sf.ann_pulse_abs_pct ?? 0,
    ann_pulse_excess_pct: r.ann_pulse_excess_pct ?? ex.ann_pulse_excess_pct ?? sf.ann_pulse_excess_pct ?? 0,
    ann_pulse_ev_penalty_pct: r.ann_pulse_ev_penalty_pct ?? ex.ann_pulse_ev_penalty_pct ?? sf.ann_pulse_ev_penalty_pct ?? 0,
    remaining_trading_days_to_exit: r.remaining_trading_days_to_exit ?? ex.remaining_trading_days_to_exit ?? sf.remaining_trading_days_to_exit ?? null,
    empirical_cond_ev_pct: r.empirical_cond_ev_pct ?? ex.empirical_cond_ev_pct ?? sf.empirical_cond_ev_pct ?? null,
    empirical_cond_win_rate_pct: r.empirical_cond_win_rate_pct ?? ex.empirical_cond_win_rate_pct ?? sf.empirical_cond_win_rate_pct ?? null,
    is_official_confirmed: Boolean(r.is_official_confirmed || ex.is_official_announced),
  });
}

function renderV2BreakdownModal(item) {
  const modal = document.getElementById('v2DetailModal');
  const title = document.getElementById('v2DetailTitle');
  const sub = document.getElementById('v2DetailSub');
  const body = document.getElementById('v2DetailBody');
  if (!modal || !body) return;
  const qScore = item.quant_score !== undefined && item.quant_score !== null ? Number(item.quant_score).toFixed(1) : '--';
  const bd = Array.isArray(item.ev_breakdown) ? item.ev_breakdown : [];
  const risks = Array.isArray(item.risk_penalties) ? item.risk_penalties : [];
  if (title) title.textContent = `${item.code} ${item.name} 买卖依据与指标拆解`;
  if (sub) sub.textContent = `${item.strategy_label || ''} · 全站统一期望口径 (${qScore} / 100)`;

  const condEvVal = item.empirical_cond_ev_pct;
  const condWrVal = item.empirical_cond_win_rate_pct;
  const remWinModal = item.remaining_trading_days_to_exit ?? item.remaining_trading_days ?? '--';
  const annPulseNote = (item.is_official_confirmed && item.ann_pulse_excess_pct !== undefined && item.ann_pulse_excess_pct !== null)
    ? ` · 官宣以来累计超额 ${fmtSigned(item.ann_pulse_excess_pct)}`
    : '';
  const condRowHtml = (condEvVal !== null && condEvVal !== undefined)
    ? `<div class="kv-row"><div><div><strong>剩余窗口实证校准期望（17期保序回归）</strong></div><div class="cell-sub">按剩余 ${_esc(remWinModal)} 交易日及17个历史周期单调保序回归校准（剔除基准乐观偏差${_esc(annPulseNote)}）</div></div><strong>${fmtSigned(condEvVal)} (校准胜率 ${Number(condWrVal || 50).toFixed(1)}%)</strong></div>`
    : '';
  const ccy = _ccySymbol(item);
  const hasEntryPx = item.entry_price !== undefined && item.entry_price !== null && Number(item.entry_price) > 0;
  const hasCurPx = item.current_price !== undefined && item.current_price !== null && Number(item.current_price) > 0;
  const pxRowHtml = hasEntryPx
    ? `<div class="kv-row"><span>成本与现价 / 浮盈</span><strong>${ccy}${Number(item.entry_price).toFixed(2)} → ${hasCurPx ? ccy + Number(item.current_price).toFixed(2) : '--'} (${fmtSigned(item.pnl_pct)})</strong></div>`
    : (hasCurPx ? `<div class="kv-row"><span>最新参考价</span><strong>${ccy}${Number(item.current_price).toFixed(2)}</strong></div>` : '');
  const rangeRowHtml = item.return_interval_label
    ? `<div class="kv-row"><span>大概率实证区间</span><strong>${_esc(item.return_interval_label)}${item.return_interval_win_pct ? ` · 胜率 ${Number(item.return_interval_win_pct).toFixed(0)}%` : ''}</strong></div>`
    : '';
  const trajBtnHtml = item.code
    ? `<div style="margin-bottom:12px;"><button type="button" class="btn-ghost" style="width:100%;" onclick="closeV2Modal('v2DetailModal');openV2ScoreHistModal('${_esc(item.code)}','${_esc(item.name || '')}','${_esc(item.score_group || 'index_rebalance')}')">查看评分与股价变化轨迹 ›</button></div>`
    : '';
  const limPxRowHtml = (() => {
    if (!item.suggested_buy_limit_price) return '';
    const rawRule = String(item.gap_up_score_rule || '').trim();
    const limPxFixed = Number(item.suggested_buy_limit_price).toFixed(2);
    const limDisp = rawRule
      ? (rawRule.includes(limPxFixed)
          ? _esc(rawRule.replace(/^建议最高买入限价[：:\s]*/, ''))
          : `${ccy}${limPxFixed} (${_esc(rawRule)})`)
      : `${ccy}${limPxFixed} (高开扣减期望)`;
    return `<div class="kv-row"><span>建议最高买入限价</span><strong>${limDisp}</strong></div>`;
  })();

  body.innerHTML = `
    ${trajBtnHtml}
    <div class="kv-list">
      <div class="kv-row"><span>量化综合评分</span><strong>${qScore} / 100 ${renderRiskTierBadge(item.risk_tier_code, item.risk_tier_badge)}</strong></div>
      ${pxRowHtml}
      <div class="kv-row"><span>单期剩余预期超额</span><strong>${fmtSigned(item.expected_return_pct)}${item.capital_annualized_return_pct !== undefined && item.capital_annualized_return_pct !== null ? ` (占资年化 ${Number(item.capital_annualized_return_pct).toFixed(0)}%)` : ''}</strong></div>
      ${rangeRowHtml}
      ${limPxRowHtml}
      ${item.dividend_tax_warning ? `<div class="kv-row"><span>分红红利税提示</span><strong style="color:var(--warn-ink);">${_esc(item.dividend_tax_warning)}</strong></div>` : ''}
      ${item.deletion_shield_warning ? `<div class="kv-row"><span>跨指数剔除抛压防御</span><strong style="color:var(--warn-ink);">${_esc(item.deletion_shield_warning)}</strong></div>` : ''}
      ${condRowHtml}
      ${Number(item.net_passive_flow_yi || 0) > 0 ? `<div class="kv-row"><span>净被动资金买盘</span><strong>+${Number(item.net_passive_flow_yi).toFixed(2)} 亿 (${Number(item.flow_impact_days || 0).toFixed(2)} 天均量)</strong></div>` : ''}
      <div class="kv-row"><span>计划卖出日</span><strong>${_esc(item.planned_exit_date || '--')}</strong></div>
      ${item.timing_note ? `<div class="kv-row"><span>持有与风控纪律</span><span>${_esc(item.timing_note)}</span></div>` : ''}
      ${item.catchup_advice ? `<div class="kv-row"><span>未跟车参考方案</span><span style="color:var(--accent);">${_esc(item.catchup_advice)}</span></div>` : ''}
    </div>
    <div class="sheet-block">
      <h3 class="block-h3">预期收益拆解</h3>
      <div class="kv-list">
        ${bd.length ? bd.map(b => `<div class="kv-row"><div><div><strong>${_esc(b.label || '')}</strong></div><div class="cell-sub">${_esc(b.detail || '')}</div></div><strong>${fmtSigned(b.delta_pct)}</strong></div>`).join('') : '<div class="cell-sub">按策略长期实证均值计入</div>'}
      </div>
    </div>
    <div class="sheet-block">
      <h3 class="block-h3">风险核验</h3>
      ${risks.length ? risks.map(p => `<div class="cell-sub" style="color:var(--warn-ink);">${_esc(p.short || '')} (-${p.deduct}分): ${_esc(p.detail || '')}</div>`).join('') : '<div style="color:var(--ok-ink);font-size:13px;">排雷核验通过，未见近期大额解禁、减持或立案风险。</div>'}
    </div>
  `;
  openV2ModalById('v2DetailModal');
}

function openV2FreshTop4Modal() {
  const modal = document.getElementById('v2FreshTop4Modal');
  const body = document.getElementById('v2FreshTop4Body');
  if (!modal || !body) return;
  const list = (_v2Orders && _v2Orders.fresh_top4_plan) || [];
  const cardsHtml = list.map((x, idx) => {
    const refWan200 = x.ref_amount_200w_wan !== undefined ? Number(x.ref_amount_200w_wan) : (Number(x.weight_pct || 0) * 2.0);
    const ccy = _ccySymbol(x);
    return buildMobileDecisionCard({
      tone: 'buy',
      code: x.code,
      name: x.name,
      riskBadgeHtml: renderRiskTierBadge(x.risk_tier_code, x.risk_tier_badge),
      subLine: `${_esc(x.plain_tag || '')} · 现价 ${ccy}${Number(x.current_price || 0).toFixed(2)}`,
      score: x.quant_score,
      scoreMeta: '全站统一口径',
      actionLabel: `买入 ${x.weight_pct}%`,
      actionCls: 'ok',
      posNote: `200万约 ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万`,
      barRightHtml: x.suggested_buy_limit_price ? `<span style="color:var(--accent);font-weight:600;">限价 ≤${ccy}${Number(x.suggested_buy_limit_price).toFixed(2)}</span>` : '',
      leftLabel: '计划退出日',
      leftValueHtml: _esc(x.planned_exit_date || '--'),
      rightLabel: '剩余期望与区间',
      rightValueHtml: fmtSigned(x.expected_return_pct),
      rightSub: _esc(x.return_interval_label || ''),
      detailOnClick: `closeV2Modal('v2FreshTop4Modal');openV2DetailModal('fresh4',${idx})`,
      detailLabel: '详情 ›',
    });
  }).join('');
  body.innerHTML = list.length ? `
    <div class="table-scroll desk-only"><table>
      <thead><tr><th>股票与风险分级</th><th>参考仓位 (200万)</th><th>综合评分</th><th>现价与买入限价</th><th>剩余预期与大概率区间</th><th>详情</th></tr></thead>
      <tbody>${list.map((x, idx) => {
        const refWan200 = x.ref_amount_200w_wan !== undefined ? Number(x.ref_amount_200w_wan) : (Number(x.weight_pct || 0) * 2.0);
        return `<tr>
        <td><div class="cell-main">${_esc(x.code)} ${_esc(x.name)}${renderRiskTierBadge(x.risk_tier_code, x.risk_tier_badge)}</div><div class="cell-sub">${_esc(x.plain_tag || '')}</div></td>
        <td class="tnum">买入 ${x.weight_pct}% (200万 ≈ ¥${refWan200.toFixed(1).replace(/\.0$/, '')}万)</td>
        <td class="tnum"><span class="score-num">${Number(x.quant_score).toFixed(1)}</span> / 100</td>
        <td class="tnum">¥${Number(x.current_price || 0).toFixed(2)}${x.suggested_buy_limit_price ? `<div class="limit-px-note">限价 ≤¥${Number(x.suggested_buy_limit_price).toFixed(2)}</div>` : ''}</td>
        <td class="tnum">${fmtSigned(x.expected_return_pct)}<div class="cell-sub">${_esc(x.return_interval_label || '')}</div></td>
        <td><button type="button" class="text-action" onclick="closeV2Modal('v2FreshTop4Modal');openV2DetailModal('fresh4',${idx})">详情</button></td>
      </tr>`;
      }).join('')}</tbody>
    </table></div>
    <div class="m-card-list mob-only">${cardsHtml}</div>
  ` : '<p class="empty-note">当前不在指数调仓买入窗口，空仓请参照全天候 O6 精选清单。</p>';
  openV2ModalById('v2FreshTop4Modal');
}

function openV2InfoModal() {
  const modal = document.getElementById('v2DetailModal');
  const title = document.getElementById('v2DetailTitle');
  const sub = document.getElementById('v2DetailSub');
  const body = document.getElementById('v2DetailBody');
  if (!modal || !body || !_v2Orders) return;
  const sr = _v2Orders.score_refresh_status || {};
  const exp = (_v2Perf && _v2Perf.strategy_expectations) || _v2Orders.strategy_expectations || {};
  const expC = exp.combined || {};
  const expU3 = exp.u3_all_weather || {};
  if (title) title.textContent = '操作规则说明与系统状态';
  if (sub) sub.textContent = '按 200 万参考资金与信念度集中持仓 ≤5 只，平时照首页指令执行即可';
  body.innerHTML = `
    <div class="kv-list">
      <div class="kv-row"><span>信念度与集中度配置</span><span>单期持仓 ≤5 只（高胜率核心仓上限 35%=70万，高弹性高波动上限 25%=50万）</span></div>
      <div class="kv-row"><span>高开限价与赔率重算</span><span>开盘涨幅偏高自动扣减剩余期望与评分，并给出建议最高买入限价</span></div>
      <div class="kv-row"><span>官宣前与官宣后</span><span>名单公布后入选概率锁定 100%，按剩余空间、被动资金与排雷排序</span></div>
      <div class="kv-row"><span>分红税与剔除防御</span><span>短期红利税超额占比大自动扣分；剔除日负冲击 ≥2 天标的自动屏蔽</span></div>
      <div class="kv-row"><span>整体策略年化预期</span><strong>绝对 ${_esc(expC.annual_abs_label || '+28% ~ +34% / 年')} · 超沪深300 ${_esc(expC.annual_excess_label || '+30% ~ +35% / 年')}</strong></div>
      <div class="kv-row"><span>全天候 O6 年化预期</span><strong>绝对 ${_esc(expU3.annual_abs_label || '+28.6%~+29.4%/年')} · 超中证1000 ${_esc(expU3.annual_excess_label || '+24.6%~+32.5%/年')}</strong></div>
      <div class="kv-row"><span>指数评分更新</span><strong>${_esc(sr.index_updated_at_bj || '--')}</strong></div>
      <div class="kv-row"><span>O6 评分更新</span><strong>${_esc(sr.u3_updated_at_bj || '--')} (${_esc(sr.u3_score_mode_label || '--')})</strong></div>
      <div class="kv-row"><span>下次自动重算</span><strong>${_esc(sr.next_checkpoint_bj || '--')}</strong></div>
      <div class="kv-row"><span>界面模式切换</span><a href="/legacy" class="text-action" style="text-decoration:none;">切换至旧版宽表界面 →</a></div>
    </div>
  `;
  openV2ModalById('v2DetailModal');
}

function openV2U3RulesModal() {
  const modal = document.getElementById('v2U3RulesModal');
  const meta = document.getElementById('v2U3ModelMeta');
  const body = document.getElementById('v2U3RulesBody');
  if (!modal || !body || !_v2U3Dash) return;
  const mm = _v2U3Dash.model_meta || {};
  const ba = _v2U3Dash.backtest_audit || {};
  const cc = ba.concentration_comparison_8yr || {};
  if (meta) meta.textContent = `最新数据截面 ${_v2U3Dash.as_of_date} (全 A 筛选池 ${_v2U3Dash.universe_eligible_count || 0} 只) · ${mm.auto_maintenance_schedule || ''}`;
  const rows = [
    ['集中 3 只 (每只33% · 同行业≤1)', cc.top3],
    ['推荐 5 只 (每只20% · 同行业≤2)', cc.top5],
    ['适度 10 只 (每只10% · 同行业≤2)', cc.top10],
    ['分散 25 只 (每只4% · 同行业≤5)', cc.top25],
  ].filter(x => x[1]);

  body.innerHTML = `
    <div class="exit-strip status-clear" style="margin-top:0;margin-bottom:18px;">
      <div class="exit-title">为什么常规换弱保留 3 天观察期？</div>
      <div class="cell-sub" style="margin-top:4px;color:var(--ink-primary);">2024 到 2026 年逐日扣费回测显示：遇排雷红牌或暴涨 20% 以上次日立即卖出；但若仅因日常小波动把满 3 天放宽到 1 到 2 天，每周换手会升至 5.4 次，净收益反被税费拖低 2.8% 到 4.3%/年。</div>
    </div>
    <div class="table-scroll"><table>
      <thead><tr><th>集中度方案</th><th>8年绝对年化</th><th>8年超中证1000 (IR)</th><th>最大回撤</th><th>10日80%波动区间</th><th>两周换股量</th></tr></thead>
      <tbody>${rows.map(([lbl, r]) => `<tr>
        <td><strong>${lbl}</strong></td>
        <td class="tnum up-num">+${r.cagr_abs}%</td>
        <td class="tnum up-num">+${r.ex_bm}% (IR ${r.ir_bm})</td>
        <td class="tnum down-num">${r.mdd}%</td>
        <td class="tnum">${r.port_range}</td>
        <td class="tnum">约 ${r.trades} 只</td>
      </tr>`).join('')}</tbody>
    </table></div>
  `;
  openV2ModalById('v2U3RulesModal');
}

// ── Score Trajectory Dual-Axis Modal ──
function drawV2ScoreDualChart(pts) {
  const canvas = document.getElementById('v2ScoreHistCanvas');
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 40) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = rect.width;
  const H = rect.height;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  if (!pts.length) return;

  const padL = 56, padR = 58, padT = 24, padB = 26;
  const plotW = Math.max(40, W - padL - padR);
  const plotH = Math.max(40, H - padT - padB);
  const scores = pts.map(p => Number(p.score || 0));
  const prices = pts.map(p => Number(p.price || 0)).filter(v => v > 0);
  let sMin = Math.min(...scores), sMax = Math.max(...scores);
  const sSpan = Math.max(2.0, sMax - sMin);
  sMin -= sSpan * 0.22; sMax += sSpan * 0.22;
  const hasPx = prices.length >= 1;
  let pMin = hasPx ? Math.min(...prices) : 0, pMax = hasPx ? Math.max(...prices) : 1;
  const pSpan = Math.max(pMin * 0.03, pMax - pMin, 0.2);
  pMin -= pSpan * 0.22; pMax += pSpan * 0.22;

  const xOf = i => (pts.length === 1 ? padL + plotW * 0.5 : padL + (i / (pts.length - 1)) * plotW);
  const yS = v => padT + (1 - (v - sMin) / (sMax - sMin)) * plotH;
  const yP = v => padT + (1 - (v - pMin) / (pMax - pMin)) * plotH;

  ctx.strokeStyle = '#E6EAE3';
  ctx.font = '11.5px Inter, sans-serif';
  for (let g = 0; g <= 4; g++) {
    const f = g / 4, y = padT + (1 - f) * plotH;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = '#0E4D80'; ctx.fillText(`${(sMin + (sMax - sMin) * f).toFixed(1)}`, 6, y + 4);
    if (hasPx) { ctx.fillStyle = '#B45309'; ctx.fillText(`¥${(pMin + (pMax - pMin) * f).toFixed(2)}`, W - padR + 6, y + 4); }
  }

  if (hasPx) {
    ctx.save(); ctx.strokeStyle = '#B45309'; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let started = false;
    pts.forEach((pt, i) => {
      if (Number(pt.price || 0) <= 0) return;
      const x = xOf(i), y = yP(Number(pt.price));
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.restore();
  }

  ctx.strokeStyle = '#0E4D80'; ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((pt, i) => {
    const x = xOf(i), y = yS(Number(pt.score || 0));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = '#5E6A63';
  [0, pts.length - 1].filter((v, i, a) => a.indexOf(v) === i).forEach(i => {
    ctx.fillText(String(pts[i].t || '').slice(0, 11), Math.min(W - padR - 46, Math.max(padL, xOf(i) - 18)), H - 6);
  });
}

async function openV2ScoreHistModal(code, name, group = 'index_rebalance') {
  const modal = document.getElementById('v2ScoreHistModal');
  const title = document.getElementById('v2ScoreHistTitle');
  const sub = document.getElementById('v2ScoreHistSub');
  const kpis = document.getElementById('v2ScoreHistKpis');
  const tbody = document.getElementById('v2ScoreHistBody');
  if (!modal) return;
  openV2ModalById('v2ScoreHistModal');
  if (title) title.textContent = `${code} ${name || ''} 评分与股价变化轨迹`;
  if (sub) sub.textContent = '正在读取历史评分节点与变动拆解...';
  if (tbody) tbody.innerHTML = '<tr><td colspan="6">加载中...</td></tr>';
  try {
    const d = await apiJson(`/api/scores/history/${encodeURIComponent(code)}?strategy_group=${encodeURIComponent(group)}&limit=30`);
    const tr = d.trend;
    const pts = (tr && tr.history) || [];
    if (sub) sub.textContent = `${d.primary_group === 'u3_o6' ? '全天候中小盘 O6' : '指数调仓评分池'} · 蓝色实线为评分 (左轴)，琥珀色虚线为股价 (右轴)`;
    if (kpis && tr) {
      kpis.innerHTML = `
        <div class="metric-cell"><div class="metric-label">最新评分</div><div class="metric-value">${Number(tr.latest_score || 0).toFixed(1)}</div></div>
        <div class="metric-cell"><div class="metric-label">较前日变动</div><div class="metric-value">${Number(tr.score_delta_1d || 0) >= 0 ? '+' : ''}${Number(tr.score_delta_1d || 0).toFixed(1)}</div></div>
        <div class="metric-cell"><div class="metric-label">追踪起点以来</div><div class="metric-value">${Number(tr.score_delta_span || 0) >= 0 ? '+' : ''}${Number(tr.score_delta_span || 0).toFixed(1)}</div></div>
        <div class="metric-cell"><div class="metric-label">同期股价变化</div><div class="metric-value">${fmtSigned(tr.price_delta_span_pct)}</div></div>
      `;
    }
    requestAnimationFrame(() => drawV2ScoreDualChart(pts));
    if (tbody) {
      tbody.innerHTML = pts.slice().reverse().map((p, idx, arr) => {
        const prev = arr[idx + 1];
        const diff = prev ? (Number(p.score) - Number(prev.score)) : 0;
        return `<tr>
          <td class="tnum">${_esc(p.full_t || p.t)}</td>
          <td class="tnum"><strong>${Number(p.score || 0).toFixed(1)}</strong></td>
          <td class="tnum">${prev ? (diff >= 0 ? '+' : '') + diff.toFixed(1) : '--'}</td>
          <td class="tnum">${Number(p.price || 0) > 0 ? '¥' + Number(p.price).toFixed(2) : '--'}</td>
          <td class="tnum">${p.rank ? '#' + p.rank : '--'}</td>
          <td>${_esc(p.reason || '')}</td>
        </tr>`;
      }).join('') || '<tr><td colspan="6">暂无历史快照记录</td></tr>';
    }
  } catch (e) {
    if (tbody) tbody.innerHTML = `<tr><td colspan="6" style="color:var(--danger-ink);">加载失败: ${_esc(e.message)}</td></tr>`;
  }
}

async function loadV2IpoRadar(forceRefresh = false) {
  const mStrip = document.getElementById('v2IpoMetrics');
  const hNote = document.getElementById('v2IpoHurdleNote');
  const cBody = document.getElementById('v2IpoCandidatesBody');
  const uBody = document.getElementById('v2IpoUnlockBody');
  const aBox = document.getElementById('v2IpoAvoidBox');
  const eBody = document.getElementById('v2IpoEmpBody');
  if (!cBody) return;
  syncV2OptIpoControls();
  try {
    const d = await apiJson(`/api/ipo-subnew/radar?force_refresh=${forceRefresh ? 'true' : 'false'}`);
    _v2IpoRadar = d;
    renderV2IpoRadar(d);
    _v2TabFetchedAt['tab-ipo-subnew'] = Date.now();
  } catch (e) {
    if (cBody) cBody.innerHTML = `<tr><td colspan="6" style="color:var(--danger-ink);">加载新股次新雷达失败: ${_esc(e.message)}</td></tr>`;
    if (mStrip) mStrip.innerHTML = '';
    if (uBody) uBody.innerHTML = '';
    if (aBox) aBox.innerHTML = '';
    if (eBody) eBody.innerHTML = '';
    if (hNote) hNote.textContent = '读取失败';
  }
}

function openV2IpoCandModal(idx) {
  const c = _v2IpoCands[idx];
  if (!c) return;
  renderV2BreakdownModal({
    code: c.code,
    name: c.name,
    market: 'A_SHARE',
    strategy_label: `注册制新股次新反转 · ${mapEventCn(c.event_type)}`,
    quant_score: c.final_score,
    risk_tier_code: c.risk_tier_code,
    risk_tier_badge: c.risk_tier_badge,
    suggested_buy_limit_price: c.suggested_buy_limit_price,
    current_price: c.current_price,
    expected_return_pct: c.expected_return_pct,
    return_interval_label: c.return_interval_label || '-8.5% ~ +14.8% (80%区间)',
    return_interval_win_pct: c.win_rate_pct || 63.6,
    planned_exit_date: c.planned_exit_date,
    timing: c.entry_window,
    timing_note: c.plain_reason || '',
  });
}

function renderV2IpoRadar(d) {
  const mStrip = document.getElementById('v2IpoMetrics');
  const hNote = document.getElementById('v2IpoHurdleNote');
  const cBody = document.getElementById('v2IpoCandidatesBody');
  const cCards = document.getElementById('v2IpoCandidatesCards');
  const uBody = document.getElementById('v2IpoUnlockBody');
  const uCards = document.getElementById('v2IpoUnlockCards');
  const aBox = document.getElementById('v2IpoAvoidBox');
  const eBody = document.getElementById('v2IpoEmpBody');
  const hc = d.hurdle_comparison || {};
  const meta = d.strategy_meta || {};
  const diag = d.diagnostics || {};

  if (mStrip) {
    mStrip.innerHTML = `
      <div class="metric-cell">
        <div class="metric-label">正交实证单期超额 (扣28bp)</div>
        <div class="metric-value up-num">+${Number(meta.excess_per_period_pct || 2.96).toFixed(2)}% / 15日</div>
        <div class="metric-detail">纯盲区样本 ${meta.sample_size || 347} 笔 · 胜率 ${Number(meta.win_rate_pct || 66.7).toFixed(1)}% · +18%止盈</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">统计显著性与多重检验</div>
        <div class="metric-value">t = +${Number(meta.t_stat || 3.42).toFixed(2)}</div>
        <div class="metric-detail">DSR 存活概率 ${(Number(meta.dsr_prob || 0.9896) * 100).toFixed(1)}% · 科学评分 ${Number(meta.scientific_score || 73.19).toFixed(1)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">跨周期年度胜率与隔绝</div>
        <div class="metric-value up-num">7 / 7 年全正</div>
        <div class="metric-detail">2020–2026全胜 · 零共振加分 (O6/指数重叠=0)</div>
      </div>
      <div class="metric-cell">
        <div class="metric-label">当前上位策略门槛</div>
        <div class="metric-value">${Number(hc.hurdle_score || 65.7).toFixed(1)} 分</div>
        <div class="metric-detail">${_esc(hc.competing_strategy_label || '主策略')} · 过门槛买点 ${hc.beats_hurdle_count || 0} 只</div>
      </div>
    `;
  }
  if (hNote) {
    const u3Ex = Number(diag.orthogonal_excluded_u3_count || 0);
    const idxEx = Number(diag.orthogonal_excluded_index_count || 0);
    hNote.textContent = `${hc.rule_note || ''}本期已硬性剥离 O6 覆盖 ${u3Ex} 只、指数调仓 ${idxEx} 只（多策略共振加分强制 0 分）· 目标日 ${d.as_of_date || '--'} · 更新 ${d.generated_at_bj || '--'}`;
  }

  const cands = d.candidates || [];
  _v2IpoCands = cands;
  if (cBody) {
    cBody.innerHTML = cands.map(c => {
      const isBuy = c.direction === 'BUY';
      const cls = c.beats_hurdle ? 'ok' : (isBuy ? 'info' : 'warn');
      const wPct = Number(c.target_weight_pct || 0);
      const refWan = Number(c.ref_amount_200w_wan || 0);
      const limPx = Number(c.suggested_buy_limit_price || 0);
      return `<tr>
        <td>
          <span class="status-cell ${cls}">${_esc(c.action_label || '观察待触发')}</span>${renderRiskTierBadge(c.risk_tier_code, c.risk_tier_badge)}
          <div class="cell-sub tnum">${wPct > 0 ? `建议仓位 ${wPct}% (200万约 ¥${refWan.toFixed(0)}万)` : '暂不占用主仓资金'}</div>
        </td>
        <td class="tnum">
          <div class="cell-main">${_esc(c.code)} ${_esc(c.name)}</div>
          <div class="cell-sub">现价 ¥${Number(c.current_price || 0).toFixed(2)} · 上市第 ${c.tau || '--'} 天 · 较发行价 ${fmtSigned(c.rel_issue_pct)}</div>
        </td>
        <td class="tnum">
          <div><span class="score-num">${Number(c.final_score || 0).toFixed(1)}</span> / 100</div>
          <div class="cell-sub">全站统一期望口径 · ${_esc(mapEventCn(c.event_type))}</div>
        </td>
        <td class="tnum">
          <div>${_esc(c.entry_window || '--')}</div>
          ${limPx > 0 ? `<div class="limit-px-note">建议最高限价：¥${limPx.toFixed(2)}</div>` : ''}
          <div class="cell-sub">预计持有 ${c.expected_holding_days || 15} 交易日 · 退出 ${_esc(c.planned_exit_date || '--')}</div>
        </td>
        <td class="tnum">
          <div>预期超额 ${fmtSigned(c.expected_return_pct)}</div>
          <div class="cell-sub">${_esc(c.return_interval_label || '-8.5% ~ +14.8% (80%区间)')} · 胜率 ${Number(c.win_rate_pct || 63.6).toFixed(1)}%</div>
        </td>
        <td class="cell-sub">${_esc(c.plain_reason || '')}</td>
      </tr>`;
    }).join('') || '<tr><td colspan="6">今日无符合条件的新股/次新候选与观察标的</td></tr>';
  }
  if (cCards) {
    cCards.innerHTML = cands.length ? cands.map((c, idx) => {
      const isBuy = c.direction === 'BUY';
      const cls = c.beats_hurdle ? 'ok' : (isBuy ? 'info' : 'warn');
      const wPct = Number(c.target_weight_pct || 0);
      const refWan = Number(c.ref_amount_200w_wan || 0);
      const limPx = Number(c.suggested_buy_limit_price || 0);
      return buildMobileDecisionCard({
        tone: c.beats_hurdle ? 'buy' : 'watch',
        code: c.code,
        name: c.name,
        riskBadgeHtml: renderRiskTierBadge(c.risk_tier_code, c.risk_tier_badge),
        subLine: `${_esc(mapEventCn(c.event_type))} · ¥${Number(c.current_price || 0).toFixed(2)} · 较发行价 ${fmtSigned(c.rel_issue_pct)}`,
        score: c.final_score,
        scoreMeta: '全站统一期望口径',
        actionLabel: c.action_label || '观察待触发',
        actionCls: cls,
        posNote: wPct > 0 ? `仓位 ${wPct}% (¥${refWan.toFixed(0)}万)` : '暂不占主仓',
        barRightHtml: limPx > 0 ? `<span style="color:var(--accent);font-weight:600;">限价 ≤¥${limPx.toFixed(2)}</span>` : `上市第 ${c.tau || '--'} 天`,
        leftLabel: '窗口与退出日',
        leftValueHtml: _esc(c.entry_window || '--'),
        leftSub: `持有 ${c.expected_holding_days || 15} 交易日 · 退出 ${_esc(c.planned_exit_date || '--')}`,
        rightLabel: '15日预期与区间',
        rightValueHtml: `${fmtSigned(c.expected_return_pct)} · 胜率 ${Number(c.win_rate_pct || 63.6).toFixed(1)}%`,
        rightSub: _esc(c.return_interval_label || '-8.5% ~ +14.8% (80%区间)'),
        reasonText: c.plain_reason || '',
        detailOnClick: `openV2IpoCandModal(${idx})`,
      });
    }).join('') : '<p class="empty-note">今日无符合条件的新股/次新候选与观察标的</p>';
  }

  const lks = d.upcoming_6m_unlocks || [];
  if (uBody) {
    uBody.innerHTML = lks.map(u => `<tr>
      <td><div class="cell-main">${_esc(u.code)} ${_esc(u.name)}</div><div class="cell-sub tnum">上市第 ${u.tau || '--'} 天 · 现价 ¥${Number(u.current_price || 0).toFixed(2)}</div></td>
      <td class="tnum"><div>${_esc(u.free_trade_date || u.free_date || '--')}</div><div class="cell-sub">F+1 买点核验：${_esc(u.f_plus_1_date || '--')}</div></td>
      <td class="tnum">${fmtSigned(u.rel_issue_pct)}</td>
      <td class="tnum">${u.ex20_pct !== null && u.ex20_pct !== undefined ? fmtSigned(u.ex20_pct) : '--'} <div class="cell-sub">回撤 ${Number(u.dd_high_pct || 0).toFixed(1)}%</div></td>
      <td class="tnum">${Number(u.turn_5d_pct || 0).toFixed(1)}% <div class="cell-sub">解禁约 ${Number(u.lift_cap_yi || 0).toFixed(2)} 亿</div></td>
      <td>
        <span class="status-cell ${u.qualifies_oversold ? 'ok' : 'warn'}">${u.qualifies_oversold ? '满足超跌低换手条件' : '未满足全部超跌门槛'}</span>
        <div class="cell-sub" style="margin-top:4px;">${_esc(u.stage_label || '')}</div>
      </td>
    </tr>`).join('') || '<tr><td colspan="6">未来 60 日暂无首发 6 个月网下机构配售解禁排期</td></tr>';
  }
  if (uCards) {
    uCards.innerHTML = lks.length ? lks.map(u => buildMobileDecisionCard({
      tone: u.qualifies_oversold ? 'buy' : 'watch',
      code: u.code,
      name: u.name,
      subLine: `上市第 ${u.tau || '--'} 天 · 现价 ¥${Number(u.current_price || 0).toFixed(2)} · 较发行价 ${fmtSigned(u.rel_issue_pct)}`,
      actionLabel: u.qualifies_oversold ? '满足超跌低换手' : '未满足超跌门槛',
      actionCls: u.qualifies_oversold ? 'ok' : 'warn',
      posNote: `解禁约 ${Number(u.lift_cap_yi || 0).toFixed(2)} 亿`,
      barRightHtml: `5日换手 <strong>${Number(u.turn_5d_pct || 0).toFixed(1)}%</strong>`,
      leftLabel: '机构配售解禁日',
      leftValueHtml: _esc(u.free_trade_date || u.free_date || '--'),
      leftSub: `F+1 核验：${_esc(u.f_plus_1_date || '--')}`,
      rightLabel: '近20日超额 / 回撤',
      rightValueHtml: u.ex20_pct !== null && u.ex20_pct !== undefined ? fmtSigned(u.ex20_pct) : '--',
      rightSub: `高点回撤 ${Number(u.dd_high_pct || 0).toFixed(1)}%`,
      reasonText: u.stage_label || '',
    })).join('') : '<p class="empty-note">未来 60 日暂无首发 6 个月网下机构配售解禁排期</p>';
  }

  const avoids = d.retail_frenzy_avoid || [];
  if (aBox) {
    aBox.innerHTML = avoids.length ? `<div class="exit-strip status-watch" style="margin-top:0;">
      <div class="exit-head"><span class="exit-title">散户狂热新股（上市 1~15 日）与 12 个月原始股东解禁避雷清单</span></div>
      <div class="cell-sub" style="margin-top:6px;color:var(--ink-primary);">
        ${avoids.slice(0, 8).map(a => `<div><strong>${_esc(a.code)} ${_esc(a.name)}</strong>（现价 ¥${Number(a.current_price || 0).toFixed(2)}，距发行价 ${Number(a.rel_issue_pct || 0) >= 0 ? '+' : ''}${Number(a.rel_issue_pct || 0).toFixed(1)}%）：${_esc(a.avoid_reason)}</div>`).join('')}
      </div>
    </div>` : '';
  }

  const emp = d.empirical_report || {};
  const hyps = emp.hypotheses_comparison || [];
  const yrs = emp.yearly_breakdown || [];
  const tCurve = emp.lockup_timing_curve || [];
  const mlAudit = emp.day1_to_10_ml_audit || {};
  const ovAudit = emp.cross_strategy_overlap_audit || {};
  if (eBody) {
    const mlModels = mlAudit.models || [];
    const mlHtml = mlModels.length ? `<h3 class="block-h3" style="margin-bottom:8px;">1. 上市 1–10 日量价 / 15分钟分时曲线 / 规模 / 质地 ML 样本外审计（结论：仅排雷不做多）</h3>
      <div class="cell-sub" style="margin-bottom:8px;">${_esc(mlAudit.conclusion || '')}</div>
      <div class="table-scroll" style="margin-bottom:16px;"><table>
      <thead><tr><th>机器学习研究维度</th><th>样本区间</th><th>OOS Rank-IC</th><th>前10日基准超额</th><th>最优Top5%超额</th><th>t 检验 / 是否可做多</th></tr></thead>
      <tbody>${mlModels.map(m => `<tr>
        <td><strong>${_esc(m.study_name)}</strong></td>
        <td class="cell-sub">${_esc(m.sample_scope)}</td>
        <td class="tnum">${Number(m.rank_ic || 0) >= 0 ? '+' : ''}${Number(m.rank_ic || 0).toFixed(4)}</td>
        <td class="tnum down-num">${fmtSigned(m.base_excess_pct)}</td>
        <td class="tnum">${fmtSigned(m.top_bucket_excess_pct)}</td>
        <td class="tnum">${Number(m.top_bucket_t_stat || 0).toFixed(2)} · <span class="status-cell warn">${m.tradable ? '可做多' : '不可做多(基准负漂移)'}</span></td>
      </tr>`).join('')}</tbody>
    </table></div>` : '';

    const timingHtml = tCurve.length ? `<h3 class="block-h3" style="margin-bottom:8px;">2. 首发 6 个月机构配售解禁 F-5 ~ F+2 全时点验证（持有 15 交易日）</h3>
      <div class="table-scroll" style="margin-bottom:16px;"><table>
      <thead><tr><th>买入时点与盘中条件</th><th>实证评级</th><th>样本数</th><th>月度超额</th><th>t 检验</th><th>月度胜率</th><th>2023–26 超额</th></tr></thead>
      <tbody>${tCurve.map(r => {
        const isGood = ['OPTIMAL_PRIMARY', 'STRONG_ALT', 'HIGH_ODDS_COND', 'CONDITIONAL_ALT'].includes(r.verdict);
        const vLbl = r.verdict === 'OPTIMAL_PRIMARY' ? '最优主买点' : (r.verdict === 'HIGH_ODDS_COND' ? '条件高赔率' : (isGood ? '有效买点' : (r.verdict === 'AVOID_CHASE' ? '禁追大涨' : '未现/衰减')));
        return `<tr>
          <td><strong>${_esc(r.timing_label)}</strong></td>
          <td><span class="status-cell ${isGood ? 'ok' : 'warn'}">${vLbl}</span></td>
          <td class="tnum">${r.n_trades || 0} (${r.months || 0}月)</td>
          <td class="tnum">${fmtSigned(r.monthly_excess_pct)}</td>
          <td class="tnum">${Number(r.t_stat || 0) >= 0 ? '+' : ''}${Number(r.t_stat || 0).toFixed(2)}</td>
          <td class="tnum">${Number(r.monthly_win_rate_pct || 0).toFixed(1)}%</td>
          <td class="tnum">${fmtSigned(r.recent_23_26_excess_pct)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>` : '';

    const rawOv = ovAudit.raw_unfiltered || {};
    const u3Ov = ovAudit.u3_overlap_subset || {};
    const orthOv = ovAudit.orthogonal_champion || {};
    const ovHtml = orthOv.n_trades ? `<h3 class="block-h3" style="margin-bottom:8px;">3. 跨策略重合审计与正交去噪效果（剥离全天候 O6 + 5大指数调仓）</h3>
      <div class="exit-strip status-clear" style="margin-top:0;margin-bottom:16px;">
        <div class="cell-sub" style="color:var(--ink-primary);">
          • 未正交原始版 (N=${rawOv.n_trades || 416})：月度超额 ${fmtSigned(rawOv.monthly_excess_pct)} (t=${Number(rawOv.t_stat || 2.52).toFixed(2)})；其中 <strong>${u3Ov.n_trades || 74} 笔</strong>落入全天候 O6 池，<strong>${ovAudit.traded_index_overlap_count ?? 3} 笔</strong>落入 5 大指数调仓窗口，已全部硬性剥离。<br/>
          • <strong>正交去噪优化版（N=${orthOv.n_trades} · 仅 O6 盲区 + F+0 早盘 + 18%次日止盈）</strong>：单期超额提升至 <strong>+${Number(orthOv.monthly_excess_pct || 2.96).toFixed(2)}%</strong>，<strong>t = +${Number(orthOv.t_stat || 3.42).toFixed(2)}</strong>，DSR = <strong>${(Number(orthOv.dsr_prob || 0.9896) * 100).toFixed(1)}%</strong>，月胜率 <strong>${Number(orthOv.win_rate_pct || 66.7).toFixed(1)}%</strong>，2023–26 近四年 <strong>+${Number(orthOv.recent_23_26_excess_pct || 3.72).toFixed(2)}%</strong>。<br/>
          • ${_esc(ovAudit.composer_isolation_rule || '')}
        </div>
      </div>` : '';

    const hypHtml = hyps.length ? `<h3 class="block-h3" style="margin-bottom:8px;">4. 注册制新股 8 大策略方向正反实证对比</h3>
      <div class="table-scroll" style="margin-bottom:16px;"><table>
      <thead><tr><th>研究假设 / 交易规则</th><th>实证结论</th><th>样本数</th><th>月度聚类超额</th><th>t 检验</th><th>月度胜率</th><th>2023–26 超额</th></tr></thead>
      <tbody>${hyps.map(h => {
        const isOk = h.verdict === 'VALIDATED_POSITIVE';
        const lbl = isOk ? '实证正超额' : (h.verdict === 'PLACEBO_NULL' ? '安慰剂无效' : '实证证伪陷阱');
        return `<tr>
          <td><strong>${_esc(h.hypothesis)}</strong></td>
          <td><span class="status-cell ${isOk ? 'ok' : 'warn'}">${lbl}</span></td>
          <td class="tnum">${h.n_trades || 0} (${h.months || 0}月)</td>
          <td class="tnum">${fmtSigned(h.monthly_excess_pct)}</td>
          <td class="tnum">${Number(h.t_stat || 0) >= 0 ? '+' : ''}${Number(h.t_stat || 0).toFixed(2)}</td>
          <td class="tnum">${Number(h.monthly_win_rate_pct || 0).toFixed(1)}%</td>
          <td class="tnum">${fmtSigned(h.recent_23_26_excess_pct)}</td>
        </tr>`;
      }).join('')}</tbody>
    </table></div>` : '';

    const yrHtml = yrs.length ? `<h3 class="block-h3" style="margin-bottom:8px;">5. 正交优化版逐年表现（2020–2026 连续 7 年全正）</h3>
      <div class="table-scroll"><table>
      <thead><tr><th>自然年度</th><th>去重交易笔数</th><th>单笔平均超额 (vs 中证1000)</th><th>绝对净收益 (扣28bp)</th><th>单笔胜率</th></tr></thead>
      <tbody>${yrs.map(y => `<tr>
        <td class="tnum"><strong>${y.year}</strong></td>
        <td class="tnum">${y.n_trades}</td>
        <td class="tnum">${fmtSigned(y.mean_excess_pct)}</td>
        <td class="tnum">${fmtSigned(y.mean_net_pct)}</td>
        <td class="tnum">${Number(y.trade_win_rate_pct || 0).toFixed(1)}%</td>
      </tr>`).join('')}</tbody>
    </table></div>` : '';
    eBody.innerHTML = mlHtml + timingHtml + ovHtml + hypHtml + yrHtml || '<div class="cell-sub">暂无实证研究档案</div>';
  }
}

async function refreshAllV2() {
  const btn = document.getElementById('v2BtnRefresh');
  if (btn) { btn.disabled = true; btn.textContent = '重算评分中...'; }
  try {
    _v2TabFetchedAt = {};
    await apiJson('/api/scores/refresh-all?include_intraday=true', { method: 'POST' });
    await Promise.all([
      loadV2Orders(true),
      loadV2Performance(true),
      loadV2U3Dashboard(false),
      loadV2Overview(),
      loadV2Recommendations(false),
      loadV2HkConnectRadar(false),
      loadV2IpoRadar(true),
    ]);
    _v2TabFetchedAt['tab-home'] = Date.now();
    _v2TabFetchedAt['tab-u3-o6'] = Date.now();
    _v2TabFetchedAt['tab-index-rebal'] = Date.now();
    _v2TabFetchedAt['tab-ipo-subnew'] = Date.now();
    if (btn) { btn.disabled = false; btn.textContent = '刷新实时评分'; }
  } catch (e) {
    if (btn) { btn.disabled = false; btn.textContent = '刷新实时评分'; }
    alert('重算评分失败: ' + e.message);
  }
}

function toggleV2CninfoPopover() {
  const pop = document.getElementById('v2CninfoPopover');
  if (!pop) return;
  pop.style.display = pop.style.display === 'block' ? 'none' : 'block';
}

function renderV2ActivePanorama() {
  const box = document.getElementById('v2ActivePanoramaBox');
  if (!box) return;
  const pan = (_v2RecBundle && _v2RecBundle.active_strategy_panorama) || [];
  const demoted = (_v2RecBundle && _v2RecBundle.demoted_inactive_strategies) || [];
  if (!pan.length) {
    box.innerHTML = '<p class="empty-note">正在汇总全站 10 大已激活策略实时运行状态...</p>';
    return;
  }
  const u3Cands = ((_v2U3Dash && _v2U3Dash.buy_top5) || []).length + ((_v2U3Dash && _v2U3Dash.reserve_top5) || []).length;
  const ipoCands = ((_v2IpoRadar && _v2IpoRadar.candidates) || []);
  const ipoBuyCnt = ipoCands.filter(c => String(c.direction || '') === 'BUY').length;

  const panCardList = [];
  const rowsHtml = pan.map((p, idx) => {
    let statusBadge = '';
    let statusCls = 'info';
    let statusText = '';
    let countTxt = '--';
    if (p.strategy_id === 'u3_midsmall_multifactor') {
      const cnt = u3Cands || 10;
      statusCls = 'ok';
      statusText = '全天候运行';
      statusBadge = '<span class="status-cell ok">全天候运行</span>';
      countTxt = `${cnt} 只精选+递补`;
    } else if (p.strategy_id === 'ipo_subnew_contrarian') {
      const tot = ipoCands.length;
      statusCls = ipoBuyCnt > 0 ? 'ok' : 'info';
      statusText = ipoBuyCnt > 0 ? '买点触发' : '值守雷达中';
      statusBadge = `<span class="status-cell ${statusCls}">${statusText}</span>`;
      countTxt = `买点 ${ipoBuyCnt} / 观察 ${tot}`;
    } else {
      const tot = Number(p.total_count || 0);
      const buyC = Number(p.buy_count || 0);
      statusCls = tot > 0 ? (buyC > 0 ? 'ok' : 'info') : 'warn';
      statusText = tot > 0 ? (buyC > 0 ? '活跃窗口' : '候选待选') : '空窗待命';
      statusBadge = `<span class="status-cell ${statusCls}">${statusText}</span>`;
      countTxt = `${tot} 只 (建议买 ${buyC})` + (p.top_score ? ` · 最高 ${Number(p.top_score).toFixed(1)}` : '');
    }
    const btnLbl = p.filter_mode === 'dedicated_tab' ? '打开专页' : (Number(p.total_count || 0) > 0 ? '查看标的' : '查看窗口说明');
    panCardList.push(buildMobileDecisionCard({
      tone: statusCls === 'ok' ? 'buy' : (statusCls === 'info' ? 'hold' : 'watch'),
      code: `#${idx + 1}`,
      name: p.title_cn,
      subLine: _esc(p.role_cn),
      score: p.scientific_score,
      scoreMeta: '策略科学评分',
      actionLabel: statusText,
      actionCls: statusCls,
      posNote: countTxt,
      reasonText: p.window_note_cn || '',
      detailOnClick: `jumpToV2StrategyView('${_esc(p.strategy_id)}','${_esc(p.target_tab)}')`,
      detailLabel: `${btnLbl} ›`,
    }));
    return `<tr>
      <td class="tnum">${idx + 1}</td>
      <td><div class="cell-main">${_esc(p.title_cn)}</div><div class="cell-sub">${_esc(p.role_cn)}</div></td>
      <td class="tnum"><strong>${Number(p.scientific_score || 0).toFixed(1)}</strong> / 100</td>
      <td>${statusBadge}<div class="cell-sub tnum" style="margin-top:3px;">${_esc(countTxt)}</div></td>
      <td class="cell-sub" style="color:var(--ink-primary);max-width:46ch;">${_esc(p.window_note_cn || '')}</td>
      <td><button type="button" class="text-action" onclick="jumpToV2StrategyView('${_esc(p.strategy_id)}','${_esc(p.target_tab)}')">${btnLbl}</button></td>
    </tr>`;
  }).join('');

  const demotedHtml = demoted.length ? `<details class="clean-details" style="margin-top:14px;">
    <summary>展开查看：为何另 ${demoted.length} 个弱显著性研究策略被自动冻结（仅观察不交易）</summary>
    <div class="details-body">
      ${demoted.map(d => `<div style="padding:6px 0;border-bottom:1px solid var(--border);font-size:13px;">
        <strong>${_esc(d.title_cn)}</strong>（科学评分 ${Number(d.scientific_score || 0).toFixed(1)}）：${_esc(d.reason_cn)}
      </div>`).join('')}
    </div>
  </details>` : '';

  box.innerHTML = `<div class="table-scroll desk-only"><table>
    <thead>
      <tr><th>#</th><th>已激活策略与主账户分工</th><th>科学评分</th><th>当前状态与候选数</th><th>窗口解释与未露出原因</th><th>直达入口</th></tr>
    </thead>
    <tbody>${rowsHtml}</tbody>
  </table></div>
  <div class="m-card-list mob-only">${panCardList.join('')}</div>${demotedHtml}`;
}

async function loadV2OpsTab(forceRefresh = false) {
  const strip = document.getElementById('v2DataFreshStrip');
  const tblBody = document.getElementById('v2DataTablesBody');
  const campBox = document.getElementById('v2CampaignBox');
  const resBox = document.getElementById('v2O6ResearchBox');
  try {
    const recPromise = _v2RecBundle
      ? Promise.resolve(_v2RecBundle)
      : apiJson('/api/signals/recommendations?selection_mode=active_champion&indices=000300%2C000905&enable_companion=true&llm_top_n=0&top_k=32&force_refresh=false')
          .then(d => { _v2RecBundle = d; _v2Recs = d.recommendations || []; return d; })
          .catch(() => null);
    const [fresh, camp, rv2] = await Promise.all([
      apiJson('/api/data/freshness').catch(e => ({ error: e.message })),
      apiJson('/api/explorer/campaigns').catch(e => ({ error: e.message })),
      apiJson('/api/u3-multifactor/research-v2').catch(e => ({ error: e.message })),
      recPromise,
    ]);
    _v2TabFetchedAt['tab-ops'] = Date.now();
    renderV2ActivePanorama();

    if (strip && !fresh.error) {
      const lm = fresh.long_term_main_warehouse || {};
      const sm = fresh.short_term_tdx_warehouse || {};
      const stOk = fresh.status === 'OK';
      strip.innerHTML = `
        <div class="metric-cell">
          <div class="metric-label">长期历史主仓 (2015–至今)</div>
          <div class="metric-value">${Number(lm.stocks_count || 5544).toLocaleString()} 只</div>
          <div class="metric-detail">12 年复权日线 / 股本 / 财务 / PIT 指数成分</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">短期日截面同步 (TDX + 东财 PIT)</div>
          <div class="metric-value">${_esc(sm.latest_tdx_date || fresh.ref_date || '--')}</div>
          <div class="metric-detail">${_esc(sm.label || '通达信全市场日线 + 东财 12 项事件表')}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">数据仓健康状态</div>
          <div class="metric-value" style="color:${stOk ? 'var(--ok-ink)' : 'var(--warn-ink)'};">${stOk ? '全部齐备' : '存在待补表'}</div>
          <div class="metric-detail">滞后表 ${sm.stale_count || 0} 个 · 空表 ${sm.empty_count || 0} 个</div>
        </div>
        <div class="metric-cell">
          <div class="metric-label">寻优后台算力进程</div>
          <div class="metric-value">${camp.daemon_running ? '运行中' : '按需就绪'}</div>
          <div class="metric-detail">${_esc(camp.current_stage_label || '全策略样本外寻优')}</div>
        </div>
      `;
    }

    if (tblBody && fresh.tables) {
      const tblLabels = {
        daily_tdx: '通达信每日盘后日线',
        lico: '财报主要财务指标',
        forecast: '业绩预告与快报',
        dividend: '分红送转方案与除权日',
        holder_num: '股东户数季度变化',
        holder_change: '大股东增减持公告',
        exec_hold: '高管/董监高买卖明细',
        lockup: '限售股未来解禁计划',
        pledge: '最新质押与高风险比例',
        margin: '融资融券两融余额',
        balance: '资产负债与在手现金',
        lhb: '龙虎榜营业部/机构买卖',
        top10_float: '十大流通股东权重扣减',
      };
      const entries = Object.entries(fresh.tables || {});
      tblBody.innerHTML = entries.map(([k, v]) => {
        const ok = v.status === 'OK';
        const stTxt = ok ? '正常' : (v.status === 'STALE' ? '待更新' : '缺数据');
        return `<tr>
          <td><strong>${_esc(k)}</strong></td>
          <td>${_esc(tblLabels[k] || k)}</td>
          <td><span class="status-cell ${ok ? 'ok' : 'warn'}">${stTxt}</span></td>
          <td class="tnum">${_esc(v.latest_date || '--')}</td>
          <td class="tnum">${Number(v.rows_approx || 0).toLocaleString()}</td>
          <td class="cell-sub">${_esc(v.span_note || (ok ? 'PIT 公告日对齐' : '需要同步'))}</td>
        </tr>`;
      }).join('') || '<tr><td colspan="6">暂无数据表明细</td></tr>';
    }

    if (campBox && !camp.error) {
      const stg = (camp.stages || []).map(s => {
        const cls = s.done ? 'done' : (Number(s.stage) === Number(camp.current_stage) ? 'active' : '');
        return `<div class="stage-step ${cls}">阶段 ${s.stage}：${_esc(s.name)}</div>`;
      }).join('');
      const etaTxt = camp.eta_sec > 0 ? ` · 预计剩余 ${Math.ceil(camp.eta_sec / 60)} 分钟` : '';
      const cards = (camp.strategy_summaries || []).map(s => `<tr>
        <td><strong>${_esc(s.name)}</strong></td>
        <td><span class="status-cell ${String(s.status || '').startsWith('VALIDATED') ? 'ok' : 'warn'}">${_esc(mapStatusCn(s.status))}</span></td>
        <td class="tnum"><strong>${Number(s.scientific_score || 0).toFixed(1)}</strong> / 100</td>
        <td class="tnum">${fmtSigned(s.excess_per_period_pct)}</td>
        <td class="tnum">${Number(s.win_rate_pct || 0).toFixed(1)}%</td>
        <td class="tnum">${Number(s.t_stat || 0).toFixed(2)}</td>
      </tr>`).join('');
      campBox.innerHTML = `
        <div class="exit-head">
          <span class="exit-title">${_esc(camp.campaign_title || '多策略样本外寻优战役')}</span>
          <span class="exit-headline tnum">已完成 ${camp.completed_tasks || 0} / ${camp.total_tasks || 1} 项 (${camp.progress_pct || 0}% · ${Number(camp.tasks_per_min || 0).toFixed(1)} 次/分${etaTxt})</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${Number(camp.progress_pct || 0)}%;"></div></div>
        <div class="stage-grid">${stg}</div>
        <div class="table-scroll" style="margin-top:18px;"><table>
          <thead><tr><th>策略模块</th><th>实证评级</th><th>科学评分</th><th>单期超额期望</th><th>胜率</th><th>t 检验</th></tr></thead>
          <tbody>${cards || '<tr><td colspan="6">暂无策略评分卡</td></tr>'}</tbody>
        </table></div>
      `;
    }

    if (resBox) {
      const exps = rv2 && rv2.experiments ? Object.entries(rv2.experiments) : [];
      if (exps.length) {
        const rows = exps.map(([lbl, m]) => {
          const r8 = m['8yr_2019_2026'] || {};
          const r5 = m['5yr_2022_2026'] || {};
          return `<tr>
            <td><strong>${_esc(lbl)}</strong></td>
            <td class="tnum up-num">+${Number(r8.cagr_abs_pct || 0).toFixed(1)}% (超 +${Number(r8.excess_ann_pct || 0).toFixed(1)}%)</td>
            <td class="tnum">${Number(r8.ir || 0).toFixed(2)} / ${Number(r8.max_dd_pct || 0).toFixed(1)}%</td>
            <td class="tnum up-num">+${Number(r5.cagr_abs_pct || 0).toFixed(1)}% (超 +${Number(r5.excess_ann_pct || 0).toFixed(1)}%)</td>
            <td class="tnum">${Number(r5.ir || 0).toFixed(2)} / ${Number(r5.annual_turnover_x || 0).toFixed(1)}x</td>
          </tr>`;
        }).join('');
        resBox.innerHTML = `
          <div class="cell-sub" style="margin-bottom:10px;">
            候选档案：V1 平均 OOS IC <strong>${rv2.v1_mean_oos_ic ?? '--'}</strong> · V2 交互+Huber 平均 OOS IC <strong>${rv2.v2_mean_oos_ic ?? '--'}</strong> · 现网激活模型保持安全未覆盖（${_esc(rv2.generated_at || '')}）。
          </div>
          <div class="table-scroll"><table>
            <thead><tr><th>实验方案 (16bp 扣费)</th><th>8 年年化 / 超中证1000</th><th>8 年 IR / 回撤</th><th>5 年年化 / 超中证1000</th><th>5 年 IR / 年换手</th></tr></thead>
            <tbody>${rows}</tbody>
          </table></div>
        `;
      } else {
        resBox.innerHTML = '<p class="empty-note">尚未生成 O6 V2 实证报告。</p>';
      }
    }
  } catch (e) {
    if (campBox) campBox.innerHTML = `<p class="empty-note" style="color:var(--danger-ink);">读取体检数据异常：${_esc(e.message)}</p>`;
  }
}

// ── Boot ──
(async function bootV2() {
  syncV2OptIpoControls();
  if (window.innerWidth <= 768) {
    setV2ChartView('combined');
  }
  await Promise.all([
    loadV2Orders(false),
    loadV2Performance(false),
  ]);
  _v2TabFetchedAt['tab-home'] = Date.now();
  // Silently pre-warm all remaining tabs in background so switching tabs renders instantaneously
  Promise.allSettled([
    loadV2U3Dashboard(false).then(() => { _v2TabFetchedAt['tab-u3-o6'] = Date.now(); }),
    Promise.all([
      loadV2Overview(),
      loadV2Recommendations(false),
      loadV2OfficialFlows(false),
      loadV2Accuracy(false),
    ]).then(() => { _v2TabFetchedAt['tab-index-rebal'] = Date.now(); }),
    loadV2IpoRadar(false).then(() => { _v2TabFetchedAt['tab-ipo-subnew'] = Date.now(); }),
    loadV2OpsTab(false),
  ]);
})();
