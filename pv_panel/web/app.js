/* 日内出力训练面板前端：原生 JS + Canvas，无外部依赖。 */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const KEYS = ['central', 'rain_seat', 'rain_split'];
  const SERIES = {
    actual: { label: '实际出力', color: '#111827' },
    central: { label: '集中训练参照', color: '#2563eb' },
    rain_seat: { label: '摆法A 雨天集中一席', color: '#ea580c' },
    rain_split: { label: '摆法B 雨天均分', color: '#16a34a' },
  };

  const S = {
    overview: null,
    result: null,
    jobId: null,
    pollTimer: null,
    segIndex: 0,
    hoverIdx: null,
    segGeom: null,
    visible: { actual: true, central: true, rain_seat: true, rain_split: true, rain: true },
  };

  async function api(path, options) {
    const resp = await fetch(path, options || {});
    if (!resp.ok) throw new Error(`HTTP ${resp.status} @ ${path}`);
    return resp.json();
  }

  function fmtSci(v) {
    if (v === 0) return '0';
    if (Math.abs(v) < 1e-4) return v.toExponential(2);
    return v.toFixed(4);
  }

  /* ---------------- 初始化与控件 ---------------- */

  async function init() {
    $('runBtn').addEventListener('click', startRun);
    $('ratioSlider').addEventListener('input', onRatioInput);
    $('prevSeg').addEventListener('click', () => selectSegment(S.segIndex - 1));
    $('nextSeg').addEventListener('click', () => selectSegment(S.segIndex + 1));
    $('segLegend').addEventListener('change', (e) => {
      const name = e.target.dataset.series;
      if (name) {
        S.visible[name] = e.target.checked;
        drawSegmentChart();
      }
    });
    $('segChart').addEventListener('mousemove', onSegHover);
    $('segChart').addEventListener('mouseleave', () => {
      S.hoverIdx = null;
      $('hoverReadout').classList.remove('show');
      drawSegmentChart();
    });
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (S.result) {
          drawLossChart();
          drawOverviewChart();
          drawSegmentChart();
        }
      }, 180);
    });

    try {
      S.overview = await api('/api/overview');
      renderOverview(S.overview);
      buildSegmentPicker(S.overview);
      onRatioInput();
      $('apiChip').textContent = '服务在线';
    } catch (err) {
      $('apiChip').textContent = '服务连接失败';
      $('apiChip').classList.remove('chip-ok');
      console.error(err);
    }
    startRun();
  }

  function onRatioInput() {
    const slider = $('ratioSlider');
    const r = Number(slider.value);
    $('ratioValue').textContent = `${r} : 1`;
    if (!S.overview) return;
    const nRain = S.overview.rainy_days;
    const nSun = r * nRain;
    renderMixBar(nSun, nRain);
    const over = nSun > S.overview.sunny_days
      ? `；晴样本超出库内 ${S.overview.sunny_days} 条，按固定种子有放回采样`
      : '';
    $('mixText').textContent =
      `本次采样：晴 ${nSun.toLocaleString()} 天 + 雨 ${nRain} 天 = ${(nSun + nRain).toLocaleString()} 天（雨天全量）${over}`;
  }

  function renderMixBar(nSun, nRain) {
    const total = nSun + nRain;
    $('mixBar').innerHTML =
      `<i class="seg-sun" style="width:${(nSun / total) * 100}%"></i>` +
      `<i class="seg-rain" style="width:${(nRain / total) * 100}%"></i>`;
  }

  function renderOverview(o) {
    const stats = [
      { v: o.sunny_days + o.rainy_days, k: '站点天样本总数（天）', cls: '' },
      { v: `${o.sunny_days}`, k: '晴天样本（天）', cls: 'sun' },
      { v: `${o.rainy_days}`, k: '雨天样本（天）', cls: 'rain' },
      { v: o.ratio_text, k: '晴雨比（随库固定）', cls: '' },
      { v: `${o.t_points}×${o.dt_minutes}分`, k: '日内时间网格', cls: '' },
      { v: `${o.n_showers} 场`, k: '留出阵雨片段', cls: 'rain' },
    ];
    $('libraryInfo').innerHTML = stats
      .map((s) => `<div class="stat"><div class="v ${s.cls}">${s.v}</div><div class="k">${s.k}</div></div>`)
      .join('');
    $('stationList').innerHTML = o.stations
      .map((st) => `<span class="station-tag">${st.id} ${st.name} · ${st.capacity_kw.toFixed(0)}kW</span>`)
      .join('');
    $('dataPathNote').textContent =
      '数据文件：data/station_library.npz、data/shower_segments.npz；固定随机种子，可用 scripts/build_dataset.py 复现。';
  }

  function buildSegmentPicker(o) {
    $('segmentPicker').innerHTML = o.showers
      .map((s, i) =>
        `<button type="button" class="seg-btn${i === 0 ? ' active' : ''}" data-i="${i}" ` +
        `title="${s.station_name} ${s.start_label}–${s.end_label}，${s.duration_min} 分钟">` +
        `${s.id}<span class="seg-sub">${s.station_id} ${s.start_label}</span></button>`)
      .join('');
    $('segmentPicker').querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => selectSegment(Number(btn.dataset.i)));
    });
    $('segCounter').textContent = `1 / ${o.n_showers}`;
  }

  /* ---------------- 任务提交与轮询 ---------------- */

  function setRunningUI(running) {
    const btn = $('runBtn');
    btn.disabled = running;
    btn.querySelector('.btn-label').textContent = running ? '训练回测中…' : '运行三方回测';
    $('jobStatus').hidden = false;
  }

  async function startRun() {
    if (S.pollTimer) clearInterval(S.pollTimer);
    const params = {
      sunny_per_rain: Number($('ratioSlider').value),
      epochs: Number($('epochsInput').value) || 8,
      seats: Number($('seatsSelect').value),
    };
    setRunningUI(true);
    $('progressBar').style.width = '3%';
    const stage = $('jobStage');
    stage.classList.remove('error');
    stage.textContent = '提交任务…';
    try {
      const { job_id } = await api('/api/backtest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      });
      S.jobId = job_id;
      S.pollTimer = setInterval(pollJob, 500);
      pollJob();
    } catch (err) {
      stage.textContent = `提交失败：${err.message}`;
      stage.classList.add('error');
      setRunningUI(false);
    }
  }

  async function pollJob() {
    if (!S.jobId) return;
    try {
      const job = await api(`/api/jobs/${S.jobId}`);
      $('progressBar').style.width = `${(job.progress * 100).toFixed(1)}%`;
      const stage = $('jobStage');
      stage.textContent = job.stage || '';
      if (job.status === 'done') {
        clearInterval(S.pollTimer);
        S.pollTimer = null;
        S.result = job.result;
        renderResult();
        setRunningUI(false);
      } else if (job.status === 'error') {
        clearInterval(S.pollTimer);
        S.pollTimer = null;
        stage.classList.add('error');
        stage.textContent = '任务失败，请查看服务端日志';
        console.error(job.error);
        setRunningUI(false);
      }
    } catch (err) {
      console.error('poll failed', err);
    }
  }

  /* ---------------- 结果渲染 ---------------- */

  function renderResult() {
    const res = S.result;
    renderMixResult(res.mix);
    renderVerdict(res);
    renderMetricTable(res);
    renderSeatMaps(res);
    renderLossLegend();
    drawLossChart();
    selectSegment(Math.min(S.segIndex, res.shower_curves.length - 1));
    drawOverviewChart();
    $('runMeta').textContent =
      `配比 ${res.mix.sunny_per_rain}:1 · ${res.params.epochs} 轮 · ${res.params.seats} 席 · 批次 ${res.params.batch_days} 天`;
  }

  function renderMixResult(mix) {
    renderMixBar(mix.sunny_days, mix.rainy_days);
    $('mixText').innerHTML =
      `实际训练 mix：晴 <b>${mix.sunny_days.toLocaleString()}</b> 天 + 雨 <b>${mix.rainy_days}</b> 天` +
      ` = ${mix.total_days.toLocaleString()} 天；雨天占比 ${(mix.rain_fraction * 100).toFixed(1)}%` +
      (mix.sunny_oversampled ? '；晴天为有放回采样' : '');
  }

  function renderVerdict(res) {
    const a = res.acceptance;
    const equivCls = a.equiv_pass ? 'badge-pass' : 'badge-fail';
    const timeCls = a.time_pass ? 'badge-pass' : 'badge-fail';
    $('verdictBadges').innerHTML =
      `<div class="badge ${equivCls}">
         <span class="b-title"><span class="dot-ico"></span>等价性 ${a.equiv_pass ? 'PASS' : 'FAIL'}：两种摆法 vs 集中参照</span>
         <span class="b-detail">峰谷误差最大差距 ${fmtSci(a.max_gap_vs_central_kw)} kW（阈值 &lt; ${a.equiv_gap_limit_kw} kW）</span>
         <span class="b-detail">逐点曲线最大差异 ${fmtSci(a.curve_point_max_diff_kw)} kW；A ${fmtSci(a.curve_diff_by_layout.rain_seat)} / B ${fmtSci(a.curve_diff_by_layout.rain_split)}</span>
       </div>
       <div class="badge ${timeCls}">
         <span class="b-title"><span class="dot-ico"></span>训练耗时 ${a.time_pass ? 'PASS' : 'FAIL'}：4 核口径 8 轮</span>
         <span class="b-detail">三次训练最长 ${a.max_train_time_s.toFixed(2)} s（限 ${a.train_time_limit_s.toFixed(0)} s）；模型 ${res.params.hidden.join('→')}，Adam + 余弦衰减</span>
       </div>`;
  }

  function renderMetricTable(res) {
    $('metricTbody').innerHTML = KEYS.map((key) => {
      const cfg = res.configs[key];
      const m = cfg.metrics;
      const gapCell = key === 'central'
        ? '<td><span class="muted">参照基准</span></td>'
        : `<td><span class="${cfg.gap_vs_central_kw < res.acceptance.equiv_gap_limit_kw ? 'gap-zero' : 'gap-bad'}">${fmtSci(cfg.gap_vs_central_kw)}</span></td>`;
      return `<tr>
        <td><span class="model-dot" style="background:${SERIES[key].color}"></span>${cfg.label}</td>
        <td>${m.peak_err_kw.toFixed(3)}</td>
        <td>${m.valley_err_kw.toFixed(3)}</td>
        <td><b>${m.peak_valley_err_kw.toFixed(3)}</b></td>
        ${gapCell}
        <td>${cfg.train_time_s.toFixed(2)}</td>
        <td>${cfg.n_seats}</td>
      </tr>`;
    }).join('');
  }

  function renderSeatMaps(res) {
    $('seatMaps').innerHTML = KEYS.map((key) => {
      const cfg = res.configs[key];
      const seats = cfg.seat_map.map((s) => {
        const sunW = (s.sunny_days / s.total_days) * 100;
        const rainW = (s.rainy_days / s.total_days) * 100;
        return `<div class="seat">
          <div class="seat-id">席位 ${s.seat}</div>
          <div class="seat-bar"><i class="b-sun" style="width:${sunW}%"></i><i class="b-rain" style="width:${rainW}%"></i></div>
          <div class="seat-counts">晴 ${s.sunny_days} · 雨 ${s.rainy_days}</div>
        </div>`;
      }).join('');
      return `<div class="seat-layout">
        <div class="seat-layout-title">
          <span style="width:9px;height:9px;border-radius:50%;background:${SERIES[key].color};display:inline-block"></span>
          ${cfg.label}<span class="muted">（${cfg.n_seats} 个席位）</span>
        </div>
        <div class="seat-grid">${seats}</div>
      </div>`;
    }).join('');
  }

  function renderLossLegend() {
    $('lossLegend').innerHTML = KEYS
      .map((k) => `<span><i class="dot" style="background:${SERIES[k].color}"></i>${SERIES[k].label.split(' ')[0]}</span>`)
      .join('');
  }

  /* ---------------- 阵雨选择与明细表 ---------------- */

  function selectSegment(i) {
    if (!S.result) return;
    const n = S.result.shower_curves.length;
    S.segIndex = Math.max(0, Math.min(n - 1, i));
    S.hoverIdx = null;
    $('segmentPicker').querySelectorAll('.seg-btn').forEach((btn, idx) => {
      btn.classList.toggle('active', idx === S.segIndex);
    });
    $('segCounter').textContent = `${S.segIndex + 1} / ${n}`;
    $('prevSeg').disabled = S.segIndex === 0;
    $('nextSeg').disabled = S.segIndex === n - 1;
    renderSegMeta();
    renderSegTable();
    drawSegmentChart();
    drawOverviewChart();
  }

  function renderSegMeta() {
    const c = S.result.shower_curves[S.segIndex];
    const peak = Math.max(...c.actual_kw);
    const valley = Math.min(...c.actual_kw);
    const pi = c.actual_kw.indexOf(peak);
    const vi = c.actual_kw.indexOf(valley);
    $('segMeta').innerHTML =
      `<span class="meta-pill"><b>${c.id}</b></span>` +
      `<span class="meta-pill">${c.station_name}（${c.station_id}）</span>` +
      `<span class="meta-pill">${c.start_label}–${c.end_label} · ${c.duration_min} 分钟</span>` +
      `<span class="meta-pill">峰值降雨 ${c.peak_rain.toFixed(2)}</span>` +
      `<span class="meta-pill">实际峰 ${peak.toFixed(1)} kW @${c.hours_label[pi]}</span>` +
      `<span class="meta-pill">实际谷 ${valley.toFixed(1)} kW @${c.hours_label[vi]}</span>`;
  }

  function renderSegTable() {
    const i = S.segIndex;
    const c = S.result.shower_curves[i];
    const peak = Math.max(...c.actual_kw);
    const valley = Math.min(...c.actual_kw);
    let rows = `<tr>
      <td><span class="model-dot" style="background:${SERIES.actual.color}"></span>实际出力</td>
      <td>${peak.toFixed(1)}</td><td>—</td>
      <td>${valley.toFixed(1)}</td><td>—</td><td>—</td><td>—</td></tr>`;
    for (const key of KEYS) {
      const m = S.result.configs[key].segments[i].metrics;
      rows += `<tr>
        <td><span class="model-dot" style="background:${SERIES[key].color}"></span>${SERIES[key].label}</td>
        <td>${m.peak_pred_kw.toFixed(1)}</td>
        <td>${m.peak_err_kw.toFixed(2)}</td>
        <td>${m.valley_pred_kw.toFixed(1)}</td>
        <td>${m.valley_err_kw.toFixed(2)}</td>
        <td>${m.rmse_kw.toFixed(2)}</td>
        <td>${m.mae_kw.toFixed(2)}</td>
      </tr>`;
    }
    $('segTbody').innerHTML = rows;
  }

  /* ---------------- Canvas 通用工具 ---------------- */

  function prepareCanvas(cv) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (cv.width !== pw || cv.height !== ph) {
      cv.width = pw;
      cv.height = ph;
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px "PingFang SC", "Microsoft YaHei", system-ui, sans-serif';
    return { ctx, w, h };
  }

  function niceTicks(max, count) {
    if (max <= 0) return { step: 1, ticks: [0, 1] };
    const step0 = max / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    let step;
    if (norm < 1.5) step = mag;
    else if (norm < 3) step = 2 * mag;
    else if (norm < 7) step = 5 * mag;
    else step = 10 * mag;
    const ticks = [];
    for (let v = 0; v <= max + step * 0.5; v += step) ticks.push(Number(v.toFixed(6)));
    return { step, ticks };
  }

  function drawGridY(ctx, w, h, pad, yMax, opts) {
    const { ticks } = niceTicks(yMax, opts.count || 5);
    ctx.lineWidth = 1;
    ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ticks.forEach((t) => {
      const y = pad.t + (h - pad.t - pad.b) * (1 - t / yMax);
      ctx.strokeStyle = '#edf1f6';
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = opts.color || '#94a3b8';
      ctx.fillText(opts.format ? opts.format(t) : String(t), pad.l - 8, y);
    });
  }

  /* ---------------- 损失曲线 ---------------- */

  function drawLossChart() {
    const res = S.result;
    if (!res) return;
    const cv = $('lossChart');
    const { ctx, w, h } = prepareCanvas(cv);
    const pad = { l: 50, r: 16, t: 16, b: 30 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const series = KEYS.map((k) => ({ color: SERIES[k].color, values: res.configs[k].rmse_history_kw }));
    const n = res.params.epochs;
    const yMax = Math.max(...series.flatMap((s) => s.values)) * 1.15 || 1;
    drawGridY(ctx, w, h, pad, yMax, { format: (t) => t.toFixed(1) });

    const X = (i) => pad.l + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
    const Y = (v) => pad.t + ph * (1 - v / yMax);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#94a3b8';
    for (let i = 0; i < n; i++) ctx.fillText(String(i + 1), X(i), h - pad.b + 8);
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'left';
    ctx.fillText('轮次', w - pad.r - 26, h - 12);
    ctx.save();
    ctx.translate(12, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('阵雨 RMSE (kW)', 0, 0);
    ctx.restore();

    series.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.values.forEach((v, i) => { const x = X(i), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.fillStyle = s.color;
      s.values.forEach((v, i) => {
        ctx.beginPath();
        ctx.arc(X(i), Y(v), 2.6, 0, Math.PI * 2);
        ctx.fill();
      });
    });
  }

  /* ---------------- 20 场总览柱状 ---------------- */

  function drawOverviewChart() {
    const res = S.result;
    if (!res) return;
    const cv = $('overviewChart');
    const { ctx, w, h } = prepareCanvas(cv);
    const pad = { l: 46, r: 12, t: 14, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const n = res.shower_curves.length;
    const valuesByKey = KEYS.map((k) =>
      res.configs[k].segments.map((seg) => seg.metrics.peak_valley_err_kw));
    const yMax = Math.max(...valuesByKey.flat()) * 1.18 || 1;
    drawGridY(ctx, w, h, pad, yMax, { format: (t) => t.toFixed(1) });

    const Y = (v) => pad.t + ph * (1 - v / yMax);
    const groupW = pw / n;
    const barW = Math.min(9, groupW * 0.22);

    // 高亮当前选中场次
    const hiX = pad.l + groupW * S.segIndex;
    ctx.fillStyle = 'rgba(79,70,229,0.07)';
    ctx.fillRect(hiX + 1, pad.t, groupW - 2, ph);

    for (let i = 0; i < n; i++) {
      const center = pad.l + groupW * (i + 0.5);
      KEYS.forEach((k, j) => {
        const v = valuesByKey[j][i];
        const x = center + (j - 1) * barW * 1.25 - barW / 2;
        const y = Y(v);
        ctx.fillStyle = SERIES[k].color;
        ctx.globalAlpha = 0.92;
        ctx.fillRect(x, y, barW, pad.t + ph - y);
        ctx.globalAlpha = 1;
      });
      ctx.font = '9.5px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillStyle = S.segIndex === i ? '#4f46e5' : '#94a3b8';
      ctx.fillText(String(i + 1).padStart(2, '0'), center, h - pad.b + 9);
    }
    ctx.fillStyle = '#64748b';
    ctx.font = '11px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText('场次 SH01–SH20', w - pad.r, h - 12);
  }

  /* ---------------- 单场阵雨主图 ---------------- */

  function drawSegmentChart() {
    const res = S.result;
    if (!res) return;
    const cv = $('segChart');
    const { ctx, w, h } = prepareCanvas(cv);
    const curve = res.shower_curves[S.segIndex];
    const n = curve.actual_kw.length;
    const preds = {};
    KEYS.forEach((k) => { preds[k] = res.configs[k].segments[S.segIndex].pred_kw; });

    const pad = { l: 56, r: 48, t: 18, b: 38 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const allY = [curve.actual_kw, ...KEYS.map((k) => preds[k])].flat();
    const yMax = Math.max(...allY) * 1.12 || 10;

    const X = (i) => pad.l + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
    const Y = (v) => pad.t + ph * (1 - v / yMax);
    const RY = (v) => pad.t + ph * (1 - Math.max(0, Math.min(1, v)));
    S.segGeom = { pad, X, Y, RY, n, curve, preds };

    // 绘图区底色
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(pad.l, pad.t, pw, ph);

    drawGridY(ctx, w, h, pad, yMax, { format: (t) => t.toFixed(0) });

    // 右轴：降雨强度
    ctx.font = '10.5px system-ui, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
      ctx.fillStyle = '#0284c7';
      ctx.fillText(v.toFixed(2), w - pad.r + 7, RY(v));
    });
    ctx.save();
    ctx.translate(w - 8, pad.t + ph / 2);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillStyle = '#0284c7';
    ctx.fillText('降雨强度', 0, 0);
    ctx.restore();
    ctx.save();
    ctx.translate(13, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748b';
    ctx.fillText('出力 kW', 0, 0);
    ctx.restore();

    // X 时间标签
    ctx.font = '10.5px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#94a3b8';
    curve.hours_label.forEach((lab, i) => {
      if (n <= 10 || i % 2 === 0) ctx.fillText(lab, X(i), h - pad.b + 9);
    });

    // 降雨面积
    if (S.visible.rain) {
      ctx.beginPath();
      curve.rain.forEach((v, i) => { const x = X(i), y = RY(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.lineTo(X(n - 1), RY(0));
      ctx.lineTo(X(0), RY(0));
      ctx.closePath();
      ctx.fillStyle = 'rgba(14,165,233,0.16)';
      ctx.fill();
      ctx.beginPath();
      curve.rain.forEach((v, i) => { const x = X(i), y = RY(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.strokeStyle = 'rgba(2,132,199,0.75)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    const drawLine = (values, color, width, dash) => {
      ctx.beginPath();
      values.forEach((v, i) => { const x = X(i), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      if (dash) ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    if (S.visible.actual) drawLine(curve.actual_kw, SERIES.actual.color, 2.8);
    KEYS.forEach((k) => {
      if (S.visible[k]) drawLine(preds[k], SERIES[k].color, 1.9);
    });
    if (S.visible.actual) {
      ctx.fillStyle = SERIES.actual.color;
      curve.actual_kw.forEach((v, i) => {
        ctx.beginPath();
        ctx.arc(X(i), Y(v), 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // 悬停十字线与点位
    if (S.hoverIdx != null && S.hoverIdx >= 0 && S.hoverIdx < n) {
      const i = S.hoverIdx;
      ctx.strokeStyle = 'rgba(100,116,139,0.7)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(X(i), pad.t);
      ctx.lineTo(X(i), pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);
      const dotAt = (v, color) => {
        ctx.beginPath();
        ctx.arc(X(i), Y(v), 4, 0, Math.PI * 2);
        ctx.fillStyle = '#fff';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        ctx.stroke();
      };
      if (S.visible.actual) dotAt(curve.actual_kw[i], SERIES.actual.color);
      KEYS.forEach((k) => { if (S.visible[k]) dotAt(preds[k][i], SERIES[k].color); });
    }
  }

  function onSegHover(e) {
    const geom = S.segGeom;
    if (!geom || !S.result) return;
    const rect = $('segChart').getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const { pad, X, n } = geom;
    const pw = rect.width - pad.l - pad.r;
    const ratio = (mx - pad.l) / pw;
    const idx = Math.round(ratio * (n - 1));
    if (idx < 0 || idx > n - 1) {
      S.hoverIdx = null;
      $('hoverReadout').classList.remove('show');
      drawSegmentChart();
      return;
    }
    S.hoverIdx = idx;
    drawSegmentChart();

    const c = geom.curve;
    const i = idx;
    const rows = [`<div style="font-weight:700;margin-bottom:2px">${c.id} · ${c.hours_label[i]}</div>`];
    if (S.visible.rain) rows.push(`<div style="color:#7dd3fc">降雨 ${c.rain[i].toFixed(2)}</div>`);
    if (S.visible.actual) rows.push(`<div><span style="color:#cbd5e1">实际</span> ${c.actual_kw[i].toFixed(1)} kW</div>`);
    KEYS.forEach((k) => {
      if (S.visible[k]) {
        rows.push(`<div><span style="color:${SERIES[k].color}">●</span> ${SERIES[k].label.split(' ')[0]} ${geom.preds[k][i].toFixed(1)} kW</div>`);
      }
    });
    const ro = $('hoverReadout');
    ro.innerHTML = rows.join('');
    ro.classList.add('show');
    const wrap = $('segChart').parentElement.getBoundingClientRect();
    const localX = e.clientX - wrap.left;
    const localY = e.clientY - wrap.top;
    ro.style.left = `${Math.min(localX + 14, wrap.width - 190)}px`;
    ro.style.top = `${Math.max(localY - 10, 4)}px`;
  }

  document.addEventListener('DOMContentLoaded', init);
})();
