// Demo 介面：每 250 ms 讀 /api/status 更新畫面（格式見 demo/status.py）
"use strict";

const $ = (id) => document.getElementById(id);
const POLL_MS = 250;
const STALE_S = 5; // 狀態超過 5 秒沒更新就標示「學習程式沒有回應」

let objects = [];
let hasImages = false;
let cells = [];
let lastFrame = null;

const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const fmt = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d));
const nameOf = (lab) => (lab == null || !objects[lab] ? "—" : `${objects[lab].name}（${objects[lab].object}）`);

async function init() {
  try {
    const r = await fetch("/api/objects");
    const d = await r.json();
    objects = d.objects;
    hasImages = d.images;
  } catch (e) {
    objects = [];
  }
  buildGrid();
  poll();
}

function buildGrid() {
  const g = $("grid");
  g.innerHTML = "";
  cells = [];
  for (let c = 0; c < 10; c++) {
    const label = document.createElement("div");
    label.className = "cat";
    label.textContent = objects[c * 5] ? objects[c * 5].category_zh : `類別 ${c + 1}`;
    g.appendChild(label);
    for (let i = 0; i < 5; i++) {
      const lab = c * 5 + i;
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.title = nameOf(lab);
      const o = objects[lab];
      if (o && o.thumb) {
        const img = document.createElement("img");
        img.src = `/frame/${o.thumb}`;
        img.alt = o.name;
        cell.appendChild(img);
      } else {
        const no = document.createElement("span");
        no.className = "no";
        no.textContent = `o${lab + 1}`;
        cell.appendChild(no);
      }
      g.appendChild(cell);
      cells[lab] = cell;
    }
  }
}

async function poll() {
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    render(await r.json());
  } catch (e) {
    setConn(false, "server 沒有回應");
  }
  setTimeout(poll, POLL_MS);
}

function setConn(ok, text) {
  const c = $("conn");
  c.className = `badge conn ${ok ? "ok" : "err"}`;
  c.textContent = text;
}

const MODE = { recognize: "辨識", new_object: "新物件", learning: "學習中", evaluating: "評估中", idle: "待機" };

function render(s) {
  $("fake-badge").hidden = !s.fake;
  const age = s.server_t && s.t ? s.server_t - s.t : 0;
  if (!s.t) setConn(false, "還沒有狀態");
  else if (age > STALE_S && s.mode !== "idle") setConn(false, `學習程式 ${Math.round(age)} 秒沒更新`);
  else setConn(true, s.fake ? "假資料執行中" : "已連線");

  document.querySelectorAll("#stages li").forEach((li) => li.classList.toggle("on", Number(li.dataset.stage) === s.stage));
  const tag = $("mode-tag");
  tag.textContent = MODE[s.mode] || "—";
  tag.className = `mode-tag ${s.mode === "learning" ? "learning" : ""}`;
  $("message").textContent = s.message || "";

  renderFrame(s.frame || {});
  renderLearn(s.learn || {});
  renderMemory(s.memory || {});
  renderAcc(s.acc || {}, s.history || []);
  renderHistory(s.history || [], (s.learn && s.learn.limit_s) || 60);
  renderGrid(s.known || [], s.new, (s.frame || {}).label);
  renderSystem(s.system || {});
}

function renderFrame(f) {
  const img = $("frame"), ph = $("frame-ph");
  if (f.path && f.path !== lastFrame) {
    lastFrame = f.path;
    if (hasImages) {
      img.src = `/frame/${f.path}`;
      img.hidden = false;
      ph.hidden = true;
    } else {
      img.hidden = true;
      ph.hidden = false;
      ph.innerHTML = `${nameOf(f.label)}<small>${f.path}</small><small>（沒有 CORe50 影像，顯示路徑）</small>`;
    }
  }
  $("truth").textContent = nameOf(f.label);
  const v = $("verdict");
  if (f.pred == null) {
    $("pred").textContent = "—";
    v.textContent = "";
    v.className = "verdict";
  } else {
    $("pred").textContent = nameOf(f.pred);
    const ok = f.pred === f.label;
    v.textContent = ok ? "✓ 正確" : "✗ 錯誤";
    v.className = `verdict ${ok ? "ok" : "no"}`;
  }
  $("conf").textContent = f.conf == null ? "—" : `${Math.round(f.conf * 100)}%`;
  $("conf-bar").style.width = f.conf == null ? "0" : `${f.conf * 100}%`;
}

function renderLearn(l) {
  const limit = l.limit_s || 60;
  $("learn-limit").textContent = fmt(limit, 0);
  $("learn-s").textContent = l.elapsed_s == null ? "—" : fmt(l.elapsed_s);
  const frac = Math.min((l.elapsed_s || 0) / limit, 1);
  const fill = $("learn-fill");
  fill.style.width = `${frac * 100}%`;
  fill.className = `fill ${(l.elapsed_s || 0) > limit ? "bad" : ""}`;
  const ft = l.frozen_total || 60, st = l.steps || 12;
  $("frozen-fill").style.width = `${((l.frozen_done || 0) / ft) * 100}%`;
  $("frozen-txt").textContent = `${l.frozen_done || 0} / ${ft}`;
  $("train-fill").style.width = `${((l.step || 0) / st) * 100}%`;
  $("train-txt").textContent = `${Math.floor(l.step || 0)} / ${st}`;
  $("ph-frozen").classList.toggle("active", l.phase === "frozen");
  $("ph-train").classList.toggle("active", l.phase === "train");
}

function renderMemory(m) {
  const limit = m.limit_mib || 1024;
  $("mem-limit").textContent = fmt(limit, 0);
  $("mem-cur").textContent = fmt(m.current_mib, 0);
  $("mem-peak-txt").textContent = fmt(m.peak_mib, 0);
  const fill = $("mem-fill");
  const frac = Math.min((m.current_mib || 0) / limit, 1);
  fill.style.width = `${frac * 100}%`;
  fill.className = `fill ${frac > 0.95 ? "bad" : frac > 0.9 ? "warn" : ""}`;
  $("mem-peak").style.left = `${Math.min((m.peak_mib || 0) / limit, 1) * 100}%`;
  const src = { cgroup: "來源：cgroup", self: "來源：程式回報", fake: "來源：模擬" }[m.source] || "";
  $("mem-src").textContent = m.error ? m.error : src;
}

function renderAcc(a, hist) {
  $("old-before").textContent = pct(a.old_before);
  $("old-after").textContent = pct(a.old_after);
  $("new-before").textContent = pct(a.new_before);
  $("new-after").textContent = pct(a.new_after);
  const last = hist.length ? hist[hist.length - 1].object : null;
  $("new-name").textContent = last == null ? "" : `（${objects[last] ? objects[last].name : "o" + (last + 1)}）`;
}

function renderHistory(h, limit) {
  const svg = $("history");
  // 用實際尺寸當 viewBox，文字不會被拉長
  const W = Math.max(svg.clientWidth, 200), H = Math.max(svg.clientHeight, 80), top = 14, bottom = 18, n = 15;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const items = h.slice(-n);
  const ymax = Math.max(limit * 1.15, ...items.map((x) => x.learn_s || 0));
  const y = (v) => H - bottom - (v / ymax) * (H - top - bottom);
  const bw = W / n;
  let out = `<line x1="0" x2="${W}" y1="${y(limit)}" y2="${y(limit)}" stroke="#191919" stroke-width="1.5" stroke-dasharray="5 4"/>`;
  out += `<text x="${W - 4}" y="${y(limit) - 4}" font-size="11" text-anchor="end" fill="#191919">上限 ${limit} s</text>`;
  items.forEach((it, i) => {
    const x = i * bw + 3, v = it.learn_s || 0;
    const over = v > limit;
    out += `<rect x="${x}" y="${y(v)}" width="${bw - 6}" height="${H - bottom - y(v)}" rx="3" fill="${over ? "#c43a31" : "#257de0"}"><title>${nameOf(it.object)}：${fmt(v)} s，峰值 ${fmt(it.peak_mib, 0)} MiB</title></rect>`;
    out += `<text x="${x + (bw - 6) / 2}" y="${H - 4}" font-size="10" text-anchor="middle" fill="#5c5c5c">o${it.object + 1}</text>`;
  });
  svg.innerHTML = out;
  if (!h.length) {
    $("hist-summary").textContent = "還沒學過新物件";
    return;
  }
  const ts = h.map((x) => x.learn_s || 0), ps = h.map((x) => x.peak_mib || 0);
  const mean = ts.reduce((a, b) => a + b, 0) / ts.length;
  $("hist-summary").textContent =
    `學了 ${h.length} 個新物件 · 平均 ${fmt(mean)} s · 最長 ${fmt(Math.max(...ts))} s · 記憶體峰值最高 ${fmt(Math.max(...ps), 0)} MiB`;
}

function renderGrid(known, newLab, current) {
  const k = new Set(known);
  cells.forEach((cell, lab) => {
    cell.classList.toggle("known", k.has(lab));
    cell.classList.toggle("new", lab === newLab);
    cell.classList.toggle("current", lab === current);
  });
  $("known-n").textContent = known.length;
}

function renderSystem(s) {
  $("sys-temp").textContent = s.temp_c == null ? "溫度 —" : `溫度 ${fmt(s.temp_c)} °C`;
  $("sys-freq").textContent = s.freq_mhz == null ? "CPU —" : `CPU ${s.freq_mhz} MHz`;
  const thr = $("sys-thr");
  if (s.throttled && s.throttled !== "0x0") {
    thr.textContent = `⚠ 降頻 / 電壓不足（${s.throttled}）`;
    thr.className = "warn";
  } else {
    thr.textContent = s.throttled ? "沒有降頻" : "";
    thr.className = "";
  }
}

init();
