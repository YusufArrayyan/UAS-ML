/**
 * AquaLens — Prototipe Klasifikasi Kualitas Air (100% Client-Side)
 */
(function () {
  "use strict";

  const DATA = window.WATER_APP_DATA;
  if (!DATA) return;

  const FEATURES = DATA.features;
  const FEAT_MAP = Object.fromEntries(FEATURES.map((f) => [f.key, f]));
  const TREES = DATA.trees;

  const PRESET_SHORT = {
    "2820": "pH kosong (2820)",
    "2605": "Sulfat kosong (2605)",
    "1339": "pH & Sulfat kosong (1339)",
    "54": "Semua terukur (54)",
  };

  // ==========================================================================
  // 1. PIPELINE INFERENSI RANDOM FOREST
  // ==========================================================================
  function parseNumericValue(raw) {
    if (raw === null || raw === undefined) return null;
    if (typeof raw === "number") return Number.isFinite(raw) ? raw : null;
    const str = String(raw).trim();
    if (!str || ["none", "null", "nan", "na"].includes(str.toLowerCase())) return null;
    const num = Number(str.replace(",", "."));
    return Number.isFinite(num) ? num : null;
  }

  function predictRows(rows) {
    const predictions = [];
    const probs = [];
    const statusKosongList = [];
    const imputedList = [];
    const warnings = [];

    rows.forEach((row, rowIdx) => {
      const rowLabel = row.id_baris !== undefined ? row.id_baris : rowIdx;
      const statusKosong = {};
      const imputed = {};
      const scaledVec = new Array(FEATURES.length);
      let kosongCount = 0;

      FEATURES.forEach((f, idx) => {
        const val = parseNumericValue(row[f.key]);
        const isMissing = val === null;
        statusKosong[f.key] = isMissing;
        if (isMissing) kosongCount += 1;

        const usedVal = isMissing ? f.median : val;
        imputed[f.key] = usedVal;
        scaledVec[idx] = (usedVal - f.meanImputed) / f.scale;

        if (!isMissing) {
          if (f.validMin !== null && val < f.validMin) {
            warnings.push({ label: `${f.key} di bawah batas (${val})`, badge: `< ${f.validMin}` });
          }
          if (f.validMax !== null && val > f.validMax) {
            warnings.push({ label: `${f.key} melebihi batas (${val})`, badge: `> ${f.validMax}` });
          }
        }
      });

      if (kosongCount === FEATURES.length) {
        warnings.push({ label: "Semua 9 parameter kosong", badge: "100% median" });
      } else if (statusKosong.ph) {
        warnings.push({ label: `pH kosong → pakai median ${FEAT_MAP.ph.median.toFixed(2)}`, badge: "Error 40,4%" });
      }

      let probSum = 0;
      for (let t = 0; t < TREES.length; t++) {
        const nodes = TREES[t];
        let nodeIdx = 0;
        while (true) {
          const n = nodes[nodeIdx];
          if (n[0] === -1) {
            probSum += n[1];
            break;
          }
          nodeIdx = scaledVec[n[0]] <= n[1] ? n[2] : n[3];
        }
      }

      const probPotable = probSum / TREES.length;
      predictions.push(probPotable > 0.5 ? 1 : 0);
      probs.push(Number(probPotable.toFixed(4)));
      statusKosongList.push(statusKosong);
      imputedList.push(imputed);
    });

    return { predictions, probs, statusKosongList, imputedList, warnings };
  }

  function analyzeSingleSample(inputObj) {
    const res = predictRows([{ id_baris: 0, ...inputObj }]);
    const statusKosong = res.statusKosongList[0];
    const imputed = res.imputedList[0];
    const prob = res.probs[0];
    const pred = res.predictions[0];

    let jumlahKosong = 0;
    const detailRows = [];
    const rekomendasi = [];

    FEATURES.forEach((f) => {
      const kosong = statusKosong[f.key];
      if (kosong) jumlahKosong += 1;
      const valPakai = imputed[f.key];
      const zScore = (valPakai - f.meanImputed) / f.scale;

      detailRows.push({
        key: f.key,
        label: f.label,
        satuan: f.satuan,
        kosong,
        valPakai,
        median: f.median,
        q1q3: `${f.q1.toFixed(1)}–${f.q3.toFixed(1)}`,
        zScore,
        importance: f.importance,
      });

      if (kosong) {
        rekomendasi.push({
          key: f.key,
          label: f.label,
          importance: f.importance,
          sub: f.key === "ph" ? "Dampak kesalahan tertinggi" : `Median ${f.median.toFixed(2)}`,
        });
      }
    });

    rekomendasi.sort((a, b) => b.importance - a.importance);

    return {
      pred,
      prob,
      jumlahKosong,
      detailRows,
      rekomendasi,
      warnings: res.warnings,
      phAkhir: imputed.ph,
    };
  }

  // ==========================================================================
  // 2. TAB NAVIGATION
  // ==========================================================================
  const tabs = [...document.querySelectorAll(".nav-tab")];

  function activateTab(id) {
    tabs.forEach((tab) => {
      const active = tab.dataset.tab === id;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === id);
    });
  }

  tabs.forEach((btn, index) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (event) => {
      let target;
      if (event.key === "ArrowRight") target = (index + 1) % tabs.length;
      if (event.key === "ArrowLeft") target = (index - 1 + tabs.length) % tabs.length;
      if (event.key === "Home") target = 0;
      if (event.key === "End") target = tabs.length - 1;
      if (target === undefined) return;
      event.preventDefault();
      activateTab(tabs[target].dataset.tab);
      tabs[target].focus();
    });
  });

  document.querySelectorAll("[data-open-tab]").forEach((link) => {
    link.addEventListener("click", () => {
      activateTab(link.dataset.openTab);
      document.getElementById(link.dataset.openTab).focus({ preventScroll: true });
    });
  });

  document.querySelectorAll(".pill-switch-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pill-switch-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-pressed", "false");
      });
      document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-pressed", "true");
      document.getElementById(btn.dataset.subtab).classList.add("active");
    });
  });

  // ==========================================================================
  // 3. TAB 1: CEK SAMPEL (CLEAN & VISUAL)
  // ==========================================================================
  const stateSingle = {
    activePreset: "2820",
    values: { ...DATA.presets[0].values },
  };

  function renderPresetChips() {
    const container = document.getElementById("preset-chips");
    container.innerHTML = "";
    DATA.presets
      .filter((p) => p.id !== "empty")
      .forEach((p) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "chip-btn" + (stateSingle.activePreset === p.id ? " active" : "");
        btn.textContent = PRESET_SHORT[p.id] || p.label;
        btn.setAttribute("aria-pressed", String(stateSingle.activePreset === p.id));
        btn.addEventListener("click", () => {
          stateSingle.activePreset = p.id;
          stateSingle.values = { ...p.values };
          syncInputsFromState();
          renderPresetChips();
          updateSingleAnalysisUI();
        });
        container.appendChild(btn);
      });
  }

  function buildInputGrid() {
    const grid = document.getElementById("input-grid");
    grid.innerHTML = "";

    FEATURES.forEach((f) => {
      const item = document.createElement("div");
      item.className = "field-item";
      item.innerHTML = `
        <div class="field-top">
          <div class="field-label" title="${f.deskripsi}">
            <label class="field-name" for="inp-${f.key}">${f.label}</label>
            <span class="field-unit">${f.satuan}</span>
          </div>
          <span id="tag-${f.key}" class="state-dot"></span>
        </div>
        <div class="input-box">
          <input
            type="number"
            id="inp-${f.key}"
            class="num-input"
            step="${f.step}"
            placeholder="Median ${f.median.toFixed(2)}"
            title="${f.deskripsi}"
          />
          <button type="button" class="clr-btn" id="clr-${f.key}" title="Kosongkan ${f.label}" aria-label="Kosongkan ${f.label}">×</button>
        </div>
      `;

      const inputEl = item.querySelector(`#inp-${f.key}`);
      const clearBtn = item.querySelector(`#clr-${f.key}`);

      inputEl.addEventListener("input", () => {
        stateSingle.activePreset = null;
        renderPresetChips();
        const raw = inputEl.value.trim();
        stateSingle.values[f.key] = raw === "" ? null : parseNumericValue(raw);
        updateFieldBadge(f);
        updateSingleAnalysisUI();
      });

      clearBtn.addEventListener("click", () => {
        stateSingle.activePreset = null;
        renderPresetChips();
        inputEl.value = "";
        stateSingle.values[f.key] = null;
        updateFieldBadge(f);
        updateSingleAnalysisUI();
      });

      grid.appendChild(item);
    });

    document.getElementById("btn-clear-all").addEventListener("click", () => {
      stateSingle.activePreset = "empty";
      FEATURES.forEach((f) => {
        stateSingle.values[f.key] = null;
      });
      syncInputsFromState();
      renderPresetChips();
      updateSingleAnalysisUI();
    });
  }

  function updateFieldBadge(f) {
    const inp = document.getElementById(`inp-${f.key}`);
    const tag = document.getElementById(`tag-${f.key}`);
    const clrBtn = document.getElementById(`clr-${f.key}`);
    const val = stateSingle.values[f.key];

    inp.classList.remove("is-imputed", "is-danger");

    if (val === null) {
      inp.classList.add("is-imputed");
      tag.className = "state-dot imputed";
      tag.textContent = "Median";
      clrBtn.classList.add("hidden");
    } else {
      clrBtn.classList.remove("hidden");
      const outLow = f.validMin !== null && val < f.validMin;
      const outHigh = f.validMax !== null && val > f.validMax;
      if (outLow || outHigh) {
        inp.classList.add("is-danger");
        tag.className = "state-dot danger";
        tag.textContent = "Ekstrem";
      } else {
        tag.className = "state-dot measured";
        tag.textContent = "Diukur";
      }
    }
  }

  function syncInputsFromState() {
    FEATURES.forEach((f) => {
      const inp = document.getElementById(`inp-${f.key}`);
      const val = stateSingle.values[f.key];
      inp.value = val === null ? "" : Number(val.toFixed(2));
      updateFieldBadge(f);
    });
  }

  function updateSingleAnalysisUI() {
    const res = analyzeSingleSample(stateSingle.values);
    const terukur = 9 - res.jumlahKosong;
    const isPotable = res.pred === 1;
    const pctNum = res.prob * 100;
    const inUncertainZone = res.prob >= 0.4 && res.prob <= 0.6;

    // 1. Verdict Radial Card
    const predCard = document.getElementById("prediksi-card");
    predCard.className = `surface verdict-surface ${isPotable ? "potable" : "nonpotable"}`;

    const r = 38;
    const circ = 2 * Math.PI * r;
    const offset = circ * (1 - Math.min(1, Math.max(0, res.prob)));
    const ringColor = isPotable ? "var(--green)" : "var(--red)";

    const dotsHtml = res.detailRows
      .map(
        (d) =>
          `<span class="dot-cell ${d.kosong ? "miss" : ""}" title="${d.label}: ${
            d.kosong ? "Median" : "Diukur"
          }"></span>`
      )
      .join("");

    predCard.innerHTML = `
      <div class="verdict-main">
        <div class="verdict-left">
          <span class="verdict-kicker">Hasil Prediksi Model</span>
          <div class="verdict-big">${isPotable ? "Potable" : "Nonpotable"}</div>
          <div class="verdict-chips">
            <span class="v-chip">${isPotable ? "Label 1" : "Label 0"}</span>
            ${
              inUncertainZone
                ? `<span class="v-chip warn">Zona Ragu (40–60%)</span>`
                : `<span class="v-chip ${isPotable ? "ok" : ""}">Di luar zona ragu</span>`
            }
          </div>
        </div>

        <div class="ring-box" title="Peluang kelas Potable (1)">
          <svg width="92" height="92" viewBox="0 0 92 92">
            <circle cx="46" cy="46" r="${r}" fill="none" stroke="rgba(15,23,42,0.08)" stroke-width="8" />
            <circle
              cx="46" cy="46" r="${r}" fill="none"
              stroke="${ringColor}" stroke-width="8" stroke-linecap="round"
              stroke-dasharray="${circ.toFixed(1)}"
              stroke-dashoffset="${offset.toFixed(1)}"
              transform="rotate(-90 46 46)"
            />
          </svg>
          <div class="ring-center">
            <span class="ring-val">${pctNum.toFixed(1)}%</span>
            <span class="ring-sub">Potable</span>
          </div>
        </div>
      </div>

      <div class="dots-footer">
        <span class="micro-note"><strong>${terukur}/9</strong> parameter diukur</span>
        <div class="dots-row" title="Hijau = Diukur · Kuning = Median">${dotsHtml}</div>
      </div>
    `;

    // 2. Concise Key-Value Insights (Zero Paragraphs!)
    const insightsCard = document.getElementById("insights-card");
    const notices = [...res.warnings];
    if (inUncertainZone) {
      notices.push({ label: "Skor di zona ragu", badge: `${pctNum.toFixed(1)}% (40–60%)` });
    }
    if (res.phAkhir >= 6.5 && res.phAkhir <= 8.5) {
      notices.push({ label: `pH area netral (${res.phAkhir.toFixed(2)})`, badge: "Error 37,3%" });
    }

    const noticesHtml =
      notices.length > 0
        ? `<div>
            <div class="sec-label">Perhatian</div>
            <div class="kv-list">
              ${notices
                .map(
                  (n) => `
                <div class="kv-row">
                  <span class="kv-left">${n.label}</span>
                  <span class="kv-right">${n.badge}</span>
                </div>`
                )
                .join("")}
            </div>
          </div>`
        : "";

    let prioHtml = "";
    if (res.rekomendasi.length === 0) {
      prioHtml = `
        <div>
          <div class="sec-label">Kelengkapan</div>
          <div class="kv-row ok">
            <span class="kv-left">Semua 9 parameter diukur langsung</span>
            <span class="kv-right" style="color:var(--green-ink)">100% Asli</span>
          </div>
        </div>`;
    } else {
      const top3 = res.rekomendasi.slice(0, 3);
      const rest = res.rekomendasi.slice(3);
      prioHtml = `
        <div>
          <div class="sec-label">Prioritas Ukur Ulang</div>
          <div class="kv-list">
            ${top3
              .map(
                (item, idx) => `
              <div class="prio-row ${idx === 0 ? "first" : ""}">
                <div class="prio-l">
                  <span class="prio-badge">${idx + 1}</span>
                  <div>
                    <div class="prio-title">${item.label}</div>
                    <div class="prio-sub">${item.sub}</div>
                  </div>
                </div>
                <span class="prio-wt">${(item.importance * 100).toFixed(1)}%</span>
              </div>`
              )
              .join("")}
          </div>
          ${
            rest.length > 0
              ? `<div class="micro-note" style="margin-top:6px;">Lainnya: ${rest.map((r) => r.key).join(", ")}</div>`
              : ""
          }
        </div>`;
    }

    insightsCard.innerHTML = noticesHtml + prioHtml;

    // 3. Detail Table
    document.getElementById("detail-tbody").innerHTML = res.detailRows
      .map(
        (r) => `
      <tr class="${r.kosong ? "row-imputed" : ""}">
        <td><strong>${r.label}</strong></td>
        <td>${r.kosong ? `<span class="tag-pill warn">Median</span>` : `<span class="tag-pill ok">Diukur</span>`}</td>
        <td class="num"><strong>${r.valPakai.toFixed(2)}</strong></td>
        <td class="num">${r.median.toFixed(2)}</td>
        <td class="num">${r.q1q3}</td>
      </tr>`
      )
      .join("");

    // 4. Z-Score SVG
    renderZScoreSVG(res.detailRows);

    const tagsEl = document.getElementById("zona-notes");
    const tagChips = [];
    if (res.jumlahKosong > 0) tagChips.push(`${res.jumlahKosong} parameter pakai median`);
    if (inUncertainZone) tagChips.push("Probabilitas di zona ragu");
    if (res.phAkhir >= 6.5 && res.phAkhir <= 8.5) tagChips.push("pH netral (rawan tumpang tindih)");
    tagsEl.innerHTML = tagChips.map((t) => `<span class="v-chip">${t}</span>`).join("");
  }

  function renderZScoreSVG(rows) {
    const wrap = document.getElementById("zscore-chart");
    const width = 520;
    const rowH = 28;
    const padTop = 10;
    const padBottom = 24;
    const padLeft = 165;
    const padRight = 46;
    const height = padTop + rows.length * rowH + padBottom;
    const plotW = width - padLeft - padRight;

    const maxZ = Math.max(2.5, ...rows.map((r) => Math.abs(r.zScore))) + 0.4;
    const xZero = padLeft + plotW / 2;
    const scaleX = (z) => xZero + (z / maxZ) * (plotW / 2);

    const barsSvg = rows
      .map((r, i) => {
        const y = padTop + i * rowH;
        const barH = 15;
        const barY = y + (rowH - barH) / 2;
        const xVal = scaleX(r.zScore);
        const bx = r.zScore >= 0 ? xZero : xVal;
        const bw = Math.max(2, Math.abs(xVal - xZero));
        const fill = r.kosong ? "#d97706" : r.zScore >= 0 ? "#2563eb" : "#0d9488";
        const textX = r.zScore >= 0 ? xVal + 6 : xVal - 6;
        const anchor = r.zScore >= 0 ? "start" : "end";
        return `
          <g>
            <text x="${padLeft - 10}" y="${y + rowH / 2 + 4}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">${r.label}</text>
            <rect x="${bx.toFixed(1)}" y="${barY}" width="${bw.toFixed(1)}" height="${barH}" rx="4" fill="${fill}" />
            <text x="${textX.toFixed(1)}" y="${y + rowH / 2 + 4}" text-anchor="${anchor}" font-size="10" font-weight="600" fill="#475569">${r.zScore >= 0 ? "+" : ""}${r.zScore.toFixed(2)}</text>
          </g>`;
      })
      .join("");

    wrap.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">
        <line x1="${xZero}" y1="${padTop}" x2="${xZero}" y2="${height - padBottom}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="3,3" />
        ${barsSvg}
        <text x="${xZero}" y="${height - 6}" text-anchor="middle" font-size="10" fill="#64748b">Z = 0 (Rata-rata Latih)</text>
      </svg>`;
  }

  // ==========================================================================
  // 4. TAB 2: BATCH CSV
  // ==========================================================================
  const stateBatch = {
    sourceMode: "sample15",
    showMarker: true,
    uploadedRows: null,
    lastResult: null,
    lastRawRows: null,
  };

  function parseCSVText(text) {
    const lines = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n").filter((l) => l.trim().length > 0);
    if (lines.length < 2) return [];
    const sep = lines[0].includes(";") && !lines[0].includes(",") ? ";" : ",";
    const headers = lines[0].split(sep).map((h) => h.trim().replace(/^"|"$/g, ""));
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const cells = lines[i].split(sep).map((c) => c.trim().replace(/^"|"$/g, ""));
      const obj = {};
      headers.forEach((h, idx) => { obj[h] = cells[idx] !== undefined ? cells[idx] : ""; });
      if (obj.id_baris === undefined || obj.id_baris === "") obj.id_baris = i;
      rows.push(obj);
    }
    return rows;
  }

  function renderBatchTable() {
    const rows = stateBatch.sourceMode === "sample15" ? DATA.batch15 : stateBatch.uploadedRows || [];
    const metricsEl = document.getElementById("batch-metrics");
    const thead = document.getElementById("batch-thead");
    const tbody = document.getElementById("batch-tbody");
    const exportBtn = document.getElementById("btn-export-batch");

    if (rows.length === 0) {
      metricsEl.innerHTML = "";
      thead.innerHTML = "";
      tbody.innerHTML = `<tr><td style="padding:28px;text-align:center;color:var(--ink-3);">Unggah file CSV atau pilih 15 Sampel Contoh.</td></tr>`;
      exportBtn.disabled = true;
      return;
    }

    exportBtn.disabled = false;
    const res = predictRows(rows);
    stateBatch.lastResult = res;
    stateBatch.lastRawRows = rows;

    const incompleteCount = res.statusKosongList.filter((st) => FEATURES.some((f) => st[f.key])).length;
    const potableCount = res.predictions.filter((p) => p === 1).length;

    metricsEl.innerHTML = `
      <div class="kpi-card">
        <span class="kpi-lbl">Total Sampel</span>
        <strong class="kpi-num">${rows.length}</strong>
        <span class="kpi-sub">Baris data</span>
      </div>
      <div class="kpi-card ${incompleteCount > 0 ? "warn" : ""}">
        <span class="kpi-lbl">Ada Nilai Median</span>
        <strong class="kpi-num">${incompleteCount}</strong>
        <span class="kpi-sub">Belum lengkap</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-lbl">Diprediksi Potable</span>
        <strong class="kpi-num">${potableCount}</strong>
        <span class="kpi-sub">${((potableCount / rows.length) * 100).toFixed(0)}% sampel</span>
      </div>`;

    thead.innerHTML = `
      <tr>
        <th>ID</th>
        ${FEATURES.map((f) => `<th class="num">${f.key}</th>`).join("")}
        <th class="num">Kosong</th>
        <th>Prediksi</th>
        <th class="num">Peluang</th>
      </tr>`;

    tbody.innerHTML = rows
      .map((row, idx) => {
        const st = res.statusKosongList[idx];
        const imp = res.imputedList[idx];
        const pred = res.predictions[idx];
        const prob = res.probs[idx];
        const missingCnt = FEATURES.filter((f) => st[f.key]).length;
        const rowId = row.id_baris !== undefined ? row.id_baris : idx + 1;

        const cells = FEATURES.map((f) => {
          const isMiss = st[f.key];
          const val = imp[f.key];
          if (isMiss && stateBatch.showMarker) {
            return `<td class="num cell-imputed" title="Median latih (${f.median.toFixed(2)})">${val.toFixed(2)}</td>`;
          }
          return `<td class="num">${val.toFixed(2)}</td>`;
        }).join("");

        return `
          <tr>
            <td><strong>#${rowId}</strong></td>
            ${cells}
            <td class="num">${missingCnt > 0 ? `<span class="tag-pill warn">${missingCnt}</span>` : "0"}</td>
            <td>${pred === 1 ? `<span class="tag-pill ok">Potable</span>` : `<span class="tag-pill bad">Nonpotable</span>`}</td>
            <td class="num"><strong>${(prob * 100).toFixed(0)}%</strong></td>
          </tr>`;
      })
      .join("");
  }

  function setupBatchControls() {
    document.querySelectorAll("[data-batch-src]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-batch-src]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stateBatch.sourceMode = btn.dataset.batchSrc;
        document.getElementById("upload-zone").classList.toggle("hidden", stateBatch.sourceMode !== "upload");
        renderBatchTable();
      });
    });

    document.getElementById("toggle-penanda-batch").addEventListener("change", (e) => {
      stateBatch.showMarker = e.target.checked;
      renderBatchTable();
    });

    const fileInput = document.getElementById("csv-file-input");
    const uploadZone = document.getElementById("upload-zone");
    const statusEl = document.getElementById("upload-filename");

    document.getElementById("btn-choose-csv").addEventListener("click", () => fileInput.click());

    const handleFile = (file) => {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        const parsed = parseCSVText(ev.target.result);
        stateBatch.uploadedRows = parsed;
        statusEl.textContent = `${file.name} (${parsed.length} baris)`;
        statusEl.classList.remove("hidden");
        renderBatchTable();
      };
      reader.readAsText(file, "utf-8");
    };

    fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
    uploadZone.addEventListener("dragover", (e) => { e.preventDefault(); uploadZone.classList.add("dragover"); });
    uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
    uploadZone.addEventListener("drop", (e) => { e.preventDefault(); uploadZone.classList.remove("dragover"); handleFile(e.dataTransfer.files[0]); });

    document.getElementById("btn-download-template").addEventListener("click", () => {
      const cols = ["id_baris", ...FEATURES.map((f) => f.key)];
      const rows = DATA.batch15.slice(0, 3).map((r) => cols.map((c) => (r[c] ?? "")).join(","));
      downloadCSV("template_sampel_air.csv", [cols.join(","), ...rows].join("\n"));
    });

    document.getElementById("btn-export-batch").addEventListener("click", () => {
      if (!stateBatch.lastResult || !stateBatch.lastRawRows) return;
      const headers = [
        "id_baris",
        ...FEATURES.map((f) => f.key),
        ...FEATURES.map((f) => `${f.key}_diimputasi`),
        "Prediksi_Potability",
        "Probabilitas_Potable",
      ];
      const lines = [headers.join(",")];
      stateBatch.lastRawRows.forEach((raw, idx) => {
        const imp = stateBatch.lastResult.imputedList[idx];
        const st = stateBatch.lastResult.statusKosongList[idx];
        const rowId = raw.id_baris !== undefined ? raw.id_baris : idx + 1;
        lines.push([
          rowId,
          ...FEATURES.map((f) => imp[f.key]),
          ...FEATURES.map((f) => (st[f.key] ? "True" : "False")),
          stateBatch.lastResult.predictions[idx],
          stateBatch.lastResult.probs[idx],
        ].join(","));
      });
      downloadCSV("hasil_prediksi_kualitas_air.csv", lines.join("\n"));
    });
  }

  // ==========================================================================
  // 5. TAB 3: UJI PENANDA
  // ==========================================================================
  const stateUji = {
    pesertaUrutan: 1,
    sesiAktif: "A",
    selectedCells: { A: new Set(), B: new Set() },
    timerStart: { A: null, B: null },
    timerInterval: null,
    results: {},
    showCorrection: false,
  };

  function getActiveSessionConfig() {
    const peserta1 = stateUji.pesertaUrutan === 1;
    if (stateUji.sesiAktif === "A") {
      return { sesiKey: "A", labelSesi: "Sesi 1 (Set A)", rows: DATA.setUjiA, berpenanda: !peserta1 };
    }
    return { sesiKey: "B", labelSesi: "Sesi 2 (Set B)", rows: DATA.setUjiB, berpenanda: peserta1 };
  }

  function formatDuration(ms) {
    const totalSec = ms / 1000;
    const mins = Math.floor(totalSec / 60);
    const secs = (totalSec % 60).toFixed(1).padStart(4, "0");
    return `${String(mins).padStart(2, "0")}:${secs}`;
  }

  function refreshTimerDisplay() {
    const disp = document.getElementById("uji-timer-display");
    const cfg = getActiveSessionConfig();
    const startMs = stateUji.timerStart[cfg.sesiKey];
    const doneRes = stateUji.results[cfg.sesiKey];

    if (doneRes && doneRes.durasi !== null) {
      disp.textContent = formatDuration(doneRes.durasi * 1000);
      disp.classList.remove("running");
      return;
    }
    if (startMs) {
      disp.textContent = formatDuration(Date.now() - startMs);
      disp.classList.add("running");
    } else {
      disp.textContent = "00:00.0";
      disp.classList.remove("running");
    }
  }

  function renderUjiTable() {
    const cfg = getActiveSessionConfig();
    const selSet = stateUji.selectedCells[cfg.sesiKey];
    const doneRes = stateUji.results[cfg.sesiKey];

    const modeBadge = document.getElementById("uji-mode-badge");
    modeBadge.textContent = `${cfg.labelSesi} · ${cfg.berpenanda ? "Dengan Penanda" : "Tanpa Penanda"}`;
    modeBadge.className = "mode-tag" + (cfg.berpenanda ? " with-marker" : "");

    document.getElementById("uji-selection-count").innerHTML = `Dipilih: <strong>${selSet.size}</strong>`;

    document.getElementById("uji-thead").innerHTML = `
      <tr>
        <th>id_baris</th>
        ${FEATURES.map((f) => `<th class="num">${f.key}</th>`).join("")}
      </tr>`;

    const tbody = document.getElementById("uji-tbody");
    tbody.innerHTML = "";
    cfg.rows.forEach((row) => {
      const tr = document.createElement("tr");
      const idCell = document.createElement("td");
      idCell.innerHTML = `<strong>#${row.id_baris}</strong>`;
      tr.appendChild(idCell);

      FEATURES.forEach((f) => {
        const cellKey = `${row.id_baris}|${f.key}`;
        const isActualMissing = row[f.key] === null;
        const isSelected = selSet.has(cellKey);
        const td = document.createElement("td");

        let cls = "uji-cell";
        if (isActualMissing && cfg.berpenanda) cls += " cell-imputed";
        if (isSelected) cls += " selected";

        if (doneRes && stateUji.showCorrection) {
          if (isActualMissing && isSelected) cls += " rev-tp";
          else if (!isActualMissing && isSelected) cls += " rev-fp";
          else if (isActualMissing && !isSelected) cls += " rev-fn";
        }

        td.className = cls;
        td.textContent = isActualMissing
          ? cfg.berpenanda
            ? `[MED: ${f.median.toFixed(2)}]`
            : f.median.toFixed(2)
          : Number(row[f.key]).toFixed(2);

        td.addEventListener("click", () => {
          if (selSet.has(cellKey)) selSet.delete(cellKey);
          else selSet.add(cellKey);
          renderUjiTable();
        });
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });

    renderUjiScoreAndSummary();
    refreshTimerDisplay();
  }

  function renderUjiScoreAndSummary() {
    const cfg = getActiveSessionConfig();
    const res = stateUji.results[cfg.sesiKey];
    const scorePanel = document.getElementById("uji-score-panel");
    const scoreKpis = document.getElementById("uji-score-kpis");

    if (!res) {
      scorePanel.classList.add("hidden");
    } else {
      scorePanel.classList.remove("hidden");
      scoreKpis.innerHTML = `
        <div class="kpi-card"><span class="kpi-lbl">Waktu</span><strong class="kpi-num">${res.durasi !== null ? `${res.durasi}s` : "—"}</strong></div>
        <div class="kpi-card"><span class="kpi-lbl">Tepat (TP)</span><strong class="kpi-num">${res.tp}/${res.totalTarget}</strong></div>
        <div class="kpi-card ${res.fp > 0 ? "warn" : ""}"><span class="kpi-lbl">Salah (FP)</span><strong class="kpi-num">${res.fp}</strong></div>
        <div class="kpi-card"><span class="kpi-lbl">Terlewat (FN)</span><strong class="kpi-num">${res.fn}</strong></div>
        <div class="kpi-card"><span class="kpi-lbl">Skor F1</span><strong class="kpi-num">${(res.f1 * 100).toFixed(0)}%</strong></div>`;
    }

    const doneKeys = Object.keys(stateUji.results);
    const summaryPanel = document.getElementById("uji-summary-panel");
    const summaryTbody = document.getElementById("uji-summary-tbody");
    const exportBtn = document.getElementById("btn-export-uji");
    const exportHint = document.getElementById("uji-export-hint");
    const nama = document.getElementById("nama-peserta").value.trim();

    if (doneKeys.length === 0) {
      summaryPanel.classList.add("hidden");
    } else {
      summaryPanel.classList.remove("hidden");
      summaryTbody.innerHTML = ["A", "B"]
        .filter((k) => stateUji.results[k])
        .map((k) => {
          const r = stateUji.results[k];
          return `
            <tr>
              <td><strong>${r.labelSesi}</strong></td>
              <td>${r.mode}</td>
              <td class="num">${r.durasi !== null ? `${r.durasi}s` : "—"}</td>
              <td class="num">${r.tp}/${r.totalTarget}</td>
              <td class="num">${r.fp}</td>
              <td class="num"><strong>${(r.f1 * 100).toFixed(0)}%</strong></td>
            </tr>`;
        })
        .join("");

      const readyExport = doneKeys.length === 2 && nama.length > 0;
      exportBtn.disabled = !readyExport;
      exportHint.textContent = readyExport ? "Siap diunduh" : "Lengkapi 2 sesi & nama";
    }
  }

  function setupUjiControls() {
    document.querySelectorAll("[data-peserta]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-peserta]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stateUji.pesertaUrutan = Number(btn.dataset.peserta);
        renderUjiTable();
      });
    });

    document.querySelectorAll("[data-sesi]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-sesi]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        stateUji.sesiAktif = btn.dataset.sesi;
        renderUjiTable();
      });
    });

    document.getElementById("nama-peserta").addEventListener("input", renderUjiScoreAndSummary);

    document.getElementById("btn-start-timer").addEventListener("click", () => {
      const cfg = getActiveSessionConfig();
      stateUji.timerStart[cfg.sesiKey] = Date.now();
      delete stateUji.results[cfg.sesiKey];
      if (!stateUji.timerInterval) stateUji.timerInterval = setInterval(refreshTimerDisplay, 100);
      renderUjiTable();
    });

    document.getElementById("btn-finish-sesi").addEventListener("click", () => {
      const cfg = getActiveSessionConfig();
      const startMs = stateUji.timerStart[cfg.sesiKey];
      const durasi = startMs ? Number(((Date.now() - startMs) / 1000).toFixed(2)) : null;

      const targetSet = new Set();
      cfg.rows.forEach((row) => {
        FEATURES.forEach((f) => {
          if (row[f.key] === null) targetSet.add(`${row.id_baris}|${f.key}`);
        });
      });

      const chosen = stateUji.selectedCells[cfg.sesiKey];
      let tp = 0;
      chosen.forEach((k) => { if (targetSet.has(k)) tp += 1; });
      const fp = chosen.size - tp;
      const fn = targetSet.size - tp;
      const presisi = tp + fp > 0 ? tp / (tp + fp) : 0;
      const recall = targetSet.size > 0 ? tp / targetSet.size : 1;
      const f1 = presisi + recall > 0 ? (2 * presisi * recall) / (presisi + recall) : 0;

      stateUji.results[cfg.sesiKey] = {
        labelSesi: cfg.labelSesi,
        mode: cfg.berpenanda ? "Dengan penanda median" : "Tanpa penanda",
        durasi,
        tp,
        fp,
        fn,
        totalTarget: targetSet.size,
        f1: Number(f1.toFixed(4)),
      };
      renderUjiTable();
    });

    document.getElementById("toggle-kunci-uji").addEventListener("change", (e) => {
      stateUji.showCorrection = e.target.checked;
      renderUjiTable();
    });

    document.getElementById("btn-reset-uji").addEventListener("click", () => {
      stateUji.selectedCells = { A: new Set(), B: new Set() };
      stateUji.timerStart = { A: null, B: null };
      stateUji.results = {};
      stateUji.showCorrection = false;
      document.getElementById("toggle-kunci-uji").checked = false;
      document.getElementById("uji-catatan").value = "";
      renderUjiTable();
    });

    document.getElementById("btn-export-uji").addEventListener("click", () => {
      const nama = document.getElementById("nama-peserta").value.trim();
      if (!nama || Object.keys(stateUji.results).length < 2) return;
      const catatan = document.getElementById("uji-catatan").value.trim().replace(/"/g, '""');
      const waktuCatat = new Date().toISOString().slice(0, 19);
      const headers = [
        "waktu_catat", "peserta", "urutan", "sesi", "mode_tampilan",
        "durasi_detik", "tepat_terdeteksi", "total_kosong", "salah_tandai", "f1", "catatan",
      ];
      const rows = ["A", "B"].map((k) => {
        const r = stateUji.results[k];
        return [
          waktuCatat, `"${nama.replace(/"/g, '""')}"`, `Peserta ${stateUji.pesertaUrutan}`,
          r.labelSesi, r.mode, r.durasi === null ? "" : r.durasi,
          r.tp, r.totalTarget, r.fp, r.f1, `"${catatan}"`,
        ].join(",");
      });
      downloadCSV(`log_uji_${nama.replace(/\s+/g, "_")}.csv`, [headers.join(","), ...rows].join("\n"));
    });
  }

  // ==========================================================================
  // 6. TAB 4: INFO MODEL
  // ==========================================================================
  function renderAboutModelTab() {
    const sorted = [...FEATURES].sort((a, b) => b.importance - a.importance);
    const width = 500;
    const rowH = 29;
    const padL = 165;
    const padR = 54;
    const padT = 6;
    const height = padT + sorted.length * rowH + 6;
    const maxImp = sorted[0].importance;
    const plotW = width - padL - padR;

    const bars = sorted
      .map((f, idx) => {
        const y = padT + idx * rowH;
        const bw = (f.importance / maxImp) * plotW;
        const color = idx < 3 ? "#0d9488" : "#94a3b8";
        return `
          <g>
            <text x="${padL - 10}" y="${y + 18}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">${f.label}</text>
            <rect x="${padL}" y="${y + 6}" width="${bw.toFixed(1)}" height="15" rx="4" fill="${color}" />
            <text x="${(padL + bw + 7).toFixed(1)}" y="${y + 18}" font-size="10.5" font-weight="700" fill="#334155">${(f.importance * 100).toFixed(1)}%</text>
          </g>`;
      })
      .join("");

    document.getElementById("importance-chart").innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" style="width:100%;max-width:${width}px;height:auto;display:block;">${bars}</svg>`;

    document.getElementById("model-comp-tbody").innerHTML = DATA.hasilValidasi
      .map((m) => {
        const isBest = m.Model.includes("Terpilih");
        return `
          <tr class="${isBest ? "row-highlight" : ""}">
            <td>${m.Model}</td>
            <td>${m.Fitur}</td>
            <td class="num">${(m.Akurasi * 100).toFixed(1)}%</td>
            <td class="num"><strong>${(m["Balanced Accuracy"] * 100).toFixed(1)}%</strong></td>
            <td class="num">${(m["F1 Label 1"] * 100).toFixed(1)}%</td>
            <td class="num">${(m["Presisi Label 1"] * 100).toFixed(1)}%</td>
            <td class="num">${(m["Recall Label 1"] * 100).toFixed(1)}%</td>
            <td class="num">${m["ROC AUC"].toFixed(3)}</td>
          </tr>`;
      })
      .join("");
  }

  // ==========================================================================
  // 7. UTILITAS & INIT
  // ==========================================================================
  function downloadCSV(filename, content) {
    const blob = new Blob([content], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function init() {
    renderPresetChips();
    buildInputGrid();
    syncInputsFromState();
    updateSingleAnalysisUI();

    setupBatchControls();
    renderBatchTable();

    setupUjiControls();
    renderUjiTable();

    renderAboutModelTab();
  }

  init();
})();
