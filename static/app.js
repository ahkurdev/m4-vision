const state = {
  dataset: { bmw_m4: [], other_cars: [] },
  activeSplit: "bmw_m4",
  datasetLimit: 80,
  history: [],
  historyFilter: "all",
  batch: [], // { name, previewUrl, response }
  activeBatchIdx: -1,
  modalItem: null,
};

function getScoreTier(pct) {
  if (pct <= 50) {
    return { cls: "tier-red", fill: "fill-red", stroke: "#dc2626", text: "#ffffff" };
  }
  if (pct <= 75) {
    return { cls: "tier-yellow", fill: "fill-yellow", stroke: "#eab308", text: "#111315" };
  }
  return { cls: "tier-green", fill: "fill-green", stroke: "#16a34a", text: "#ffffff" };
}

const el = {
  systemSubtitle: document.getElementById("systemSubtitle"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  navDatasetCount: document.getElementById("navDatasetCount"),
  navHistoryCount: document.getElementById("navHistoryCount"),
  statAnalyzed: document.getElementById("statAnalyzed"),
  statBmw: document.getElementById("statBmw"),
  statOther: document.getElementById("statOther"),
  statAvgMs: document.getElementById("statAvgMs"),
  btnResetStats: document.getElementById("btnResetStats"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  stagePreviewWrap: document.getElementById("stagePreviewWrap"),
  previewImage: document.getElementById("previewImage"),
  bboxCanvas: document.getElementById("bboxCanvas"),
  analyzingOverlay: document.getElementById("analyzingOverlay"),
  activeFileName: document.getElementById("activeFileName"),
  activeTimingMeta: document.getElementById("activeTimingMeta"),
  chkAutoSave: document.getElementById("chkAutoSave"),
  btnPickAnother: document.getElementById("btnPickAnother"),
  btnDownloadAnnotated: document.getElementById("btnDownloadAnnotated"),
  batchStrip: document.getElementById("batchStrip"),
  verdictEmpty: document.getElementById("verdictEmpty"),
  verdictContent: document.getElementById("verdictContent"),
  verdictHero: document.getElementById("verdictHero"),
  verdictKicker: document.getElementById("verdictKicker"),
  verdictTitle: document.getElementById("verdictTitle"),
  verdictSubtitle: document.getElementById("verdictSubtitle"),
  verdictConf: document.getElementById("verdictConf"),
  verdictMeter: document.getElementById("verdictMeter"),
  simBmwVal: document.getElementById("simBmwVal"),
  simBmwBar: document.getElementById("simBmwBar"),
  simOtherVal: document.getElementById("simOtherVal"),
  simOtherBar: document.getElementById("simOtherBar"),
  valMargin: document.getElementById("valMargin"),
  valCarCount: document.getElementById("valCarCount"),
  valYoloMs: document.getElementById("valYoloMs"),
  valClipMs: document.getElementById("valClipMs"),
  topMatchesGrid: document.getElementById("topMatchesGrid"),
  matchesBlock: document.getElementById("matchesBlock"),
  otherMatchBlock: document.getElementById("otherMatchBlock"),
  otherMatchText: document.getElementById("otherMatchText"),
  btnTryRandomBmw: document.getElementById("btnTryRandomBmw"),
  btnTryRandomOther: document.getElementById("btnTryRandomOther"),
  dsBmwCount: document.getElementById("dsBmwCount"),
  dsOtherCount: document.getElementById("dsOtherCount"),
  dsLooAcc: document.getElementById("dsLooAcc"),
  dsRecall: document.getElementById("dsRecall"),
  dsReject: document.getElementById("dsReject"),
  btnRebuildIndex: document.getElementById("btnRebuildIndex"),
  datasetUploadInput: document.getElementById("datasetUploadInput"),
  indexFeedback: document.getElementById("indexFeedback"),
  datasetSearch: document.getElementById("datasetSearch"),
  datasetGrid: document.getElementById("datasetGrid"),
  loadMoreWrap: document.getElementById("loadMoreWrap"),
  btnLoadMoreDataset: document.getElementById("btnLoadMoreDataset"),
  historyGrid: document.getElementById("historyGrid"),
  btnRefreshHistory: document.getElementById("btnRefreshHistory"),
  footerIndexInfo: document.getElementById("footerIndexInfo"),
  modalBackdrop: document.getElementById("modalBackdrop"),
  modalTitle: document.getElementById("modalTitle"),
  modalImage: document.getElementById("modalImage"),
  modalCaption: document.getElementById("modalCaption"),
  modalDownload: document.getElementById("modalDownload"),
  modalDelete: document.getElementById("modalDelete"),
  btnCloseModal: document.getElementById("btnCloseModal"),
};

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtTime(iso) {
  try {
    return new Date(iso).toLocaleString("id-ID", {
      hour12: false,
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function switchTab(tabId) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.id === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
    const panel = document.getElementById(btn.getAttribute("aria-controls"));
    if (panel) panel.hidden = !active;
  });
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const sys = data.system;

    el.systemSubtitle.textContent = `${sys.yolo_model} + ${sys.clip_model} | ${sys.clip_provider}`;
    el.navDatasetCount.textContent = sys.bmw_dataset_count;
    el.dsBmwCount.textContent = sys.bmw_dataset_count;
    el.dsOtherCount.textContent = sys.other_dataset_count;

    if (sys.yolo_loaded && sys.clip_loaded && sys.index_ready) {
      el.statusDot.className = "status-dot ok";
      el.statusText.textContent = `Siap (${sys.clip_provider})`;
    } else {
      el.statusDot.className = "status-dot err";
      el.statusText.textContent = sys.index_ready ? "Model belum siap" : "Index belum siap";
    }

    if (sys.index_metrics) {
      renderMetrics(sys.index_metrics);
    }
    renderStats(data.stats);
  } catch (err) {
    el.statusDot.className = "status-dot err";
    el.statusText.textContent = "Server terputus";
    el.systemSubtitle.textContent = err.message;
  }
}

function renderMetrics(m) {
  const loo = Number(m.loo_accuracy_pct).toFixed(1);
  const rec = Number(m.bmw_recall_pct).toFixed(1);
  const rej = Number(m.other_reject_pct).toFixed(1);
  el.dsBmwCount.textContent = m.bmw_count;
  el.dsOtherCount.textContent = m.other_count;
  el.dsLooAcc.textContent = `${loo}%`;
  el.dsRecall.textContent = `${rec}%`;
  el.dsReject.textContent = `${rej}%`;
  el.footerIndexInfo.textContent = `Index aktif: ${m.bmw_count} BMW M4 + ${m.other_count} mobil lain (LOO ${loo}%)`;
}

function renderStats(s) {
  if (!s) return;
  el.statAnalyzed.textContent = s.total_analyzed ?? 0;
  el.statBmw.textContent = s.bmw_m4_hits ?? 0;
  el.statOther.textContent = s.non_bmw_hits ?? 0;
  el.statAvgMs.textContent = s.avg_total_ms > 0 ? `${s.avg_total_ms.toFixed(0)} ms` : "--";
}

async function fetchDataset() {
  try {
    const res = await fetch("/api/dataset");
    if (!res.ok) return;
    state.dataset = await res.json();
    el.navDatasetCount.textContent = state.dataset.bmw_m4.length;
    el.dsBmwCount.textContent = state.dataset.bmw_m4.length;
    el.dsOtherCount.textContent = state.dataset.other_cars.length;
    renderDatasetGrid();
  } catch {
    el.datasetGrid.innerHTML = `<p class="empty-note">Gagal memuat dataset.</p>`;
  }
}

function renderDatasetGrid() {
  const list = state.dataset[state.activeSplit] || [];
  const q = el.datasetSearch.value.trim().toLowerCase();
  const filtered = q
    ? list.filter((it) => it.title.toLowerCase().includes(q) || it.filename.toLowerCase().includes(q))
    : list;

  if (!filtered.length) {
    el.datasetGrid.innerHTML = `<p class="empty-note">Tidak ada foto yang cocok.</p>`;
    el.loadMoreWrap.hidden = true;
    return;
  }

  const visible = filtered.slice(0, state.datasetLimit);
  el.datasetGrid.innerHTML = visible
    .map(
      (it) => `<article class="photo-card">
        <button type="button" class="photo-thumb-btn" data-rel="${esc(it.rel_path)}" aria-label="Uji ${esc(it.title)}">
          <img src="${esc(it.url)}" alt="${esc(it.title)}" loading="lazy" width="320" height="240">
        </button>
        <div class="photo-meta">
          <span class="photo-title" title="${esc(it.title)}">${esc(it.title)}</span>
          <div class="photo-sub">
            <span>${esc(it.filename)}</span>
            <span>Klik untuk uji</span>
          </div>
        </div>
      </article>`
    )
    .join("");

  el.loadMoreWrap.hidden = visible.length >= filtered.length;
  el.btnLoadMoreDataset.textContent = `Muat Lebih Banyak (${visible.length}/${filtered.length})`;

  el.datasetGrid.querySelectorAll("[data-rel]").forEach((btn) => {
    btn.addEventListener("click", () => testDatasetPhoto(btn.dataset.rel));
  });
}

async function fetchHistory() {
  try {
    const res = await fetch("/api/history");
    if (!res.ok) return;
    state.history = await res.json();
    el.navHistoryCount.textContent = state.history.length;
    renderHistoryGrid();
  } catch {
    el.historyGrid.innerHTML = `<p class="empty-note">Gagal memuat riwayat.</p>`;
  }
}

function renderHistoryGrid() {
  const filtered = state.history.filter((it) => {
    if (state.historyFilter === "bmw_m4") return it.is_bmw_m4;
    if (state.historyFilter === "other") return !it.is_bmw_m4;
    return true;
  });

  if (!filtered.length) {
    el.historyGrid.innerHTML = `<p class="empty-note">Belum ada riwayat pada filter ini. Unggah gambar di tab Deteksi untuk memulai.</p>`;
    return;
  }

  el.historyGrid.innerHTML = filtered
    .map((it) => {
      const bmwPct = it.is_bmw_m4 ? it.confidence * 100 : (1 - it.confidence) * 100;
      const tier = getScoreTier(bmwPct);
      return `<article class="photo-card">
        <button type="button" class="photo-thumb-btn" data-hist="${esc(it.filename)}" aria-label="Buka ${esc(it.source_name)}">
          <img src="/captures/${encodeURIComponent(it.filename)}" alt="${esc(it.verdict)} ${esc(it.source_name)}" loading="lazy" width="320" height="240">
        </button>
        <div class="photo-meta">
          <span class="photo-title" title="${esc(it.source_name)}">${esc(it.source_name)}</span>
          <div class="photo-sub">
            <span class="verdict-tag ${tier.cls}">${esc(it.verdict)} ${Math.round(bmwPct)}%</span>
            <span>${esc(fmtTime(it.timestamp))}</span>
          </div>
        </div>
      </article>`;
    })
    .join("");

  el.historyGrid.querySelectorAll("[data-hist]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const found = state.history.find((x) => x.filename === btn.dataset.hist);
      if (found) openModal(found, "history");
    });
  });
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (!files.length) return;

  switchTab("tabDetect");
  el.dropZone.hidden = true;
  el.stagePreviewWrap.hidden = false;
  el.analyzingOverlay.hidden = false;

  const newItems = [];
  for (const file of files) {
    const previewUrl = URL.createObjectURL(file);
    try {
      const saveFlag = el.chkAutoSave.checked ? "true" : "false";
      const res = await fetch(`/api/analyze?save=${saveFlag}&name=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": file.type || "image/jpeg" },
        body: file,
      });
      const data = await res.json();
      if (!res.ok) {
        alert(data.error || "Gagal menganalisis gambar.");
        continue;
      }
      newItems.push({ name: file.name, previewUrl, response: data });
    } catch (err) {
      alert(`Error menganalisis ${file.name}: ${err.message}`);
    }
  }

  el.analyzingOverlay.hidden = true;
  if (!newItems.length) return;

  state.batch = [...newItems, ...state.batch].slice(0, 16);
  showBatchIndex(0);
  renderBatchStrip();
  await fetchStatus();
  await fetchHistory();
}

async function testDatasetPhoto(relPath) {
  switchTab("tabDetect");
  el.dropZone.hidden = true;
  el.stagePreviewWrap.hidden = false;
  el.analyzingOverlay.hidden = false;

  try {
    const saveFlag = el.chkAutoSave.checked ? "true" : "false";
    const res = await fetch("/api/dataset/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rel_path: relPath, save: saveFlag === "true" }),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Gagal menguji foto dataset.");
      return;
    }
    const name = relPath.split("/").pop();
    state.batch = [{ name, previewUrl: data.image_url, response: data }, ...state.batch].slice(0, 16);
    showBatchIndex(0);
    renderBatchStrip();
    await fetchStatus();
    await fetchHistory();
  } finally {
    el.analyzingOverlay.hidden = true;
  }
}

function renderBatchStrip() {
  if (state.batch.length <= 1) {
    el.batchStrip.hidden = true;
    return;
  }
  el.batchStrip.hidden = false;
  el.batchStrip.innerHTML = state.batch
    .map((item, idx) => {
      const r = item.response;
      const bmwPct = r.has_car && r.primary ? r.primary.probability * 100 : 0;
      const dotCls = !r.has_car ? "none" : getScoreTier(bmwPct).cls;
      return `<button type="button" class="batch-thumb${idx === state.activeBatchIdx ? " active" : ""}" data-bidx="${idx}" aria-label="Lihat hasil ${esc(item.name)}">
        <img src="${esc(item.previewUrl)}" alt="${esc(item.name)}" width="92" height="62">
        <span class="batch-dot ${dotCls}" aria-hidden="true"></span>
      </button>`;
    })
    .join("");

  el.batchStrip.querySelectorAll("[data-bidx]").forEach((btn) => {
    btn.addEventListener("click", () => showBatchIndex(parseInt(btn.dataset.bidx, 10)));
  });
}

function showBatchIndex(idx) {
  const item = state.batch[idx];
  if (!item) return;
  state.activeBatchIdx = idx;
  renderBatchStrip();

  const r = item.response;
  el.activeFileName.textContent = item.name;
  el.activeTimingMeta.textContent = `${r.frame_width}x${r.frame_height} | Total ${r.total_ms.toFixed(1)} ms (YOLO ${r.yolo_ms.toFixed(1)} ms, CLIP ${r.clip_ms.toFixed(1)} ms)`;

  el.previewImage.onload = () => drawOverlayBoxes(r);
  el.previewImage.src = item.previewUrl;
  if (el.previewImage.complete) drawOverlayBoxes(r);

  el.btnDownloadAnnotated.disabled = !r.saved_history;
  renderVerdict(r);
}

function drawOverlayBoxes(r) {
  const canvas = el.bboxCanvas;
  const ctx = canvas.getContext("2d");
  canvas.width = r.frame_width;
  canvas.height = r.frame_height;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!r.detections || !r.detections.length) return;

  const lineW = Math.max(3, Math.round(Math.min(canvas.width, canvas.height) / 180));
  const fontSize = Math.max(16, Math.round(canvas.width / 36));
  ctx.font = `700 ${fontSize}px "Segoe UI", system-ui, sans-serif`;
  ctx.textBaseline = "top";

  // Draw non-primary boxes first so the main detection label stays cleanly on top.
  const ordered = [...r.detections].reverse();
  for (const det of ordered) {
    const bmwPct = det.classification.probability * 100;
    const tier = getScoreTier(bmwPct);
    const x = det.bbox.x1;
    const y = det.bbox.y1;
    const w = det.bbox.x2 - det.bbox.x1;
    const h = det.bbox.y2 - det.bbox.y1;

    ctx.strokeStyle = tier.stroke;
    ctx.lineWidth = lineW;
    ctx.strokeRect(x, y, w, h);
  }

  for (const det of ordered) {
    const bmwPct = det.classification.probability * 100;
    const tier = getScoreTier(bmwPct);
    const label = `${det.classification.verdict} ${Math.round(bmwPct)}%`;
    const metrics = ctx.measureText(label);
    const padX = 10;
    const padY = 6;
    const tagH = fontSize + padY * 2;
    const tagW = metrics.width + padX * 2;
    const tagY = Math.max(0, det.bbox.y1 >= tagH ? det.bbox.y1 - tagH : det.bbox.y1);
    const tagX = Math.max(0, Math.min(det.bbox.x1, canvas.width - tagW));

    ctx.fillStyle = tier.stroke;
    ctx.fillRect(tagX, tagY, tagW, tagH);
    ctx.fillStyle = tier.text;
    ctx.fillText(label, tagX + padX, tagY + padY);
  }
}

function renderVerdict(r) {
  el.verdictEmpty.hidden = true;
  el.verdictContent.hidden = false;

  el.verdictHero.className = "verdict-hero";
  if (!r.has_car) {
    el.verdictKicker.textContent = "Hasil Deteksi";
    el.verdictTitle.textContent = "Tidak Ada Mobil";
    el.verdictSubtitle.textContent = "Coba unggah foto mobil yang lebih jelas atau lebih dekat.";
    el.verdictConf.textContent = "0%";
    el.verdictMeter.style.width = "0%";
    el.verdictMeter.className = "meter-fill";
    el.simBmwVal.textContent = "--";
    el.simOtherVal.textContent = "--";
    el.simBmwBar.style.width = "0%";
    el.simOtherBar.style.width = "0%";
    el.valMargin.textContent = "--";
    el.valCarCount.textContent = "0";
    el.valYoloMs.textContent = `${r.yolo_ms.toFixed(1)} ms`;
    el.valClipMs.textContent = `${r.clip_ms.toFixed(1)} ms`;
    el.matchesBlock.hidden = true;
    el.otherMatchBlock.hidden = true;
    return;
  }

  const p = r.primary;
  const bmwPct = Math.round(p.probability * 100);
  const tier = getScoreTier(bmwPct);
  el.verdictHero.classList.add(tier.cls);
  el.verdictMeter.className = `meter-fill ${tier.fill}`;

  if (bmwPct > 75) {
    el.verdictKicker.textContent = "Kecocokan Tinggi (>75%)";
    el.verdictTitle.textContent = "BMW M4 Terdeteksi";
    el.verdictSubtitle.textContent = "Ciri visual sangat cocok dengan referensi BMW M4.";
  } else if (bmwPct > 50) {
    el.verdictKicker.textContent = "Kecocokan Sedang (51-75%)";
    el.verdictTitle.textContent = "Kemungkinan BMW M4";
    el.verdictSubtitle.textContent = "Mobil mirip BMW M4, tetapi sudut/latar cukup berbeda dari mayoritas referensi.";
  } else {
    el.verdictKicker.textContent = "Kecocokan Rendah (<=50%)";
    el.verdictTitle.textContent = "Bukan BMW M4";
    el.verdictSubtitle.textContent = "Mobil lebih mirip kategori mobil pembanding lain.";
  }

  el.verdictConf.textContent = `${bmwPct}%`;
  el.verdictMeter.style.width = `${Math.max(4, bmwPct)}%`;

  const bmwSimPct = (p.bmw_top5_sim * 100).toFixed(1);
  const otherSimPct = (p.other_top5_sim * 100).toFixed(1);
  el.simBmwVal.textContent = `${bmwSimPct}%`;
  el.simOtherVal.textContent = `${otherSimPct}%`;
  el.simBmwBar.style.width = `${Math.min(100, p.bmw_top5_sim * 100)}%`;
  el.simOtherBar.style.width = `${Math.min(100, p.other_top5_sim * 100)}%`;

  const sign = p.margin >= 0 ? "+" : "";
  el.valMargin.textContent = `${sign}${(p.margin * 100).toFixed(2)}%`;
  el.valCarCount.textContent = r.detections.length;
  el.valYoloMs.textContent = `${r.yolo_ms.toFixed(1)} ms`;
  el.valClipMs.textContent = `${r.clip_ms.toFixed(1)} ms`;

  el.matchesBlock.hidden = false;
  el.topMatchesGrid.innerHTML = (p.top_bmw_matches || [])
    .map(
      (m) => `<button type="button" class="match-card" data-ref-url="/dataset-files/${encodeURI(m.rel_path)}" data-ref-title="${esc(m.title)}" data-ref-sim="${m.similarity_pct}">
        <img src="/dataset-files/${encodeURI(m.rel_path)}" alt="${esc(m.title)}" loading="lazy" width="160" height="120">
        <span>${m.similarity_pct.toFixed(1)}% mirip</span>
      </button>`
    )
    .join("");

  el.topMatchesGrid.querySelectorAll("[data-ref-url]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openModal(
        {
          title: `Referensi BMW M4 (${btn.dataset.refSim}% mirip)`,
          url: btn.dataset.refUrl,
          caption: btn.dataset.refTitle,
        },
        "ref"
      );
    });
  });

  if (p.best_other_match) {
    el.otherMatchBlock.hidden = false;
    el.otherMatchText.textContent = `${p.best_other_match.title} (${p.best_other_match.similarity_pct.toFixed(1)}%)`;
  } else {
    el.otherMatchBlock.hidden = true;
  }
}

function openModal(item, kind) {
  state.modalItem = { item, kind };
  if (kind === "history") {
    const url = `/captures/${encodeURIComponent(item.filename)}`;
    el.modalTitle.textContent = `${item.verdict} (${(item.confidence * 100).toFixed(0)}%)`;
    el.modalImage.src = url;
    el.modalDownload.href = url;
    el.modalDownload.download = item.filename;
    el.modalCaption.textContent = `${item.source_name} | ${fmtTime(item.timestamp)} | BMW Sim ${(item.bmw_top5_sim * 100).toFixed(1)}% vs Lain ${(item.other_top5_sim * 100).toFixed(1)}% | ${item.total_ms.toFixed(1)} ms`;
    el.modalDelete.hidden = false;
  } else {
    el.modalTitle.textContent = item.title;
    el.modalImage.src = item.url;
    el.modalDownload.href = item.url;
    el.modalDownload.download = item.url.split("/").pop();
    el.modalCaption.textContent = item.caption;
    el.modalDelete.hidden = true;
  }
  el.modalBackdrop.hidden = false;
  el.btnCloseModal.focus();
}

function closeModal() {
  el.modalBackdrop.hidden = true;
  state.modalItem = null;
}

async function deleteModalHistory() {
  if (!state.modalItem || state.modalItem.kind !== "history") return;
  const fname = state.modalItem.item.filename;
  const res = await fetch(`/api/history/${encodeURIComponent(fname)}`, { method: "DELETE" });
  if (res.ok) {
    closeModal();
    await fetchHistory();
  }
}

function downloadActiveResult() {
  const item = state.batch[state.activeBatchIdx];
  const snap = item?.response?.saved_history;
  if (!snap) return;
  const a = document.createElement("a");
  a.href = `/captures/${encodeURIComponent(snap.filename)}`;
  a.download = snap.filename;
  a.click();
}

async function rebuildIndex() {
  el.btnRebuildIndex.disabled = true;
  el.indexFeedback.textContent = "Membangun ulang index embedding CLIP untuk seluruh dataset...";
  try {
    const res = await fetch("/api/index/rebuild", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      el.indexFeedback.textContent = `Gagal: ${data.error || res.status}`;
      return;
    }
    renderMetrics(data.metrics);
    el.indexFeedback.textContent = `Selesai! Akurasi LOO: ${data.metrics.loo_accuracy_pct}% (${data.metrics.bmw_count} BMW M4, ${data.metrics.other_count} mobil lain).`;
    await fetchStatus();
  } catch (err) {
    el.indexFeedback.textContent = `Error: ${err.message}`;
  } finally {
    el.btnRebuildIndex.disabled = false;
  }
}

async function uploadToDataset(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (!files.length) return;
  const form = new FormData();
  for (const f of files) form.append("files", f);
  el.indexFeedback.textContent = `Mengunggah ${files.length} foto ke dataset BMW M4...`;
  const res = await fetch("/api/dataset/upload", { method: "POST", body: form });
  const data = await res.json();
  if (res.ok) {
    el.indexFeedback.textContent = `${data.count} foto ditambahkan. Klik Bangun Ulang Index agar masuk ke model.`;
    await fetchDataset();
  } else {
    el.indexFeedback.textContent = "Gagal mengunggah foto dataset.";
  }
}

function tryRandom(split) {
  const list = state.dataset[split] || [];
  if (!list.length) return;
  const pick = list[Math.floor(Math.random() * list.length)];
  testDatasetPhoto(pick.rel_path);
}

function bindEvents() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.id));
  });

  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.btnPickAnother.addEventListener("click", () => el.fileInput.click());
  el.fileInput.addEventListener("change", (e) => {
    handleFiles(e.target.files);
    e.target.value = "";
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("drag-over");
    });
  });
  el.dropZone.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));

  // Allow dropping anywhere on preview stage too
  el.stagePreviewWrap.addEventListener("dragover", (e) => e.preventDefault());
  el.stagePreviewWrap.addEventListener("drop", (e) => {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  });

  // Clipboard Ctrl+V paste support
  document.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles = items
      .filter((it) => it.type.startsWith("image/"))
      .map((it) => it.getAsFile())
      .filter(Boolean);
    if (imgFiles.length) handleFiles(imgFiles);
  });

  el.btnDownloadAnnotated.addEventListener("click", downloadActiveResult);
  el.btnResetStats.addEventListener("click", async () => {
    const res = await fetch("/api/stats/reset", { method: "POST" });
    if (res.ok) renderStats(await res.json());
  });
  el.btnTryRandomBmw.addEventListener("click", () => tryRandom("bmw_m4"));
  el.btnTryRandomOther.addEventListener("click", () => tryRandom("other_cars"));

  el.btnRebuildIndex.addEventListener("click", rebuildIndex);
  el.datasetUploadInput.addEventListener("change", (e) => {
    uploadToDataset(e.target.files);
    e.target.value = "";
  });
  el.datasetSearch.addEventListener("input", () => {
    state.datasetLimit = 80;
    renderDatasetGrid();
  });
  el.btnLoadMoreDataset.addEventListener("click", () => {
    state.datasetLimit += 80;
    renderDatasetGrid();
  });
  document.querySelectorAll("[data-split]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-split]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeSplit = btn.dataset.split;
      state.datasetLimit = 80;
      renderDatasetGrid();
    });
  });

  document.querySelectorAll("[data-hist-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hist-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.historyFilter = btn.dataset.histFilter;
      renderHistoryGrid();
    });
  });
  el.btnRefreshHistory.addEventListener("click", fetchHistory);

  el.btnCloseModal.addEventListener("click", closeModal);
  el.modalDelete.addEventListener("click", deleteModalHistory);
  el.modalBackdrop.addEventListener("click", (e) => {
    if (e.target === el.modalBackdrop) closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.modalBackdrop.hidden) closeModal();
  });
}

async function init() {
  bindEvents();
  await Promise.all([fetchStatus(), fetchDataset(), fetchHistory()]);
}

init();
