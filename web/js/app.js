import { EdgeOnnxRunner } from './onnx-runner.js';
import { estimateCloudVsEdge } from './postprocess.js';
import {
  buildCSV,
  buildGeoJSON,
  createSightingRecord,
  deleteSighting,
  listSightings,
  saveSighting,
  validateCoordinates,
} from './storage.js';
import { SPECIES_CATALOG } from './species-config.js';

const runner = new EdgeOnnxRunner();
let mediaStream = null;
let currentSourceMode = null; // 'camera' | 'image'
let lastPrediction = null;
let leafletMap = null;
let markerLayer = null;
let deferredInstallPrompt = null;

const $ = (id) => document.getElementById(id);

function setModelStatus(state, text) {
  const pill = $('modelStatusPill');
  pill.className = `pill pill-${state}`;
  pill.textContent = text;
}

function updateNetworkBadge() {
  const pill = $('networkPill');
  if (navigator.onLine) {
    pill.className = 'pill pill-ok';
    pill.textContent = 'Online (พร้อมแคช)';
  } else {
    pill.className = 'pill pill-warn';
    pill.textContent = 'Offline Mode (ทำงานในเครื่อง)';
  }
}

function renderSpeciesReference() {
  const list = $('speciesRefList');
  list.innerHTML = '';
  for (const s of SPECIES_CATALOG) {
    const li = document.createElement('li');
    li.className = 'species-ref-item';
    li.innerHTML = `
      <div>
        <strong>${s.nameTh}</strong> <span class="muted">(${s.nameEn} · <em>${s.scientificName}</em>)</span>
      </div>
      <span class="badge ${s.isInvasive ? 'badge-danger' : 'badge-safe'}">
        ${s.isInvasive ? 'Invasive' : 'Native Control'}
      </span>
    `;
    list.appendChild(li);
  }
}

function renderBenchmarkPanel() {
  const meta = runner.meta;
  $('bmProvider').textContent = runner.executionProvider.toUpperCase();
  $('bmModelName').textContent = meta ? `${meta.modelName} (${meta.quantization})` : 'ยังไม่โหลดโมเดล';
  $('bmModelSize').textContent =
    runner.modelBytes != null ? `${(runner.modelBytes / (1024 * 1024)).toFixed(2)} MB` : 'not measured';
  $('bmLoadMs').textContent = runner.loadTimeMs != null ? `${runner.loadTimeMs} ms` : 'not measured';
  $('bmInferMs').textContent =
    runner.lastInferenceMs != null ? `${runner.lastInferenceMs} ms` : 'not measured';

  const colabBox = $('colabMetricsBox');
  if (meta?.benchmark) {
    const b = meta.benchmark;
    colabBox.innerHTML = `
      <div class="stat-grid">
        <div class="stat-card"><div class="stat-label">Architecture</div><div class="stat-val">${meta.architecture}</div></div>
        <div class="stat-card"><div class="stat-label">Test Accuracy</div><div class="stat-val">${b.int8Accuracy != null ? (b.int8Accuracy * 100).toFixed(2) + '%' : 'N/A'}</div></div>
        <div class="stat-card"><div class="stat-label">Macro F1</div><div class="stat-val">${b.int8MacroF1 != null ? b.int8MacroF1.toFixed(4) : 'N/A'}</div></div>
        <div class="stat-card"><div class="stat-label">Size Drop (FP32 → INT8)</div><div class="stat-val">${b.fp32SizeMb ?? '?'} → ${b.int8SizeMb ?? '?'} MB</div></div>
      </div>
    `;
  } else {
    colabBox.innerHTML =
      '<p class="muted">ยังไม่มีข้อมูลผลทดสอบจาก Colab (`model_meta.json`) — รันสคริปต์ <code>colab/train_and_quantize.ipynb</code> เพื่อสร้างไฟล์โมเดลและค่า Benchmark จริง</p>';
  }
}

async function initBundledModel() {
  setModelStatus('warn', 'กำลังตรวจสอบโมเดลในเครื่อง...');
  try {
    const res = await runner.tryLoadBundledModel();
    if (res.loaded) {
      setModelStatus('ok', `พร้อมใช้งาน (${res.executionProvider.toUpperCase()} · ${res.loadTimeMs} ms)`);
      $('modelGateNotice').classList.add('hidden');
      $('scanBtn').disabled = currentSourceMode === null;
    } else {
      setModelStatus('warn', 'รอไฟล์โมเดล .onnx');
      $('modelGateNotice').classList.remove('hidden');
      $('modelGateText').textContent = res.message;
      $('scanBtn').disabled = true;
    }
  } catch (err) {
    setModelStatus('err', 'โหลดโมเดลไม่สำเร็จ');
    $('modelGateNotice').classList.remove('hidden');
    $('modelGateText').textContent = err.message;
    $('scanBtn').disabled = true;
  }
  renderBenchmarkPanel();
}

function stopCamera() {
  if (mediaStream) {
    for (const t of mediaStream.getTracks()) t.stop();
    mediaStream = null;
  }
  $('cameraVideo').classList.add('hidden');
  $('stopCamBtn').classList.add('hidden');
}

async function startCamera() {
  stopCamera();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 640 } },
      audio: false,
    });
    const video = $('cameraVideo');
    video.srcObject = mediaStream;
    await video.play();
    video.classList.remove('hidden');
    $('previewImg').classList.add('hidden');
    $('previewPlaceholder').classList.add('hidden');
    $('stopCamBtn').classList.remove('hidden');
    currentSourceMode = 'camera';
    $('scanBtn').disabled = !runner.isReady;
  } catch (err) {
    alertBox('ไม่สามารถเปิดกล้องได้: ' + err.message + ' (ลองอัปโหลดรูปจากเครื่องแทน)');
  }
}

function handleImageUpload(file) {
  if (!file) return;
  stopCamera();
  const img = $('previewImg');
  const url = URL.createObjectURL(file);
  img.onload = () => {
    URL.revokeObjectURL(url);
    img.classList.remove('hidden');
    $('previewPlaceholder').classList.add('hidden');
    currentSourceMode = 'image';
    $('scanBtn').disabled = !runner.isReady;
  };
  img.src = url;
}

function alertBox(msg) {
  const el = $('toastMsg');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(alertBox._timer);
  alertBox._timer = setTimeout(() => el.classList.add('hidden'), 5000);
}

function renderPrediction(pred) {
  lastPrediction = pred;
  const card = $('resultCard');
  card.classList.remove('hidden');

  const statusLabel =
    pred.status === 'invasive'
      ? 'พบชนิดพันธุ์รุกราน (INVASIVE ALERT)'
      : pred.status === 'native'
      ? 'ชนิดพื้นถิ่น / ปลอดภัย (NATIVE)'
      : 'ความมั่นใจต่ำ (UNCERTAIN — แนะนำถ่ายใหม่/ตรวจซ้ำ)';

  const badgeClass =
    pred.status === 'invasive'
      ? 'badge-danger'
      : pred.status === 'native'
      ? 'badge-safe'
      : 'badge-warn';

  $('resultBadge').className = `badge ${badgeClass}`;
  $('resultBadge').textContent = statusLabel;
  $('resultSpecies').textContent = `${pred.top.nameTh} (${pred.top.nameEn})`;
  $('resultSci').textContent = pred.top.scientificName || '';
  $('resultMeta').textContent = `ความมั่นใจ ${(pred.top.probability * 100).toFixed(1)}% · ใช้เวลา ${pred.latencyMs} ms (${pred.executionProvider.toUpperCase()})`;
  $('resultImpact').textContent = pred.isConfident
    ? pred.top.impactTh
    : `ความมั่นใจต่ำกว่าเกณฑ์ ${(pred.threshold * 100).toFixed(0)}% ระบบจึงยังไม่ฟันธงชนิดพันธุ์ กรุณาเข้าใกล้เป้าหมายให้ชัดขึ้นหรือถ่ายในที่แสงเพียงพอ`;
  $('resultAction').textContent = pred.isConfident ? pred.top.actionTh : 'สามารถบันทึกเป็นรายการรอผู้เชี่ยวชาญตรวจสอบได้';

  const bars = $('topKBars');
  bars.innerHTML = '';
  for (const item of pred.topK) {
    const pct = (item.probability * 100).toFixed(1);
    const row = document.createElement('div');
    row.className = 'prob-row';
    row.innerHTML = `
      <div class="prob-head"><span>${item.nameTh}</span><span>${pct}%</span></div>
      <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
    `;
    bars.appendChild(row);
  }
  renderBenchmarkPanel();
}

async function runScan() {
  if (!runner.isReady) {
    alertBox('ยังไม่ได้โหลดไฟล์โมเดล .onnx');
    return;
  }
  const sourceEl = currentSourceMode === 'camera' ? $('cameraVideo') : $('previewImg');
  if (!sourceEl || sourceEl.classList.contains('hidden')) {
    alertBox('กรุณาเปิดกล้องหรือเลือกรูปภาพก่อนสแกน');
    return;
  }
  $('scanBtn').disabled = true;
  $('scanBtn').textContent = 'กำลังวิเคราะห์บนเครื่อง...';
  try {
    const pred = await runner.predictElement(sourceEl);
    renderPrediction(pred);
  } catch (err) {
    alertBox('เกิดข้อผิดพลาดระหว่างรัน AI: ' + err.message);
  } finally {
    $('scanBtn').disabled = false;
    $('scanBtn').textContent = 'สแกนด้วย Edge AI (ในเบราว์เซอร์)';
  }
}

function requestGps() {
  if (!('geolocation' in navigator)) {
    alertBox('เบราว์เซอร์นี้ไม่รองรับ GPS กรุณากรอกพิกัดเอง');
    return;
  }
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      $('latInput').value = pos.coords.latitude.toFixed(6);
      $('lngInput').value = pos.coords.longitude.toFixed(6);
      alertBox(`ดึงพิกัด GPS สำเร็จ (±${Math.round(pos.coords.accuracy)} ม.)`);
    },
    (err) => {
      alertBox('ดึงพิกัดไม่สำเร็จ: ' + err.message + ' (กรอกละติจูด/ลองจิจูดเองได้)');
    },
    { enableHighAccuracy: true, timeout: 10000 }
  );
}

async function saveCurrentSighting() {
  if (!lastPrediction) {
    alertBox('กรุณาสแกนภาพก่อนบันทึกพิกัด');
    return;
  }
  const lat = Number($('latInput').value);
  const lng = Number($('lngInput').value);
  if (!validateCoordinates(lat, lng)) {
    alertBox('พิกัดไม่ถูกต้อง — กดปุ่ม "ดึง GPS" หรือกรอกละติจูด/ลองจิจูดให้ถูกต้อง');
    return;
  }
  const record = createSightingRecord({
    speciesId: lastPrediction.top.id,
    nameTh: lastPrediction.top.nameTh,
    nameEn: lastPrediction.top.nameEn,
    scientificName: lastPrediction.top.scientificName,
    status: lastPrediction.status,
    confidence: lastPrediction.top.probability,
    lat,
    lng,
    latencyMs: lastPrediction.latencyMs,
    executionProvider: lastPrediction.executionProvider,
    note: $('noteInput').value,
  });
  await saveSighting(record);
  $('noteInput').value = '';
  alertBox('บันทึกพิกัดลงฐานข้อมูลออฟไลน์ (IndexedDB) แล้ว');
  await refreshMapAndList();
}

function ensureMap() {
  if (leafletMap || typeof globalThis.L === 'undefined') return;
  leafletMap = globalThis.L.map('mapCanvas').setView([13.7563, 100.5018], 6);
  globalThis.L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    attribution: '&copy; OpenStreetMap contributors',
  }).addTo(leafletMap);
  markerLayer = globalThis.L.layerGroup().addTo(leafletMap);
}

async function refreshMapAndList() {
  const items = await listSightings();
  $('sightingCount').textContent = String(items.length);

  const listEl = $('sightingList');
  listEl.innerHTML = '';
  if (items.length === 0) {
    listEl.innerHTML = '<li class="muted">ยังไม่มีจุดสำรวจที่บันทึกไว้</li>';
  } else {
    for (const item of items) {
      const li = document.createElement('li');
      li.className = 'sighting-item';
      const badgeClass =
        item.status === 'invasive'
          ? 'badge-danger'
          : item.status === 'native'
          ? 'badge-safe'
          : 'badge-warn';
      li.innerHTML = `
        <div>
          <span class="badge ${badgeClass}">${item.status.toUpperCase()}</span>
          <strong>${item.nameTh}</strong> (${(item.confidence * 100).toFixed(1)}%)
          <div class="muted small">${item.lat}, ${item.lng} · ${new Date(item.createdAt).toLocaleString('th-TH')}</div>
          ${item.note ? `<div class="small">${escapeHtml(item.note)}</div>` : ''}
        </div>
        <button class="btn btn-ghost btn-sm" data-del="${item.id}">ลบ</button>
      `;
      listEl.appendChild(li);
    }
    listEl.querySelectorAll('[data-del]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        await deleteSighting(btn.dataset.del);
        await refreshMapAndList();
      });
    });
  }

  ensureMap();
  if (markerLayer && globalThis.L) {
    markerLayer.clearLayers();
    const bounds = [];
    for (const item of items) {
      const color =
        item.status === 'invasive' ? '#ef4444' : item.status === 'native' ? '#10b981' : '#f59e0b';
      const m = globalThis.L.circleMarker([item.lat, item.lng], {
        radius: 8,
        fillColor: color,
        color: '#ffffff',
        weight: 2,
        fillOpacity: 0.9,
      }).bindPopup(
        `<strong>${escapeHtml(item.nameTh)}</strong><br/>${(item.confidence * 100).toFixed(1)}% · ${escapeHtml(item.status)}<br/>${item.lat}, ${item.lng}`
      );
      markerLayer.addLayer(m);
      bounds.push([item.lat, item.lng]);
    }
    if (bounds.length > 0 && leafletMap) {
      leafletMap.fitBounds(bounds, { padding: [30, 30], maxZoom: 14 });
    }
  }
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function updateCostCalculator() {
  const users = Number($('calcUsers').value);
  const scans = Number($('calcScans').value);
  $('calcUsersVal').textContent = users.toLocaleString('en-US');
  $('calcScansVal').textContent = scans.toLocaleString('en-US');

  const res = estimateCloudVsEdge({ monthlyUsers: users, scansPerUser: scans });
  $('calcTotalScans').textContent = res.totalMonthlyScans.toLocaleString('en-US');
  $('calcCloudUsd').textContent = `$${res.cloudMonthlyCostUsd.toLocaleString('en-US')}/เดือน ($${res.cloudAnnualCostUsd.toLocaleString('en-US')}/ปี)`;
  $('calcEdgeUsd').textContent = '$0.00/เดือน (รันบนเครื่องผู้ใช้)';
  $('calcCo2Saved').textContent = `${res.co2SavedKgMonthly} kgCO2e/เดือน`;
}

function setupTabs() {
  const buttons = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');
  buttons.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => b.classList.toggle('active', b === btn));
      panels.forEach((p) => p.classList.toggle('active', p.id === target));
      if (target === 'tab-map') {
        ensureMap();
        setTimeout(() => leafletMap?.invalidateSize(), 150);
        refreshMapAndList();
      }
    });
  });
}

function registerPwa() {
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredInstallPrompt = e;
    $('installPwaBtn').classList.remove('hidden');
  });
  $('installPwaBtn').addEventListener('click', async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    $('installPwaBtn').classList.add('hidden');
  });
}

function wireEvents() {
  window.addEventListener('online', updateNetworkBadge);
  window.addEventListener('offline', updateNetworkBadge);

  $('startCamBtn').addEventListener('click', startCamera);
  $('stopCamBtn').addEventListener('click', stopCamera);
  $('imageInput').addEventListener('change', (e) => handleImageUpload(e.target.files?.[0]));
  $('scanBtn').addEventListener('click', runScan);
  $('gpsBtn').addEventListener('click', requestGps);
  $('saveSightingBtn').addEventListener('click', saveCurrentSighting);

  $('loadLocalModelBtn').addEventListener('click', async () => {
    const onnxFile = $('localOnnxInput').files?.[0];
    const metaFile = $('localMetaInput').files?.[0] || null;
    if (!onnxFile) {
      alertBox('กรุณาเลือกไฟล์ .onnx ก่อน');
      return;
    }
    setModelStatus('warn', 'กำลังโหลดไฟล์โมเดลจากเครื่อง...');
    try {
      const info = await runner.loadFromFile(onnxFile, metaFile);
      setModelStatus('ok', `โหลดสำเร็จ (${info.executionProvider.toUpperCase()} · ${info.loadTimeMs} ms)`);
      $('modelGateNotice').classList.add('hidden');
      $('scanBtn').disabled = currentSourceMode === null;
      renderBenchmarkPanel();
      alertBox(`โหลดโมเดล ${onnxFile.name} เรียบร้อยแล้ว`);
    } catch (err) {
      setModelStatus('err', 'โหลดโมเดลล้มเหลว');
      alertBox(err.message);
    }
  });

  $('exportGeoJsonBtn').addEventListener('click', async () => {
    const items = await listSightings();
    const gj = buildGeoJSON(items);
    downloadBlob('ecowatch_sightings.geojson', JSON.stringify(gj, null, 2), 'application/geo+json');
  });

  $('exportCsvBtn').addEventListener('click', async () => {
    const items = await listSightings();
    downloadBlob('ecowatch_sightings.csv', buildCSV(items), 'text/csv;charset=utf-8');
  });

  $('calcUsers').addEventListener('input', updateCostCalculator);
  $('calcScans').addEventListener('input', updateCostCalculator);
}

async function bootstrap() {
  setupTabs();
  wireEvents();
  registerPwa();
  updateNetworkBadge();
  renderSpeciesReference();
  updateCostCalculator();
  await initBundledModel();
  await refreshMapAndList();
}

bootstrap();
