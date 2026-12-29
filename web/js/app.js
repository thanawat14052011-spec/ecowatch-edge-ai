import { $, drawSquare, h, icon, notice, toast } from './dom.js';
import { EdgeOnnxRunner } from './onnx-runner.js';
import { CATEGORIES, SPECIES_CATALOG } from './species-config.js';
import {
  buildCSV,
  buildGeoJSON,
  createSightingRecord,
  deleteSighting,
  listSightings,
  saveSighting,
  validateCoordinates,
} from './storage.js';

const STATUS = {
  invasive: { label: CATEGORIES.invasive.label, icon: 'triangle-alert' },
  native: { label: CATEGORIES.native.label, icon: 'circle-check' },
  lookalike: { label: CATEGORIES.lookalike.label, icon: 'info' },
  uncertain: { label: 'ยังระบุชนิดไม่ได้', icon: 'circle-question-mark' },
};

const isPhone = matchMedia('(max-width: 47.99rem)');
// Rounded down, so that 99.6% is not shown as a certain 100%.
const percent = (probability) => `${Math.floor(probability * 100)}%`;

/* ---------- Views ---------- */

const views = [...document.querySelectorAll('[data-view]')];
let currentView = null;

function showView() {
  const name = location.hash.slice(1);
  const next = name ? (views.find((view) => view.dataset.view === name) ?? currentView ?? views[0]) : views[0];
  if (next === currentView) return; // for example the skip link, whose hash is not a view
  const isFirst = currentView === null;
  currentView = next;

  for (const view of views) view.hidden = view !== next;
  for (const link of document.querySelectorAll('.site-nav a')) {
    if (link.hash === `#${next.dataset.view}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  document.title = `${next.querySelector('h1').textContent} · EcoWatch Edge AI`;
  if (!isFirst) {
    scrollTo(0, 0);
    $('main').focus({ preventScroll: true });
  }

  if (next.dataset.view !== 'scan') closeCamera();
  if (next.dataset.view === 'map') showSightings();
}

/* ---------- Model ---------- */

const runner = new EdgeOnnxRunner();
let offlineReady = false;

async function loadModel() {
  $('readyText').textContent = 'กำลังเตรียมโมเดล';
  try {
    if (await runner.loadBundled()) return updateReadyText();
    $('modelNoticeText').textContent =
      'ยังตรวจภาพไม่ได้ เพราะเว็บไซต์นี้ยังไม่ได้ติดตั้งโมเดล ระหว่างนี้ดูจุดสังเกตของแต่ละชนิดได้ที่หน้าชนิดพันธุ์';
  } catch (err) {
    $('modelNoticeText').textContent = `ยังตรวจภาพไม่ได้: ${err.message}`;
  }
  $('modelNotice').hidden = false;
  $('openCameraBtn').disabled = true;
  $('fileInput').disabled = true;
  $('readyText').textContent = '';
}

function updateReadyText() {
  if (!runner.session) return;
  $('readyText').textContent = offlineReady
    ? 'พร้อมตรวจภาพ ใช้ได้แม้ไม่มีอินเทอร์เน็ต'
    : 'พร้อมตรวจภาพ (ยังต้องใช้อินเทอร์เน็ต)';
}

/* ---------- Photo ---------- */

let stream = null;

async function openCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 1280 } },
    });
    if (currentView.dataset.view !== 'scan') return closeCamera(); // left while the permission prompt was open
    $('placeholder').hidden = true;
    $('photo').hidden = true;
    $('video').hidden = false;
    $('idleActions').hidden = true;
    $('cameraActions').hidden = false;
    $('video').srcObject = stream;
    await $('video').play();
  } catch (err) {
    closeCamera();
    toast(
      err.name === 'NotAllowedError'
        ? 'เบราว์เซอร์ยังไม่ได้รับอนุญาตให้ใช้กล้อง เปิดสิทธิ์ในการตั้งค่า หรือเลือกรูปภาพแทน'
        : 'เปิดกล้องไม่ได้ ลองเลือกรูปภาพแทน'
    );
  }
}

function closeCamera() {
  if (!stream) return;
  for (const track of stream.getTracks()) track.stop();
  stream = null;
  $('video').hidden = true;
  $('cameraActions').hidden = true;
  $('idleActions').hidden = false;
  if (prediction) $('photo').hidden = false;
  else $('placeholder').hidden = false;
}

function takePhoto() {
  const video = $('video');
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return; // the camera is still starting
  drawSquare($('photo'), video, video.videoWidth, video.videoHeight);
  closeCamera();
  classify();
}

async function choosePhoto(event) {
  const [file] = event.target.files;
  event.target.value = ''; // so choosing the same file again still counts as a change
  if (!file) return;
  try {
    const image = await createImageBitmap(file);
    drawSquare($('photo'), image, image.width, image.height);
    image.close();
  } catch {
    toast('เปิดไฟล์นี้ไม่ได้ ใช้ภาพ JPG หรือ PNG');
    return;
  }
  classify();
}

/* ---------- Result ---------- */

let prediction = null;

async function classify() {
  prediction = null;
  $('placeholder').hidden = true;
  $('photo').hidden = false;
  $('saveForm').hidden = true;
  $('result').replaceChildren(h('p', null, 'กำลังวิเคราะห์ภาพ'));

  await modelLoaded;
  if (!runner.session) {
    $('result').replaceChildren();
    return;
  }
  try {
    prediction = await runner.predict($('photo'));
  } catch (err) {
    $('result').replaceChildren(
      notice('uncertain', 'triangle-alert', 'วิเคราะห์ภาพไม่สำเร็จ ลองใหม่อีกครั้ง', h('div', null, err.message))
    );
    return;
  }
  $('result').replaceChildren(...describeResult(prediction));
  $('saveError').textContent = '';
  $('saveForm').hidden = false;
  if (isPhone.matches) $('result').scrollIntoView();
}

function describeResult({ top, topK, status, isConfident, threshold }) {
  const verdict = h(
    'div',
    { class: `notice verdict is-${status}` },
    icon(STATUS[status].icon),
    h('span', null, STATUS[status].label),
    h('span', { class: 'confidence num' }, `ความมั่นใจ ${percent(top.probability)}`)
  );
  const ranking = (title, items) => [
    h('h3', { class: 'ranking-title' }, title),
    h(
      'ul',
      { class: 'ranking' },
      items.map((s) => h('li', null, s.nameTh, h('span', { class: 'num' }, percent(s.probability))))
    ),
  ];

  if (!isConfident) {
    return [
      verdict,
      h(
        'p',
        { class: 'result-text' },
        `ความมั่นใจต่ำกว่าเกณฑ์ ${percent(threshold)} ลองถ่ายใหม่ให้เห็นทั้งตัวหรือทั้งใบ อยู่กลางกรอบ และมีแสงพอ ` +
          'ถ้ายังได้ผลเดิม อาจเป็นชนิดที่ระบบไม่รู้จัก'
      ),
      ...ranking('ชนิดที่ใกล้เคียงที่สุด', topK),
    ];
  }

  const others = topK.slice(1).filter((s) => s.probability >= 0.01);
  return [
    verdict,
    h('h2', { class: 'result-name' }, top.nameTh),
    h('p', null, `${top.nameEn} · `, h('span', { class: 'sci' }, top.scientificName)),
    h('p', { class: 'result-text' }, top.impactTh),
    h('p', { class: 'result-text' }, h('strong', null, 'ข้อแนะนำ '), top.actionTh),
    h(
      'div',
      { class: 'check' },
      h('h3', null, status === 'invasive' ? 'ตรวจซ้ำด้วยตาก่อนแจ้งหรือกำจัด' : `จุดสังเกตของ${top.nameTh}`),
      speciesImage(top),
      h('ul', { class: 'marks' }, top.marks.map((mark) => h('li', null, mark)))
    ),
    top.report &&
      h(
        'div',
        { class: 'report' },
        h('h3', null, `แจ้งพบ${top.nameTh}`),
        h(
          'div',
          { class: 'actions' },
          h('a', { class: 'btn btn-secondary btn-small', href: `tel:${top.report.phone.replaceAll('-', '')}` }, icon('phone'), top.report.phone),
          h('a', { class: 'btn btn-secondary btn-small', href: top.report.url }, icon('external-link'), top.report.label)
        )
      ),
    ...(others.length > 0 ? ranking('ความเป็นไปได้อื่น', others) : []),
  ].filter(Boolean);
}

/* ---------- Saving ---------- */

function useCurrentPosition() {
  const button = $('gpsBtn');
  const label = button.lastChild;
  const idleText = label.textContent;
  const done = () => {
    button.disabled = false;
    label.textContent = idleText;
  };
  button.disabled = true;
  label.textContent = ' กำลังหาตำแหน่ง';
  navigator.geolocation.getCurrentPosition(
    ({ coords }) => {
      done();
      $('latInput').value = coords.latitude.toFixed(6);
      $('lngInput').value = coords.longitude.toFixed(6);
      $('saveError').textContent = '';
      toast(`ได้ตำแหน่งแล้ว คลาดเคลื่อนราว ${Math.round(coords.accuracy)} เมตร`);
    },
    (err) => {
      done();
      $('saveError').textContent =
        err.code === err.PERMISSION_DENIED
          ? 'เบราว์เซอร์ยังไม่ได้รับอนุญาตให้ใช้ตำแหน่ง เปิดสิทธิ์ในการตั้งค่า หรือกรอกพิกัดเอง'
          : 'หาตำแหน่งไม่ได้ ลองอีกครั้งในที่โล่ง หรือกรอกพิกัดเอง';
    },
    // Without mobile data a phone can need most of a minute to find itself by satellite.
    { enableHighAccuracy: true, timeout: 60000 }
  );
}

async function save(event) {
  event.preventDefault();
  const lat = $('latInput').value;
  const lng = $('lngInput').value;
  if (!validateCoordinates(lat, lng)) {
    $('saveError').textContent = 'กรอกละติจูดและลองจิจูดให้ถูกต้อง หรือกด “ใช้ตำแหน่งปัจจุบัน”';
    return;
  }
  const { top, status, latencyMs, executionProvider } = prediction;
  try {
    await saveSighting(
      createSightingRecord({
        speciesId: top.id,
        nameTh: top.nameTh,
        nameEn: top.nameEn,
        scientificName: top.scientificName,
        status,
        confidence: top.probability,
        lat,
        lng,
        latencyMs,
        executionProvider,
        note: $('noteInput').value,
      })
    );
  } catch (err) {
    $('saveError').textContent = `บันทึกไม่สำเร็จ: ${err.message}`;
    return;
  }
  navigator.storage?.persist?.(); // asks the browser not to clear the records when space runs low
  $('saveForm').reset(); // or the next sighting would be saved at this place too
  $('saveForm').hidden = true;
  toast('บันทึกแล้ว', { label: 'ดูจุดที่พบ', run: () => (location.hash = 'map') });
}

/* ---------- Sightings ---------- */

let map = null;
let markers = null;

function openMap() {
  const { L } = globalThis;
  if (!L) {
    $('mapCanvas').hidden = true;
    $('mapNote').textContent = 'เปิดแผนที่ไม่ได้ เพราะยังไม่เคยโหลดขณะมีอินเทอร์เน็ต รายการด้านล่างยังใช้ได้ตามปกติ';
    return;
  }
  map = L.map('mapCanvas').setView([13.75, 100.5], 6);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19,
    crossOrigin: true, // lets the service worker see that a tile arrived intact and keep it for offline use
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
  }).addTo(map);
  markers = L.featureGroup().addTo(map);
}

const describeSighting = (item) => {
  const title =
    item.status === 'uncertain' ? `${STATUS.uncertain.label} (ใกล้เคียง ${item.nameTh})` : item.nameTh;
  const when = new Date(item.createdAt).toLocaleString('th-TH', { dateStyle: 'medium', timeStyle: 'short' });
  return h(
    'div',
    null,
    h('strong', null, title),
    item.status !== 'uncertain' && h('span', { class: `tag is-${item.status}` }, STATUS[item.status].label),
    h('div', { class: 'detail num' }, `${when} · ${item.lat}, ${item.lng} · ความมั่นใจ ${percent(item.confidence)}`),
    item.note && h('div', { class: 'detail' }, item.note)
  );
};

async function showSightings() {
  const items = await listSightings();
  $('sightingCount').textContent = `ทั้งหมด ${items.length} จุด`;
  $('exportActions').hidden = items.length === 0;
  $('sightingList').replaceChildren(
    ...items.map((item) =>
      h(
        'li',
        null,
        describeSighting(item),
        h(
          'button',
          { class: 'btn btn-secondary btn-small', type: 'button', 'aria-label': `ลบ ${item.nameTh}`, onclick: () => remove(item) },
          'ลบ'
        )
      )
    )
  );
  if (items.length === 0) {
    $('sightingList').append(
      h('li', null, h('p', null, 'ยังไม่มีจุดที่บันทึก เริ่มจาก ', h('a', { href: '#scan' }, 'ตรวจภาพ'), ' แล้วกดบันทึกใต้ผลที่ได้'))
    );
  }

  if (!map) openMap();
  if (!map) return;
  markers.clearLayers();
  for (const item of items) {
    globalThis.L.circleMarker([item.lat, item.lng], { radius: 10, className: `marker is-${item.status}` })
      .bindPopup(describeSighting(item))
      .addTo(markers);
  }
  if (items.length > 0) map.fitBounds(markers.getBounds(), { padding: [30, 30], maxZoom: 14 });
}

async function remove(item) {
  await deleteSighting(item.id);
  await showSightings();
  toast(`ลบ ${item.nameTh} แล้ว`, {
    label: 'เลิกทำ',
    run: async () => {
      await saveSighting(item);
      await showSightings();
    },
  });
}

function download(filename, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  h('a', { href: url, download: filename }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

/* ---------- Species ---------- */

const LICENSE_URL = {
  'CC BY': 'https://creativecommons.org/licenses/by/4.0/',
  CC0: 'https://creativecommons.org/publicdomain/zero/1.0/',
};

const speciesImage = (s) =>
  h('img', { src: `./img/species/${s.id}.jpg`, alt: `ตัวอย่าง${s.nameTh}`, width: 640, height: 480, loading: 'lazy' });

function renderSpecies() {
  $('speciesThumbs').append(
    ...SPECIES_CATALOG.map((s) => h('li', null, h('a', { href: '#species' }, speciesImage(s), s.nameTh)))
  );

  $('speciesGuide').append(
    ...Object.entries(CATEGORIES).map(([category, { heading }]) =>
      h(
        'div',
        { class: 'species-group' },
        h('h2', null, heading),
        SPECIES_CATALOG.filter((s) => s.category === category).map((s) =>
          h(
            'article',
            { class: 'species' },
            h(
              'figure',
              null,
              speciesImage(s),
              h(
                'figcaption',
                null,
                'ภาพ: ',
                h('a', { href: `https://www.inaturalist.org/observations/${s.photo.observation}` }, s.photo.credit ?? 'iNaturalist'),
                ' (',
                h('a', { href: LICENSE_URL[s.photo.license] }, s.photo.license),
                ')'
              )
            ),
            h(
              'div',
              null,
              h('h3', null, s.nameTh),
              h('p', null, `${s.nameEn} · `, h('span', { class: 'sci' }, s.scientificName)),
              h('ul', { class: 'marks' }, s.marks.map((mark) => h('li', null, mark))),
              h('p', null, `${s.impactTh} ${s.actionTh}`)
            )
          )
        )
      )
    )
  );
}

/* ---------- Installing and updating ---------- */

async function registerServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  navigator.serviceWorker.ready.then(() => {
    offlineReady = true;
    updateReadyText();
  });

  const registration = await navigator.serviceWorker.register('./sw.js');
  const offerUpdate = (worker) =>
    toast('มีเวอร์ชันใหม่', {
      label: 'โหลดใหม่',
      sticky: true,
      run: () => {
        if (worker.state === 'activated') return location.reload(); // already accepted in another tab
        navigator.serviceWorker.addEventListener('controllerchange', () => location.reload());
        worker.postMessage('activate');
      },
    });

  if (registration.waiting) offerUpdate(registration.waiting);
  registration.addEventListener('updatefound', () => {
    const worker = registration.installing;
    worker.addEventListener('statechange', () => {
      if (worker.state === 'installed' && registration.active) offerUpdate(worker);
    });
  });
}

function offerInstall(event) {
  event.preventDefault();
  $('installBtn').hidden = false;
  $('installBtn').onclick = () => {
    $('installBtn').hidden = true;
    event.prompt();
  };
}

/* ---------- Start ---------- */

$('openCameraBtn').addEventListener('click', openCamera);
$('closeCameraBtn').addEventListener('click', closeCamera);
$('shutterBtn').addEventListener('click', takePhoto);
$('fileInput').addEventListener('change', choosePhoto);
$('gpsBtn').addEventListener('click', useCurrentPosition);
$('saveForm').addEventListener('submit', save);
$('exportCsvBtn').addEventListener('click', async () =>
  download('ecowatch_sightings.csv', buildCSV(await listSightings()), 'text/csv')
);
$('exportGeoJsonBtn').addEventListener('click', async () =>
  download('ecowatch_sightings.geojson', JSON.stringify(buildGeoJSON(await listSightings()), null, 2), 'application/geo+json')
);
addEventListener('hashchange', showView);
addEventListener('beforeinstallprompt', offerInstall);

renderSpecies();
showView();
const modelLoaded = loadModel();
registerServiceWorker();
