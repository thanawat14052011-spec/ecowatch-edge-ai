const DB_NAME = 'ecowatch_edge_ai_db';
const DB_VERSION = 1;
const STORE_NAME = 'sightings';

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export function validateCoordinates(lat, lng) {
  // Number('') and Number(null) are 0, which would turn "not filled in" into a real place at sea.
  if ([lat, lng].some((v) => v === null || String(v).trim() === '')) return false;
  const nLat = Number(lat);
  const nLng = Number(lng);
  if (!Number.isFinite(nLat) || !Number.isFinite(nLng)) return false;
  return nLat >= -90 && nLat <= 90 && nLng >= -180 && nLng <= 180;
}

export function createSightingRecord({
  speciesId,
  nameTh,
  nameEn,
  scientificName,
  status,
  confidence,
  lat,
  lng,
  latencyMs,
  executionProvider,
  note = '',
}) {
  if (!validateCoordinates(lat, lng)) {
    throw new RangeError('Invalid latitude or longitude');
  }
  const conf = Number(confidence);
  if (!Number.isFinite(conf) || conf < 0 || conf > 1) {
    throw new RangeError('Confidence must be between 0 and 1');
  }

  return {
    id: `obs_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
    createdAt: new Date().toISOString(),
    speciesId: String(speciesId || 'unknown'),
    nameTh: String(nameTh || ''),
    nameEn: String(nameEn || ''),
    scientificName: String(scientificName || ''),
    status: String(status || 'uncertain'),
    confidence: Number(conf.toFixed(4)),
    lat: Number(Number(lat).toFixed(6)),
    lng: Number(Number(lng).toFixed(6)),
    latencyMs: Number.isFinite(Number(latencyMs)) ? Number(Number(latencyMs).toFixed(1)) : null,
    executionProvider: String(executionProvider || 'unknown'),
    note: String(note || '').slice(0, 300),
    synced: false,
  };
}

export async function saveSighting(record) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(record);
    tx.oncomplete = () => resolve(record);
    tx.onerror = () => reject(tx.error);
  });
}

export async function listSightings() {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const req = tx.objectStore(STORE_NAME).getAll();
    req.onsuccess = () => {
      const items = (req.result || []).sort((a, b) =>
        String(b.createdAt).localeCompare(String(a.createdAt))
      );
      resolve(items);
    };
    req.onerror = () => reject(req.error);
  });
}

export async function deleteSighting(id) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve(true);
    tx.onerror = () => reject(tx.error);
  });
}

export function buildGeoJSON(records) {
  const features = [];
  for (const r of records || []) {
    if (!validateCoordinates(r.lat, r.lng)) continue;
    features.push({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: [Number(r.lng), Number(r.lat)],
      },
      properties: {
        id: r.id,
        createdAt: r.createdAt,
        speciesId: r.speciesId,
        nameTh: r.nameTh,
        nameEn: r.nameEn,
        scientificName: r.scientificName,
        status: r.status,
        confidence: r.confidence,
        latencyMs: r.latencyMs,
        executionProvider: r.executionProvider,
        note: r.note,
        synced: Boolean(r.synced),
      },
    });
  }
  return {
    type: 'FeatureCollection',
    generatedAt: new Date().toISOString(),
    features,
  };
}

function escapeCsvCell(value) {
  const s = value === null || value === undefined ? '' : String(value);
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function buildCSV(records) {
  const headers = [
    'id',
    'createdAt',
    'speciesId',
    'nameTh',
    'nameEn',
    'scientificName',
    'status',
    'confidence',
    'lat',
    'lng',
    'latencyMs',
    'executionProvider',
    'note',
    'synced',
  ];
  const lines = [headers.join(',')];
  for (const r of records || []) {
    lines.push(headers.map((h) => escapeCsvCell(r[h])).join(','));
  }
  // Excel only reads Thai text correctly when a CSV file starts with a byte-order mark.
  return '\uFEFF' + lines.join('\n');
}
