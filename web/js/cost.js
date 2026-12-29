/**
 * Cloud vision API vs. on-device model: yearly cost, energy and carbon.
 * Every number is either cited or marked as an assumption, and project.html prints this
 * same list, so the calculator and the report cannot drift apart.
 */
export const COST_INPUTS = {
  cloudUsdPer1k: {
    value: 1.5,
    unit: 'USD ต่อ 1,000 ภาพ',
    label: 'ค่าบริการ Google Cloud Vision (Label Detection) ฟรี 1,000 ภาพแรกของทุกเดือน',
    source: 'Google Cloud, Vision API pricing',
    url: 'https://cloud.google.com/vision/pricing',
  },
  cloudWhPer1k: {
    value: 7,
    unit: 'Wh ต่อ 1,000 ภาพ',
    label: 'พลังงานจำแนกภาพบนเซิร์ฟเวอร์',
    source: 'Luccioni et al. (2024), Power Hungry Processing, ตาราง 2',
    url: 'https://doi.org/10.1145/3630106.3658542',
  },
  networkKwhPerGb: {
    value: 0.08,
    unit: 'kWh ต่อ GB',
    label: 'พลังงานของเครือข่ายมือถือ',
    source: 'GSMA Intelligence (2026), Energy and Towers Efficiency Benchmark',
    url: 'https://media-assets-prod.gsmaintelligence.com/FINAL-Energy-and-Towers-slides.pdf',
  },
  gridKgCo2PerKwh: {
    value: 0.475,
    unit: 'kgCO2e ต่อ kWh',
    label: 'ค่าการปล่อยก๊าซเรือนกระจกของไฟฟ้าไทย ใช้กับข้อมูลปี 2565 เป็นต้นไป',
    source: 'อบก. ประกาศวันที่ 2 พฤศจิกายน 2569',
    url: 'https://thaicarbonlabel.tgo.or.th/admin/uploadfiles/files/ts_1d050f57b7.pdf',
  },
  uploadMb: {
    value: 0.11,
    unit: 'MB ต่อภาพ',
    label: 'ขนาดภาพที่ต้องส่งขึ้นเซิร์ฟเวอร์ (ย่อเหลือ 500 พิกเซล)',
    source: 'ค่าเฉลี่ยที่วัดจากภาพ iNaturalist 48 ภาพ',
  },
  appDownloadMb: {
    value: 8,
    unit: 'MB ต่อคน',
    label: 'ขนาดดาวน์โหลดแอปและโมเดล รวมอัปเดตในหนึ่งปี',
    source: 'วัดการเปิดครั้งแรกได้ 7.4 MB รวมโมเดล 4.3 MB ที่เหลือเผื่อการอัปเดต',
  },
  inferenceMs: {
    value: 200,
    unit: 'มิลลิวินาทีต่อภาพ',
    label: 'เวลาที่มือถือใช้จำแนกหนึ่งภาพ',
    source: 'วัดจากมือถือหนึ่งเครื่องได้ค่ากลาง 169 เผื่อไว้สำหรับเครื่องที่ช้ากว่า เมื่อกดวัดความเร็วด้านบน จะใช้ค่าของเครื่องนี้แทน',
  },
  phoneWatts: {
    value: 5,
    unit: 'W',
    label: 'กำลังไฟของมือถือขณะจำแนกภาพ',
    source: 'สมมติฐานแบบเผื่อสูง',
  },
};

const DEFAULTS = Object.fromEntries(Object.entries(COST_INPUTS).map(([key, input]) => [key, input.value]));

export function compareCloudAndEdge({ monthlyUsers, scansPerUser, ...overrides }) {
  const v = { ...DEFAULTS, ...overrides };
  const scansPerMonth = monthlyUsers * scansPerUser;
  const thousandScansPerYear = (scansPerMonth * 12) / 1000;

  const cloudUsd = (Math.max(0, scansPerMonth - 1000) / 1000) * v.cloudUsdPer1k * 12;

  const uploadGb = thousandScansPerYear * v.uploadMb; // 1,000 photos of x MB are x GB
  const cloudKwh = (thousandScansPerYear * v.cloudWhPer1k) / 1000 + uploadGb * v.networkKwhPerGb;

  // On the device: each user downloads the app, then only the phone itself uses power.
  const downloadKwh = ((monthlyUsers * v.appDownloadMb) / 1000) * v.networkKwhPerGb;
  const phoneKwh = (thousandScansPerYear * v.phoneWatts * v.inferenceMs) / 3.6e6;
  const edgeKwh = downloadKwh + phoneKwh;

  return {
    scansPerMonth,
    cloudUsd,
    edgeUsd: 0,
    cloudKwh,
    edgeKwh,
    // Negative when few scans per user do not make up for the download. Shown as is.
    savedKgCo2: (cloudKwh - edgeKwh) * v.gridKgCo2PerKwh,
  };
}
