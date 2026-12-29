import { COST_INPUTS, compareCloudAndEdge } from './cost.js';
import { $, drawSquare, h, notice } from './dom.js';
import { EdgeOnnxRunner } from './onnx-runner.js';
import { CATEGORIES, getSpeciesById } from './species-config.js';

const runner = new EdgeOnnxRunner();
let measured = {}; // { inferenceMs } once the speed of this device has been measured

const number = (value, digits = 0) =>
  value.toLocaleString('th-TH', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const percent = (share) => `${number(share * 100, 1)}%`;

/* ---------- Model ---------- */

function describeModel({ architecture, quantization, trainedAt, datasetSplit: split, benchmark: b }) {
  const facts = [
    ['โมเดล', `${architecture}, ${quantization}`],
    ['ขนาดไฟล์', `${number(b.int8SizeMb, 2)} MB (ก่อนบีบอัด ${number(b.fp32SizeMb, 2)} MB)`],
    ['ทายถูกในชุดทดสอบ', `${percent(b.int8Accuracy)} (ก่อนบีบอัด ${percent(b.fp32Accuracy)})`],
    ['Macro-F1', `${number(b.int8MacroF1, 3)} (ก่อนบีบอัด ${number(b.fp32MacroF1, 3)})`],
    ['ภาพที่มั่นใจพอจะตอบ', `${percent(b.answeredShare)} ของภาพทดสอบ`],
    ['ทายถูกเมื่อตอบ', b.answeredAccuracy == null ? 'ไม่มีภาพที่มั่นใจพอ' : percent(b.answeredAccuracy)],
    ['จำนวนภาพ', `เทรน ${number(split.train)} เลือกโมเดล ${number(split.val)} ทดสอบ ${number(split.test)}`],
    ['เทรนเมื่อ', new Date(trainedAt).toLocaleDateString('th-TH', { dateStyle: 'long' })],
  ];
  return [
    h('dl', { class: 'facts' }, facts.flatMap(([term, value]) => [h('dt', null, term), h('dd', { class: 'num' }, value)])),
    h(
      'p',
      { class: 'hint' },
      'ภาพของผู้ถ่ายคนเดียวกันอยู่ในชุดเดียวกันเสมอ เพื่อไม่ให้ภาพที่คล้ายกันมากอยู่ทั้งในชุดเทรนและชุดทดสอบ ',
      'ภาพทั้งหมดมาจาก iNaturalist ผลกับภาพที่ถ่ายเองในพื้นที่จึงอาจต่างจากนี้'
    ),
    h('h3', null, 'ผลรายชนิด'),
    h(
      'div',
      { class: 'table-scroll' },
      h(
        'table',
        null,
        h(
          'thead',
          null,
          h(
            'tr',
            null,
            h('th', { scope: 'col' }, 'ชนิด'),
            ['Precision', 'Recall', 'F1', 'ภาพทดสอบ'].map((name) => h('th', { scope: 'col', class: 'num' }, name))
          )
        ),
        h(
          'tbody',
          null,
          Object.entries(b.perClass).map(([id, c]) =>
            h(
              'tr',
              null,
              h('th', { scope: 'row' }, getSpeciesById(id).nameTh),
              [percent(c.precision), percent(c.recall), number(c.f1, 3), number(c.testImages)].map((value) =>
                h('td', { class: 'num' }, value)
              )
            )
          )
        )
      )
    ),
    h(
      'p',
      { class: 'hint' },
      'Precision คือเมื่อระบบตอบว่าเป็นชนิดนั้น ถูกกี่ส่วน ส่วน Recall คือจากภาพของชนิดนั้นทั้งหมด ระบบหาเจอกี่ส่วน'
    ),
  ];
}

async function showModel() {
  try {
    if (!(await runner.loadBundled())) {
      $('modelInfo').replaceChildren(
        notice('uncertain', 'info', 'ยังไม่มีโมเดลบนเว็บไซต์นี้ ผลทดสอบจะแสดงที่นี่หลังนำ model_int8.onnx และ model_meta.json ขึ้นแล้ว')
      );
      return;
    }
    $('modelInfo').replaceChildren(...describeModel(runner.meta));
    $('speedBtn').disabled = false;
  } catch (err) {
    $('modelInfo').replaceChildren(notice('uncertain', 'triangle-alert', `โหลดโมเดลไม่สำเร็จ: ${err.message}`));
  }
}

async function measureSpeed() {
  $('speedBtn').disabled = true;
  $('speedText').textContent = 'กำลังวัด';
  const inferenceMs = await runner.measureSpeed();
  measured = { inferenceMs };
  $('speedText').textContent =
    `${number(inferenceMs, 1)} มิลลิวินาทีต่อภาพ เวลาเตรียมโมเดล ${number(runner.loadTimeMs)} มิลลิวินาที (WebAssembly)`;
  $('speedBtn').disabled = false;
  showCost();
}

/* ---------- Cost ---------- */

function showCost() {
  const result = compareCloudAndEdge({
    monthlyUsers: Math.max(0, $('usersInput').valueAsNumber || 0),
    scansPerUser: Math.max(0, $('scansInput').valueAsNumber || 0),
    ...measured,
  });
  $('cloudUsd').textContent = `${number(result.cloudUsd, 2)} USD`;
  $('edgeUsd').textContent = `${number(result.edgeUsd, 2)} USD`;
  $('cloudKwh').textContent = `${number(result.cloudKwh, 2)} kWh`;
  $('edgeKwh').textContent = `${number(result.edgeKwh, 2)} kWh`;
  $('savedText').textContent =
    result.savedKgCo2 >= 0
      ? `ประมวลผลในเครื่องปล่อยก๊าซเรือนกระจกน้อยกว่าราว ${number(result.savedKgCo2, 2)} kgCO2e ต่อปี`
      : `กรณีนี้ประมวลผลในเครื่องปล่อยมากกว่าราว ${number(-result.savedKgCo2, 2)} kgCO2e ต่อปี เพราะแต่ละคนตรวจภาพน้อยจนไม่คุ้มกับการดาวน์โหลดแอป`;
}

function listCostInputs() {
  $('costInputs').append(
    ...Object.values(COST_INPUTS).map(({ label, value, unit, source, url }) =>
      h(
        'li',
        null,
        h('div', null, `${label} `, h('strong', { class: 'num' }, `${value} ${unit}`)),
        h('div', { class: 'detail' }, 'ที่มา: ', url ? h('a', { href: url }, source) : source)
      )
    )
  );
}

/* ---------- Trying a model file ---------- */

async function tryModel(event) {
  event.preventDefault();
  $('tryResult').replaceChildren(h('p', null, 'กำลังโหลดโมเดล'));
  try {
    const [model, meta, photo] = ['tryModel', 'tryMeta', 'tryPhoto'].map((id) => $(id).files[0]);
    const candidate = new EdgeOnnxRunner();
    await candidate.load(new Uint8Array(await model.arrayBuffer()), JSON.parse(await meta.text()));
    const image = await createImageBitmap(photo);
    const canvas = h('canvas', { width: 640, height: 640 });
    drawSquare(canvas, image, image.width, image.height);
    const result = await candidate.predict(canvas);
    $('tryResult').replaceChildren(
      h(
        'ul',
        { class: 'ranking' },
        result.topK.map((s) =>
          h('li', null, `${s.nameTh} (${CATEGORIES[s.category].label})`, h('span', { class: 'num' }, percent(s.probability)))
        )
      ),
      h('p', { class: 'hint' }, `ใช้เวลา ${number(result.latencyMs, 1)} มิลลิวินาที`)
    );
  } catch (err) {
    $('tryResult').replaceChildren(notice('uncertain', 'triangle-alert', `ทดลองไม่สำเร็จ: ${err.message}`));
  }
}

$('speedBtn').addEventListener('click', measureSpeed);
$('usersInput').addEventListener('input', showCost);
$('scansInput').addEventListener('input', showCost);
$('tryForm').addEventListener('submit', tryModel);

listCostInputs();
showCost();
showModel();
