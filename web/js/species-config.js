export const DEFAULT_CONFIDENCE_THRESHOLD = 0.65;
export const MODEL_INPUT_SIZE = 224;
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

/**
 * invasive  : the species this project looks for
 * native    : native plants that grow in the same water
 * lookalike : easily mistaken for a target. NOT native: both are on ONEP's alien species
 *             register too, so never label them "native" or "safe".
 */
export const CATEGORIES = {
  invasive: { label: 'ชนิดพันธุ์ต่างถิ่นรุกราน', heading: 'ชนิดพันธุ์ต่างถิ่นรุกรานที่เฝ้าระวัง' },
  native: { label: 'ชนิดพันธุ์พื้นถิ่น', heading: 'พืชน้ำพื้นถิ่น' },
  lookalike: { label: 'ไม่ใช่ชนิดที่เฝ้าระวัง', heading: 'ชนิดที่มักสับสนกับชนิดที่เฝ้าระวัง' },
};

/**
 * The order is the model's output order and must match SPECIES_SPECS in
 * colab/train_and_quantize.py (tests/core.test.mjs compares the two files).
 * Taxon IDs checked against api.inaturalist.org/v1/taxa on 2026-12-29.
 */
export const SPECIES_CATALOG = [
  {
    id: 'blackchin_tilapia',
    taxonId: 230431,
    category: 'invasive',
    nameTh: 'ปลาหมอคางดำ',
    nameEn: 'Blackchin tilapia',
    scientificName: 'Sarotherodon melanotheron',
    marks: ['ใต้คางและแผ่นปิดเหงือกมีสีดำ เห็นชัดในปลาโตเต็มวัย', 'หางเว้าเล็กน้อย ไม่มีลาย (หางปลานิลมีลายขวาง)'],
    impactTh: 'กินลูกสัตว์น้ำและแพร่พันธุ์เร็ว จนเบียดบังสัตว์น้ำพื้นถิ่นทั้งในน้ำกร่อยและน้ำจืด',
    actionTh: 'อย่าปล่อยกลับลงน้ำ และแจ้งสำนักงานประมงจังหวัดหรือกรมประมง',
    report: {
      phone: '0-2562-0600',
      url: 'https://www4.fisheries.go.th/dof/news_local/71/304687',
      label: 'แบบแจ้งพบปลาหมอคางดำ ของกรมประมง',
    },
    photo: { credit: 'Utain Pummarin', license: 'CC BY', observation: 402070303 },
  },
  {
    id: 'water_hyacinth',
    taxonId: 962637,
    category: 'invasive',
    nameTh: 'ผักตบชวา',
    nameEn: 'Water hyacinth',
    scientificName: 'Pontederia crassipes',
    marks: ['ลอยน้ำ ก้านใบพองกลมและข้างในเป็นฟองน้ำ', 'ดอกเป็นช่อสีม่วง กลีบบนมีแต้มเหลือง'],
    impactTh: 'ปกคลุมผิวน้ำ ขวางทางระบายน้ำ และทำให้ออกซิเจนในน้ำลดลง',
    actionTh: 'บันทึกจุดที่พบหนาแน่นเพื่อประสานท้องถิ่นเก็บขึ้น นำไปทำปุ๋ยหมักหรืองานจักสานได้',
    photo: { credit: 'Guy Babineau', license: 'CC BY', observation: 142088740 },
  },
  {
    // iNaturalist's "complex" groups P. canaliculata with P. maculata and close relatives.
    // Both occur in Thailand and a photo is not enough to separate them.
    id: 'golden_apple_snail',
    taxonId: 1663458,
    category: 'invasive',
    nameTh: 'หอยเชอรี่',
    nameEn: 'Golden apple snail',
    scientificName: 'Pomacea canaliculata complex',
    marks: ['คล้ายหอยโข่ง แต่เปลือกบางและสีอ่อนกว่า', 'ไข่เป็นกลุ่มสีชมพู เกาะอยู่เหนือระดับน้ำ'],
    impactTh: 'กัดกินต้นกล้าข้าวและพืชน้ำ วางไข่ได้ตลอดปี',
    actionTh: 'เก็บตัวหอยและทำลายกลุ่มไข่ตามริมตลิ่ง หลีกเลี่ยงการใช้สารเคมีในแหล่งน้ำ',
    photo: { credit: null, license: 'CC0', observation: 144437572 },
  },
  {
    id: 'giant_sensitive_plant',
    taxonId: 47445,
    category: 'invasive',
    nameTh: 'ไมยราบยักษ์',
    nameEn: 'Giant sensitive plant',
    scientificName: 'Mimosa pigra',
    marks: ['ไม้พุ่มสูง 2–4 เมตร มีหนามทั้งต้น', 'แต่ละใบมีใบประกอบย่อย 7–15 คู่ (ไมยราบมีเพียง 2 คู่)'],
    impactTh: 'ขึ้นหนาแน่นตามพื้นที่ชุ่มน้ำและริมคลอง แย่งแสงพืชอื่น และหนามกีดขวางทางเข้าออก',
    actionTh: 'บันทึกแนวที่ลุกลาม เพื่อวางแผนตัดก่อนติดฝักและแพร่เมล็ด',
    photo: { credit: 'Donald McAninch', license: 'CC BY', observation: 215706281 },
  },
  {
    id: 'sacred_lotus',
    taxonId: 82814,
    category: 'native',
    nameTh: 'บัวหลวง',
    nameEn: 'Sacred lotus',
    scientificName: 'Nelumbo nucifera',
    marks: ['ใบกลมใหญ่ชูพ้นน้ำ ผิวใบมีนวล', 'ดอกเดี่ยวสีชมพูหรือขาว กลางดอกเป็นฝักรูปกรวย'],
    impactTh: 'พืชน้ำพื้นถิ่น เป็นที่อาศัยของสัตว์น้ำ',
    actionTh: 'ไม่ต้องแจ้งหรือกำจัด',
    photo: { credit: 'Sindhu Haridas', license: 'CC BY', observation: 142896870 },
  },
  {
    id: 'water_spinach',
    taxonId: 164077,
    category: 'native',
    nameTh: 'ผักบุ้งน้ำ',
    nameEn: 'Water spinach',
    scientificName: 'Ipomoea aquatica',
    marks: ['ลำต้นกลวง มีรากตามข้อ', 'ดอกรูปแตรสีขาว ชมพู หรือม่วงอ่อน โคนด้านในสีเข้ม'],
    impactTh: 'พืชน้ำพื้นถิ่น ใช้เป็นอาหาร',
    actionTh: 'ไม่ต้องแจ้งหรือกำจัด',
    photo: { credit: 'chiuluan', license: 'CC BY', observation: 74829523 },
  },
  {
    id: 'nile_tilapia',
    taxonId: 121324,
    category: 'lookalike',
    nameTh: 'ปลานิล',
    nameEn: 'Nile tilapia',
    scientificName: 'Oreochromis niloticus',
    marks: ['หางมน มีลายเส้นสีดำพาดขวาง', 'ใต้คางไม่ดำ แก้มกับลำตัวสีใกล้เคียงกัน'],
    impactTh: 'ปลาต่างถิ่นที่เลี้ยงเป็นปลาเศรษฐกิจ หน้าตาคล้ายปลาหมอคางดำ',
    // Never just "no need to report": the model still takes some blackchin tilapia for this fish.
    actionTh:
      'ดูใต้คางและหางก่อนเสมอ เพราะระบบยังสับสนสองชนิดนี้ได้ ถ้าใต้คางดำหรือหางไม่มีลาย ' +
      'ให้แจ้งกรมประมง 0-2562-0600 ว่าอาจเป็นปลาหมอคางดำ ถ้าเป็นปลานิล ไม่ควรปล่อยลงแหล่งน้ำธรรมชาติ',
    photo: { credit: 'renjus box', license: 'CC BY', observation: 275444446 },
  },
  {
    id: 'sensitive_plant',
    taxonId: 51921,
    category: 'lookalike',
    nameTh: 'ไมยราบ',
    nameEn: 'Sensitive plant',
    scientificName: 'Mimosa pudica',
    marks: ['ต้นเตี้ยเลื้อยไปตามพื้น ยาวไม่เกินราว 1 เมตร', 'แต่ละใบมีใบประกอบย่อย 2 คู่ เรียงคล้ายฝ่ามือ แตะแล้วหุบ'],
    impactTh: 'วัชพืชต่างถิ่นที่พบทั่วไปตามที่โล่งและข้างทาง ไม่ใช่ไมยราบยักษ์',
    actionTh: 'ไม่ต้องแจ้งเป็นไมยราบยักษ์',
    photo: { credit: 'Marco Mussita', license: 'CC BY', observation: 7991881 },
  },
];

export function getSpeciesById(id) {
  return SPECIES_CATALOG.find((item) => item.id === id) || null;
}
