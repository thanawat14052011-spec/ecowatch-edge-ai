// Verified iNaturalist taxon IDs (checked 2026-12-29 against api.inaturalist.org/v1/taxa)
export const DEFAULT_CONFIDENCE_THRESHOLD = 0.65;
export const MODEL_INPUT_SIZE = 224;
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

export const SPECIES_CATALOG = [
  {
    id: 'blackchin_tilapia',
    index: 0,
    taxonId: 230431,
    scientificName: 'Sarotherodon melanotheron',
    nameTh: 'ปลาหมอคางดำ',
    nameEn: 'Blackchin Tilapia',
    isInvasive: true,
    riskLevel: 'high',
    impactTh: 'ล่าลูกสัตว์น้ำพื้นถิ่น แพร่พันธุ์เร็วมาก และทำลายระบบนิเวศแหล่งน้ำกร่อย/น้ำจืดของไทย',
    actionTh: 'บันทึกพิกัดและแจ้งกรมประมงหรือสำนักงานประมงจังหวัด ห้ามปล่อยกลับลงแหล่งน้ำธรรมชาติ',
  },
  {
    id: 'water_hyacinth',
    index: 1,
    taxonId: 962637,
    scientificName: 'Pontederia crassipes',
    nameTh: 'ผักตบชวา',
    nameEn: 'Water Hyacinth',
    isInvasive: true,
    riskLevel: 'high',
    impactTh: 'ปกคลุมผิวน้ำ กีดขวางทางระบายน้ำ และลดออกซิเจนละลายน้ำ (DO) จนสัตว์น้ำตาย',
    actionTh: 'ปักหมุดความหนาแน่นเพื่อประสานงานจัดเก็บและนำไปทำปุ๋ยหมักหรือแปรรูปเส้นใย',
  },
  {
    id: 'golden_apple_snail',
    index: 2,
    taxonId: 1663458,
    scientificName: 'Pomacea canaliculata',
    nameTh: 'หอยเชอรี่',
    nameEn: 'Golden Apple Snail',
    isInvasive: true,
    riskLevel: 'high',
    impactTh: 'กัดกินต้นกล้าข้าวและพืชน้ำพื้นถิ่น วางไข่สีชมพูจำนวนมากและขยายพันธุ์รวดเร็ว',
    actionTh: 'บันทึกจุดพบและทำลายกลุ่มไข่สีชมพูตามริมตลิ่ง หลีกเลี่ยงการใช้สารเคมีลงแหล่งน้ำ',
  },
  {
    id: 'giant_sensitive_plant',
    index: 3,
    taxonId: 47445,
    scientificName: 'Mimosa pigra',
    nameTh: 'ไมยราบยักษ์',
    nameEn: 'Giant Sensitive Plant',
    isInvasive: true,
    riskLevel: 'medium',
    impactTh: 'รุกรานพื้นที่ชุ่มน้ำและริมฝั่งคลอง แย่งแสงพืชท้องถิ่น และมีหนามกีดขวางการใช้พื้นที่',
    actionTh: 'ปักหมุดแนวการลุกลามเพื่อวางแผนตัดกำจัดก่อนช่วงออกฝักและแพร่เมล็ด',
  },
  {
    id: 'sacred_lotus',
    index: 4,
    taxonId: 82814,
    scientificName: 'Nelumbo nucifera',
    nameTh: 'บัวหลวง (พืชพื้นถิ่น)',
    nameEn: 'Sacred Lotus (Native Control)',
    isInvasive: false,
    riskLevel: 'none',
    impactTh: 'พืชน้ำพื้นถิ่นที่เป็นประโยชน์ต่อระบบนิเวศ เป็นแหล่งอาศัยของสัตว์น้ำและช่วยบำบัดน้ำ',
    actionTh: 'ไม่ใช่ชนิดพันธุ์รุกราน — ใช้เป็นข้อมูลอ้างอิงความสมบูรณ์ของแหล่งน้ำชุมชน',
  },
  {
    id: 'water_spinach',
    index: 5,
    taxonId: 164077,
    scientificName: 'Ipomoea aquatica',
    nameTh: 'ผักบุ้งน้ำ (พืชพื้นถิ่น)',
    nameEn: 'Water Spinach (Native Control)',
    isInvasive: false,
    riskLevel: 'none',
    impactTh: 'พืชน้ำพื้นถิ่นของไทย ช่วยดูดซับสารอาหารส่วนเกินในน้ำและเป็นอาหารพื้นบ้าน',
    actionTh: 'ไม่ใช่ชนิดพันธุ์รุกราน — ไม่ต้องแจ้งกำจัด',
  },
];

export function getSpeciesById(id) {
  return SPECIES_CATALOG.find((item) => item.id === id) || null;
}
