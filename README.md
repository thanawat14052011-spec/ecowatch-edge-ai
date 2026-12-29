# EcoWatch Edge AI — In-Browser Offline PWA for Thai Invasive Species Monitoring

โครงโปรเจกต์เริ่มต้นสำหรับแข่งขัน **GENIUS Olympiad Thailand 2027 (ThGO-2027)** สาขา **AI**
แนวคิดหลัก: รันโมเดล Computer Vision ที่บีบอัดเป็น **INT8 ONNX** บนเบราว์เซอร์ของผู้ใช้ 100% ผ่าน **ONNX Runtime Web (WebGPU / WebAssembly)** ในรูปแบบ **PWA ออฟไลน์** เพื่อให้ชุมชนและนักเรียนสำรวจ **ชนิดพันธุ์ต่างถิ่นรุกรานของไทย** ได้แม้ไม่มีสัญญาณอินเทอร์เน็ต โดยมีต้นทุนเซิร์ฟเวอร์ AI เท่ากับ **\$0/เดือน**

## ชนิดพันธุ์ในชุดข้อมูลตั้งต้น (6 คลาสจาก iNaturalist)
| Class ID | ชื่อไทย | ชื่อวิทยาศาสตร์ | iNaturalist Taxon ID | บทบาท |
| :--- | :--- | :--- | ---: | :--- |
| `blackchin_tilapia` | ปลาหมอคางดำ | *Sarotherodon melanotheron* | `230431` | Invasive |
| `water_hyacinth` | ผักตบชวา | *Pontederia crassipes* | `962637` | Invasive |
| `golden_apple_snail` | หอยเชอรี่ | *Pomacea canaliculata* | `1663458` | Invasive |
| `giant_sensitive_plant` | ไมยราบยักษ์ | *Mimosa pigra* | `47445` | Invasive |
| `sacred_lotus` | บัวหลวง | *Nelumbo nucifera* | `82814` | Native Control |
| `water_spinach` | ผักบุ้งน้ำ | *Ipomoea aquatica* | `164077` | Native Control |

## วิธีรันเว็บแอปและทดสอบ (ไม่ต้องติดตั้ง npm package เพิ่ม)
```bash
cd projects/ecowatch-edge-ai

# รันชุดทดสอบอัตโนมัติ (preprocess, softmax/gating, GeoJSON/CSV, cost model, HTTP server)
pnpm test

# เปิดเว็บแอปบนเครื่อง (http://127.0.0.1:4173)
pnpm dev
```

## วิธีเทรนโมเดลจริงบน Google Colab (ฟรี)
1. เปิด Google Colab และเลือก **Runtime → Change runtime type → T4 GPU**
2. อัปโหลด `colab/train_and_quantize.ipynb` และ `colab/train_and_quantize.py`
3. รันทุกเซลล์ ระบบจะ:
   - ดาวน์โหลดภาพวิจัย CC-licensed จาก iNaturalist พร้อมสร้างไฟล์ `dataset_manifest.csv`
   - เทรนเทียบ 3 สถาปัตยกรรม (`mobilenetv3_small_100`, `mobilenetv3_large_100`, `efficientnet_b0`)
   - Export โมเดลที่ดีที่สุดเป็น `model_fp32.onnx` และบีบอัดเป็น `model_int8.onnx` (Static QDQ INT8)
   - สร้างตาราง `benchmark_results.csv`, กราฟ `confusion_matrix.png`, และ `model_meta.json`
4. นำ `model_int8.onnx` และ `model_meta.json` มาวางในโฟลเดอร์ `web/models/` (หรือเลือกโหลดไฟล์จากหน้าเว็บตรงๆ เพื่อทดสอบก่อนก็ได้)

## วิธีขึ้นเว็บจริงฟรี (งบ \$0)
อัปโหลดโฟลเดอร์ `web/` ขึ้น **Cloudflare Pages**, **Vercel**, หรือ **GitHub Pages** (ใช้ HTTPS เพื่อให้กล้องมือถือ, GPS, และ PWA Service Worker ทำงานได้ครบ)

## แผนงาน 5 สัปดาห์สู่เดดไลน์ ThGO-2027 (ปิดรับสมัคร 7 ก.พ. 2570)
- **สัปดาห์ที่ 1 (30 ธ.ค. – 5 ม.ค.):** รัน Colab ดาวน์โหลดภาพ iNaturalist + ถ่ายภาพจริงในพื้นที่เพิ่มอย่างน้อยคลาสละ 20–30 ภาพ ตรวจความถูกต้องของฉลาก
- **สัปดาห์ที่ 2 (6 – 12 ม.ค.):** เทรนเทียบ 3 สถาปัตยกรรม + ทำ INT8 Quantization เก็บตาราง Accuracy, Macro-F1, Size (MB), Latency (ms) และ Confusion Matrix + **ครูที่ปรึกษาเปิดบัญชีและสร้างโครงงานหลังเปิดรับสมัคร 11 ม.ค.**
- **สัปดาห์ที่ 3 (13 – 19 ม.ค.):** นำ `model_int8.onnx` + `model_meta.json` ใส่ใน `web/models/` Deploy ขึ้น Vercel/Cloudflare Pages ทดสอบสแกนจริงบนมือถือหลายรุ่น (ทั้ง Online และปิดเน็ต Offline) จดค่าความเร็ว Inference จริง
- **สัปดาห์ที่ 4 (20 – 26 ม.ค.):** ลงพื้นที่สำรวจจุดจริงรอบโรงเรียน/ชุมชน บันทึกพิกัดลงแผนที่ Export GeoJSON/CSV ทำกราฟสรุป + วิเคราะห์ Error Analysis และ Cost Analysis
- **สัปดาห์ที่ 5 (27 ม.ค. – 7 ก.พ.):** เขียนรายงานฉบับย่อ + อัดวิดีโอนำเสนอ 3 นาที (สแกนสดให้เห็น + โชว์โหมดออฟไลน์ + ตาราง Benchmark) + **โอนค่าสมัคร Early Bird 2,500 บาท ภายใน 31 ม.ค.** และกดส่งงานก่อน 7 ก.พ. 2570
