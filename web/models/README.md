# Model Artifacts Directory (`web/models/`)

โฟลเดอร์นี้สำหรับวางไฟล์โมเดลที่ได้จากการรัน Google Colab (`colab/train_and_quantize.ipynb` หรือ `colab/train_and_quantize.py`):

- `model_int8.onnx` — โมเดลหลังทำ Dynamic/Static INT8 Quantization สำหรับรันในเบราว์เซอร์
- `model_meta.json` — ข้อมูล metadata ของโมเดล (ชื่อสถาปัตยกรรม, ลำดับ class labels, ขนาด input, ค่า benchmark Accuracy/F1/Size)

ตราบใดที่ยังไม่ได้วางไฟล์ทั้งสอง หน้าเว็บจะแสดงสถานะ **รอไฟล์โมเดล `.onnx`** อย่างชัดเจน และเปิดช่องให้เลือกไฟล์ `.onnx` จากเครื่องเพื่อทดสอบได้ทันทีโดยไม่สร้างผลลัพธ์จำลอง
