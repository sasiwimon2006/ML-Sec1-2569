# การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจด้วยโมเดล Decision Tree (ECG Heartbeat Classification)

โปรเจกต์นี้เป็นการศึกษาหลักการทำงานและทดลองสร้างโมเดลการเรียนรู้ของเครื่อง (Machine Learning) ประเภท **Decision Tree** เพื่อจำแนกประเภทความผิดปกติของสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) สำหรับวิเคราะห์พฤติกรรมและคัดกรองภาวะหัวใจเต้นผิดจังหวะ (Arrhythmia) เบื้องต้น

---

## 📌 1. ข้อมูลนำเข้า (Input Data)

ชุดข้อมูลที่ใช้ในการทดลองคือ **ECG Heartbeat Categorization Dataset** จาก Kaggle (อ้างอิงจากฐานข้อมูล *MIT-BIH Arrhythmia Dataset* และ *PTB Diagnostic ECG Database*)

* **แหล่งที่มาของข้อมูล:** [Kaggle - ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
* **ลักษณะของข้อมูล:** สัญญาณคลื่นไฟฟ้าหัวใจที่ถูกตัดแบ่งตามจังหวะการเต้น (Segmented) ความถี่สุ่มสัญญาณ (Sampling Frequency) 125Hz
* **มิติของข้อมูล (Dimensions):** ข้อมูลแต่ละแถวมีทั้งหมด **188 คอลัมน์** โดย:
  * **คอลัมน์ที่ 0 – 186 (187 Features):** ค่าแอมพลิจูดของสัญญาณ ECG ในแต่ละช่วงเวลาที่ถูกปรับขนาด (Normalized/Padded) ให้เท่ากัน
  * **คอลัมน์ที่ 187 (Target / Label):** ประเภทของจังหวะการเต้นของหัวใจ แบ่งออกเป็น **5 คลาส** (สำหรับชุดข้อมูล MIT-BIH) ดังนี้:
    * `0` (**N**): จังหวะปกติ (Normal beat)
    * `1` (**S**): หัวใจห้องบนเต้นก่อนจังหวะ (Supraventricular premature beat)
    * `2` (**V**): หัวใจห้องล่างเต้นก่อนจังหวะ (Premature ventricular contraction)
    * `3` (**F**): จังหวะผสมระหว่างปกติและห้องล่างเต้นผิดจังหวะ (Fusion of ventricular and normal beat)
    * `4` (**Q**): จังหวะที่ไม่สามารถระบุได้แน่ชัด / ใส่เครื่องกระตุ้นหัวใจ (Unclassifiable / Paced beat)

#### ตัวอย่างลักษณะคลื่นไฟฟ้าหัวใจและการกระจายตัวของข้อมูล

* **ตัวอย่างสัญญาณคลื่นไฟฟ้าหัวใจ (ECG Sample Waveforms) ในแต่ละคลาส:**
![ECG Sample Waveforms](result_plot/sample_waveforms.png)

* **สัดส่วนจำนวนข้อมูลในแต่ละคลาส (Class Distribution):**
![Class Distribution](result_plot/class_distribution.png)

---

## 🔄 2. ผังงานขั้นตอนการทำงาน (Workflow Flowchart)

```mermaid
graph TD
    A[เริ่มต้น: โหลดชุดข้อมูล ECG CSV<br/>load_data.py] --> B[สำรวจและแสดงกราฟสัญญาณ<br/>plot_data.py]
    B --> C[เตรียมข้อมูลและจัดการความไม่สมดุล<br/>preprocess.py]
    C --> D[สร้างและเทรนโมเดล Decision Tree<br/>decision_tree.py]
    D --> E[ปรับจูนค่า Hyperparameters<br/>fine_tune.py]
    E --> F[ทดสอบและประเมินผลโมเดล<br/>dt_test.py]
    F --> G[บันทึกโมเดล / ตารางผลลัพธ์ / กราฟ<br/>model/, result_csv/, result_plot/]
    G --> H[สิ้นสุดการทำงาน]
```

---

## 🛠️ 3. ขั้นตอนการดำเนินงาน (Methodology)

### 3.1 ขั้นตอนการเตรียมข้อมูล (Data Preprocessing) - `preprocess.py`
1. **การตรวจสอบค่าว่าง (Missing Values):** ตรวจสอบความสมบูรณ์ของข้อมูลทั้ง 188 คอลัมน์
2. **การแยกตัวแปร (Feature & Target Separation):** แยกข้อมูลสัญญาณ 187 จุด (`X`) ออกจากคลาสคำตอบ (`y`)
3. **การจัดการข้อมูลไม่สมดุล (Class Imbalance Handling):** เนื่องจากข้อมูลคลาสปกติ (`0`) มีจำนวนมากกว่าคลาสผิดปกติอื่น ๆ อย่างมาก จึงมีการจัดการสัดส่วนข้อมูล (เช่น การทำ Resampling หรือกำหนด Class Weight) เพื่อให้โมเดลเรียนรู้คลาสส่วนน้อยได้ดีขึ้น

### 3.2 กระบวนการเรียนรู้ (Learning Process) - `decision_tree.py` & `fine_tune.py`
* **หลักการทำงานของ Decision Tree:** สร้างโครงสร้างต้นไม้ตัดสินใจโดยแบ่งกลุ่มข้อมูล (Splitting) ตามค่าความต่างศักย์ไฟฟ้าในแต่ละจุดเวลาของคลื่น ECG โดยใช้เกณฑ์วัดความบริสุทธิ์ของข้อมูล (เช่น **Gini Impurity** หรือ **Entropy**) เพื่อหาจุดแบ่งที่แยกประเภทจังหวะหัวใจได้ชัดเจนที่สุด
* **การปรับจูนโมเดล (Hyperparameter Tuning):** ปรับหาค่าพารามิเตอร์ที่เหมาะสมที่สุดเพื่อลดปัญหา Overfitting เช่น ความลึกสูงสุดของต้นไม้ (`max_depth`), จำนวนตัวอย่างขั้นต่ำในการแบ่งโหนด (`min_samples_split`) และจำนวนตัวอย่างขั้นต่ำที่ใบ (`min_samples_leaf`)

### 3.3 การประเมินผล (Evaluation) - `dt_test.py`
ประเมินประสิทธิภาพของโมเดลกับชุดข้อมูลทดสอบ (Test Set) ด้วยตัวชี้วัดมาตรฐานทางการแพทย์และ Machine Learning ได้แก่:
* **Accuracy:** ความแม่นยำโดยรวมของโมเดล
* **Precision, Recall และ F1-Score:** วัดความสามารถในการตรวจจับจังหวะหัวใจผิดปกติแต่ละคลาสได้อย่างแม่นยำและครบถ้วน
* **Confusion Matrix:** ตารางแสดงผลการทำนายเทียบกับค่าจริงเพื่อวิเคราะห์จุดที่โมเดลยังเกิดความสับสนระหว่างคลาส

---

## 📁 4. โครงสร้างไฟล์ใน Repository

```text
├── model/              # โฟลเดอร์เก็บไฟล์โมเดล Decision Tree ที่เทรนและปรับจูนแล้ว
├── result_csv/         # โฟลเดอร์เก็บไฟล์ตารางผลการทำนายและค่าชี้วัด (Metrics .csv)
├── result_plot/        # โฟลเดอร์เก็บรูปภาพกราฟสัญญาณ ECG และ Confusion Matrix
├── load_data.py        # สคริปต์สำหรับโหลดไฟล์ข้อมูลชุดฝึกสอนและชุดทดสอบ
├── plot_data.py        # สคริปต์สร้างกราฟเปรียบเทียบลักษณะคลื่น ECG ในแต่ละคลาส
├── preprocess.py       # สคริปต์เตรียมข้อมูลและจัดการสัดส่วนคลาส
├── decision_tree.py    # สคริปต์หลักสำหรับสร้างและฝึกสอนโมเดล Decision Tree
├── fine_tune.py        # สคริปต์ค้นหาค่า Hyperparameters ที่ดีที่สุด
├── dt_test.py          # สคริปต์ทดสอบโมเดลและบันทึกผลลัพธ์การประเมิน
├── requirements.txt    # รายชื่อไลบรารี Python ที่จำเป็นต้องใช้งาน
└── README.md           # เอกสารอธิบายภาพรวมและวิธีการใช้งานโปรเจกต์
```

---

## 🚀 5. วิธีการติดตั้งและใช้งาน (Installation & Usage)

### ขั้นตอนที่ 1: ติดตั้งไลบรารีที่จำเป็น
```bash
git clone <URL-ของ-Repository-คุณ>
cd <ชื่อโฟลเดอร์โปรเจกต์>
pip install -r requirements.txt
```

### ขั้นตอนที่ 2: ดาวน์โหลดชุดข้อมูล
ดาวน์โหลดไฟล์ชุดข้อมูล (`mitbih_train.csv` และ `mitbih_test.csv`) จาก [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) และจัดวางไว้ในตำแหน่งที่สคริปต์ `load_data.py` กำหนด

### ขั้นตอนที่ 3: รันสคริปต์ตามลำดับ
```bash
# 1. วิเคราะห์และดูกราฟลักษณะสัญญาณเบื้องต้น
python plot_data.py

# 2. เตรียมข้อมูลก่อนนำเข้าโมเดล
python preprocess.py

# 3. เทรนโมเดล Decision Tree พื้นฐาน
python decision_tree.py

# 4. ปรับจูนค่าพารามิเตอร์ให้เหมาะสม
python fine_tune.py

# 5. ทดสอบประสิทธิภาพและสร้างรายงานผลลัพธ์
python dt_test.py
```

---

## 📊 6. ผลลัพธ์ที่คาดว่าจะได้รับและสรุปผลการทดลอง

### ผลลัพธ์ที่คาดว่าจะได้รับ (Expected Results)
* ได้โมเดล Decision Tree ที่สามารถจำแนกประเภทจังหวะการเต้นของหัวใจจากสัญญาณ ECG ทั้ง 5 คลาสได้อย่างอัตโนมัติ
* สามารถระบุช่วงเวลา (Features) บนกราฟคลื่นไฟฟ้าหัวใจที่มีผลต่อการตัดสินใจแยกแยะความผิดปกติของหัวใจได้

### สรุปผลการทดลอง (Experimental Summary)

#### 1. ภาพรวมประสิทธิภาพของโมเดล (Overall Performance)

| โมเดล (Model) | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Fine-Tuned Decision Tree** | **93.13%** | **0.69** | **0.84** | **0.75** |

#### 2. ผลการประเมินแยกตามประเภทจังหวะการเต้นของหัวใจ (Classification Report)

| คลาส (Class) | Precision | Recall | F1-Score | จำนวนข้อมูลทดสอบ (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **N (Normal)** | 0.98 | 0.94 | 0.96 | 18,118 |
| **S (Supraventricular)** | 0.44 | 0.70 | 0.54 | 556 |
| **V (Ventricular)** | 0.80 | 0.89 | 0.84 | 1,448 |
| **F (Fusion)** | 0.33 | 0.72 | 0.45 | 162 |
| **Q (Unknown)** | 0.90 | 0.96 | 0.93 | 1,608 |
| **Weighted Average** | **0.95** | **0.93** | **0.94** | **21,892** |

#### 3. กราฟและแผนภูมิแสดงผลลัพธ์ (Visualizations)

* **โครงสร้างส่วนบนของต้นไม้ตัดสินใจ (Decision Tree Structure):**
  แสดงเงื่อนไขการแบ่งกลุ่มข้อมูล (Splitting) จากค่าจุดเวลาต่างๆ บนสัญญาณ ECG
![Decision Tree Structure](result_plot/decision_tree_top.png)

* **ตารางความสับสน (Confusion Matrix):**
  แสดงผลการทำนายเทียบกับคลาสจริงของชุดข้อมูลทดสอบทั้ง 21,892 ตัวอย่าง
![Confusion Matrix](result_plot/confusion_matrix.png)


* **ข้อสังเกตจากการทดลอง:** 
  * โมเดลมีความแม่นยำโดยรวมสูงถึง **93.13%** และสามารถจำแนกคลาสหลักอย่าง **N (Normal)** และ **Q (Unknown)** ได้อย่างแม่นยำมาก (F1-Score `0.96` และ `0.93` ตามลำดับ)
  * แม้คลาสส่วนน้อยอย่าง **S (Supraventricular)** และ **F (Fusion)** จะมีค่า Precision ค่อนข้างต่ำเนื่องจากจำนวนข้อมูลฝึกสอนมีน้อยกว่าคลาสปกติมาก แต่โมเดลยังสามารถทำค่า **Recall** ได้ในระดับที่ดี (`0.70` และ `0.72`) ซึ่งช่วยลดความเสี่ยงในการตรวจพลาดในกลุ่มผู้ป่วยที่มีภาวะหัวใจเต้นผิดจังหวะได้

