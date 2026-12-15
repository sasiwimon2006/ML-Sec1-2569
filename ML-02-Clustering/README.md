# ML-02-Clustering: การจัดกลุ่มจังหวะการเต้นของหัวใจ (ECG) ด้วย K-Means

สคริปต์และโมดูล Python สำหรับจัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (**ECG**) จากชุดข้อมูล **PTB Diagnostic ECG Database** (`ptbdb_normal.csv` และ `ptbdb_abnormal.csv`) โดยใช้อัลกอริทึม **K-Means** ทำงานครบวงจรตั้งแต่อ่านข้อมูล ล้างค่าผิดปกติและปรับสเกล ค้นหาจำนวนกลุ่ม (`k`) ที่เหมาะสม ประเมินผลลัพธ์ ไปจนถึงเซฟตาราง (`.csv`) และรูปกราฟ (`.png`)

## เครื่องมือและไลบรารีหลัก (Tech Stack)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## รายละเอียดชุดข้อมูลและการทดลอง (Dataset & Experiment Setup)

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| **แหล่งข้อมูล** | PTB Diagnostic ECG Database (Kaggle ECG Heartbeat Categorization Dataset) |
| **ไฟล์ต้นฉบับ** | `ptbdb_normal.csv` (ป้ายกำกับ `0` = ปกติ) และ `ptbdb_abnormal.csv` (ป้ายกำกับ `1` = ผิดปกติ) วางไว้ที่รากของโปรเจกต์ (`ML-02-Clustering/`) |
| **สัดส่วนข้อมูล** | สัญญาณ ECG ต่อรอบการเต้น `14,552` แถว, `187` ฟีเจอร์ (`X` ขนาด `(14552, 187)`, `y` ขนาด `(14552,)`) |
| **ขั้นเตรียมข้อมูล** | จัดการค่า `NaN` และ `inf` จากนั้นทำ standardization ด้วย `StandardScaler` (ค่าเฉลี่ย `0`, ส่วนเบี่ยงเบนมาตรฐาน `1`) |
| **ตัวแบบจัดกลุ่ม** | K-Means (`init="k-means++"`, `n_init=10`, `random_state=42`) |
| **ค่า `k` ที่ทดสอบ** | โมเดลหลักที่ `k = 2` พร้อมเปรียบเทียบช่วง `k = 2` ถึง `6` |
| **ตัวชี้วัดคุณภาพ** | Inertia (Elbow Method), Silhouette Score และ Davies-Bouldin Index |
| **ไฟล์เอาต์พุต** | `results/k_tuning_results.csv`, `results/clusters_k2.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png` |

## ผังโครงสร้างโฟลเดอร์ (Project Structure)

```text
ML-02-Clustering/
├── k_cluster_run.py      # สคริปต์หลักสำหรับรันทั้งไปป์ไลน์ตั้งแต่ต้นจนจบ
├── load_data.py          # ดึงข้อมูล ECG (ptbdb_normal.csv, ptbdb_abnormal.csv) พร้อม label
├── preprocess.py         # จัดการ NaN/inf และปรับสเกลด้วย StandardScaler
├── k_mean.py             # ฝึกและจัดกลุ่มด้วย K-Means บนข้อมูลที่ปรับสเกลแล้ว
├── evaluation.py         # คำนวณ Silhouette Score และ Davies-Bouldin Index
├── tune_kmean.py         # กวาดค่า k ตั้งแต่ 2–6 และบันทึกเมตริกแต่ละค่า
├── plot_result.py        # วาดและเซฟกราฟผลลัพธ์ไว้ในโฟลเดอร์ figures/
├── requirements.txt      # รายการแพ็กเกจ Python ที่ต้องใช้
├── results/              # โฟลเดอร์เก็บไฟล์ตาราง .csv (k_tuning_results.csv, clusters_k2.csv)
└── figures/              # โฟลเดอร์เก็บไฟล์กราฟ .png (k_tuning.png, pca_clusters_k2.png)
```

## วิธีติดตั้งและรันบน Windows (Installation on Windows)

เปิด PowerShell แล้วเข้าไปที่โฟลเดอร์ `ML-02-Clustering/` จากนั้นทำตามขั้นตอนด้านล่าง:

### 1. สร้าง Virtual Environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งแพ็กเกจจาก `requirements.txt`

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. จัดวางไฟล์ชุดข้อมูล

ดาวน์โหลด **ECG Heartbeat Categorization Dataset (PTB-DB)** จาก Kaggle แล้วนำไฟล์ไปไว้ตามตำแหน่งนี้:

```text
ML-02-Clustering/ptbdb_normal.csv
ML-02-Clustering/ptbdb_abnormal.csv
```

### 4. สั่งรันไปป์ไลน์

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

*(ถ้าเปิดใช้สภาพแวดล้อมเสมือนด้วย `.\.venv\Scripts\Activate.ps1` อยู่แล้ว สามารถพิมพ์ `python k_cluster_run.py` ได้เลย)*

## ผลลัพธ์จากการทดลอง (Experimental Results)

หลังทำความสะอาดและปรับสเกลข้อมูล ECG ด้วย `StandardScaler` แล้วทดลองจัดกลุ่มด้วย **K-Means** พบว่า **`k = 2`** ให้ผลลัพธ์โดดเด่นที่สุด โดยมีรายละเอียดดังนี้:

| ตัวชี้วัด (Metric) | ค่าที่ได้ (`k = 2`) | ข้อสังเกต |
| :--- | :---: | :--- |
| **Silhouette Score** | `0.3009` | โครงสร้างกลุ่มแยกกันปานกลาง และสูงกว่าทุกค่า `k` ในช่วง `2–6` |
| **Davies-Bouldin Index** | `1.5783` | ยิ่งต่ำยิ่งดี — ทำคะแนนได้ดีที่สุดเมื่อเทียบกับช่วง `k` ที่ทดสอบทั้งหมด |
| **Inertia** | `2,078,587.4` | ผลรวมระยะทางยกกำลังสองจากสมาชิกแต่ละจุดไปยัง centroid ของกลุ่มที่ `k = 2` |

สามารถดูตารางเปรียบเทียบทุกค่า `k` และกราฟประกอบได้ที่ `results/k_tuning_results.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png`

## บทสรุปและโจทย์ต่อยอด (Summary & Future Work)

บนข้อมูล PTB-DB ขนาด `14,552` ตัวอย่าง (`187` ฟีเจอร์) การตั้งค่า **`k = 2`** สอดคล้องกับกลุ่มหลัก 2 รูปแบบของข้อมูลและให้ตัวชี้วัดดีกว่าช่วง `k = 3–6`

- **จุดเด่น:** โค้ดแยกหน้าที่เป็นสัดส่วนชัดเจน และรันจบครบทั้งการประมวลผล บันทึก `.csv` และสร้างกราฟ `.png` ในคำสั่งเดียว
- **ข้อจำกัด:** การวัดระยะ Euclidean บนมิติ `187` มิติตรงๆ อาจได้รับผลกระทบจากความคล้ายคลึงกันของรูปคลื่นบางช่วงระหว่างสัญญาณปกติกับผิดปกติ
- **ไอเดียพัฒนาต่อ:**
  - ลดมิติข้อมูลด้วย PCA หรือสกัดฟีเจอร์ด้านเวลา/ความถี่ก่อนเข้าสู่อัลกอริทึมจัดกลุ่ม
  - เทียบผลลัพธ์กับวิธีอื่น เช่น Agglomerative Clustering หรือ Gaussian Mixture Model (GMM)
  - วัดผลเทียบกับป้ายกำกับจริง (`y`) เพิ่มเติม เช่น Adjusted Rand Index (ARI), Normalized Mutual Information (NMI) หรือ Purity

## แหล่งอ้างอิง (References)

- Kaggle ECG Heartbeat Categorization Dataset (PTB Diagnostic ECG Database): `ptbdb_normal.csv` และ `ptbdb_abnormal.csv`
- Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). *ECG Heartbeat Classification: A Deep Transferable Representation*. arXiv preprint arXiv:1805.00794.
- Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik*, Band 40, Ergänzungsband 1, S. 317.
