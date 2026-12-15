# ML-02-Clustering: ECG Heartbeat Clustering with K-Means

โปรเจกต์ Python สำหรับจัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (**ECG**) จากชุดข้อมูล **PTB Diagnostic ECG Database** (`ptbdb_normal.csv` และ `ptbdb_abnormal.csv`) ด้วยอัลกอริทึม **K-Means** ครอบคลุมตั้งแต่การโหลดข้อมูล การทำความสะอาดและปรับสเกล การทดลองจูนค่า `k` การประเมินผล ไปจนถึงการบันทึกตารางผลลัพธ์ (`.csv`) และกราฟ (`.png`)

## เทคโนโลยีที่ใช้ (Tech Stack)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การตั้งค่าชุดข้อมูลและการทดลอง (Dataset & Experiment Setup)

| รายการตั้งค่า | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | PTB Diagnostic ECG Database (Kaggle ECG Heartbeat Categorization Dataset) |
| **ไฟล์ข้อมูล** | `ptbdb_normal.csv` (`0` = ปกติ) และ `ptbdb_abnormal.csv` (`1` = ผิดปกติ) ในโฟลเดอร์หลักของโปรเจกต์ (`ML-02-Clustering/`) |
| **ขนาดข้อมูล** | สัญญาณ ECG รายรอบ (heartbeat) `14,552` ตัวอย่าง, `187` คุณลักษณะ (`X` ขนาด `(14552, 187)`, `y` ขนาด `(14552,)`) |
| **การเตรียมข้อมูล** | จัดการค่าว่างและค่าไม่จำกัด (`NaN`, `inf`) และปรับสเกลด้วย `StandardScaler` (ค่าเฉลี่ย `0`, ส่วนเบี่ยงเบนมาตรฐาน `1`) |
| **อัลกอริทึม** | K-Means (`init="k-means++"`, `n_init=10`, `random_state=42`) |
| **ช่วงค่า `k` ที่ทดลอง** | `k = 2` (โมเดลหลัก) และเปรียบเทียบช่วง `k = 2` ถึง `6` |
| **เกณฑ์ประเมินผล** | Inertia (Elbow Method), Silhouette Score และ Davies-Bouldin Index |
| **ไฟล์ผลลัพธ์** | `results/k_tuning_results.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png` |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันไปป์ไลน์การจัดกลุ่มทั้งหมดตั้งแต่ต้นจนจบ
├── load_data.py          # โหลดข้อมูล ECG (ptbdb_normal.csv, ptbdb_abnormal.csv) และป้ายกำกับ
├── preprocess.py         # ทำความสะอาดค่า NaN/inf และปรับสเกลด้วย StandardScaler
├── k_mean.py             # รันการจัดกลุ่มด้วย K-Means บนข้อมูลที่เตรียมไว้
├── evaluation.py         # คำนวณ Silhouette Score และ Davies-Bouldin Index
├── tune_kmean.py         # ทดลองค่า k ในช่วง 2–6 และเก็บค่าตัวชี้วัดแต่ละค่า k
├── plot_result.py        # สร้างและบันทึกกราฟลงในโฟลเดอร์ figures/
├── requirements.txt      # รายการไลบรารีที่ต้องติดตั้ง
├── results/              # เก็บไฟล์ผลลัพธ์ .csv (เช่น k_tuning_results.csv)
└── figures/              # เก็บไฟล์กราฟ .png (k_tuning.png, pca_clusters_k2.png)
```

## การติดตั้งและใช้งานบน Windows (Installation on Windows)

เปิด PowerShell ที่โฟลเดอร์หลักของโปรเจกต์ (`ML-02-Clustering/`) แล้วรันคำสั่งตามลำดับ:

### 1. สร้างและเตรียม Virtual Environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารีที่จำเป็น

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. เตรียมไฟล์ชุดข้อมูล

ดาวน์โหลดชุดข้อมูล **ECG Heartbeat Categorization Dataset (PTB-DB)** จาก Kaggle แล้ววางไฟล์ไว้ที่:

```text
ML-02-Clustering/ptbdb_normal.csv
ML-02-Clustering/ptbdb_abnormal.csv
```

### 4. รันโปรแกรม

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

*(หากเปิดใช้งาน `.venv` ด้วย `.\.venv\Scripts\Activate.ps1` แล้ว สามารถใช้คำสั่ง `python k_cluster_run.py` ได้โดยตรง)*

## ผลการทดลอง (Experimental Results)

เมื่อทดลองจัดกลุ่มด้วย **K-Means** บนข้อมูล ECG ที่ผ่านการทำความสะอาดและปรับสเกลด้วย `StandardScaler` แล้ว เลือกจำนวนกลุ่มสุดท้ายที่ **`k = 2`** โดยมีค่าตัวชี้วัดดังนี้:

| ตัวชี้วัด (Metric) | ค่าที่วัดได้ (`k = 2`) | การแปลผลเบื้องต้น |
| :--- | :---: | :--- |
| **Silhouette Score** | `0.3009` | การแยกตัวของกลุ่มอยู่ในระดับปานกลาง และสูงสุดเมื่อเทียบกับ `k` ค่าอื่นในช่วง `2–6` |
| **Davies-Bouldin Index** | `1.5783` | ค่าต่ำกว่าแปลว่ากลุ่มกระชับและห่างกันมากขึ้น — ได้ค่าดีที่สุดในทุกค่า `k` ที่ทดลอง |
| **Inertia** | `2,078,587.4` | ผลรวมระยะทางกำลังสองของแต่ละจุดไปยัง centroid ของกลุ่มที่ `k = 2` |

ดูรายละเอียดทุกค่า `k` และกราฟเพิ่มเติมได้ที่ `results/k_tuning_results.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png`

## สรุปและแนวทางพัฒนาต่อ (Summary & Future Work)

จากการทดลองบนชุดข้อมูล PTB-DB (`14,552` ตัวอย่าง, `187` คุณลักษณะ) พบว่า **`k = 2`** ให้ผลสอดคล้องกับโครงสร้างหลัก 2 กลุ่มและทำคะแนนตัวชี้วัดได้ดีกว่า `k = 3–6`

- **จุดแข็ง:** แยกโมดูลชัดเจนและรันครบทั้งไปป์ไลน์ตั้งแต่โหลดข้อมูลจนถึงสร้างไฟล์ `.csv` และกราฟ `.png` อัตโนมัติ
- **ข้อจำกัด:** การคำนวณระยะทางแบบ Euclidean ในพื้นที่ `187` มิติโดยตรงอาจไวต่อความคลาดเคลื่อนของรูปคลื่นที่คาบเกี่ยวกันระหว่างสัญญาณปกติและผิดปกติ
- **แนวทางพัฒนาต่อ:**
  - ทดลองลดมิติข้อมูลด้วย PCA หรือ tríchฟีเจอร์เชิงเวลา/ความถี่ก่อนจัดกลุ่ม
  - เปรียบเทียบกับอัลกอริทึมอื่น เช่น Agglomerative Clustering หรือ Gaussian Mixture Model (GMM)
  - เพิ่มตัวชี้วัดเทียบกับป้ายกำกับจริง (`y`) เช่น Adjusted Rand Index (ARI), Normalized Mutual Information (NMI) หรือ Purity

## เอกสารอ้างอิง (References)

- Kaggle ECG Heartbeat Categorization Dataset (PTB Diagnostic ECG Database): `ptbdb_normal.csv` และ `ptbdb_abnormal.csv`
- Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). *ECG Heartbeat Classification: A Deep Transferable Representation*. arXiv preprint arXiv:1805.00794.
- Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik*, Band 40, Ergänzungsband 1, S. 317.
