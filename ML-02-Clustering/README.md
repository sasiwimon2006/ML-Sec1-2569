# ML-02-Clustering
**ECG Clustering** เป็นโปรเจกต์ Python ที่ใช้อัลกอริทึม **K-Means** ในการจัดกลุ่มสัญญาณการเต้นของหัวใจ (ECG) จากชุดข้อมูล PTB-DB (`ptbdb_normal.csv` และ `ptbdb_abnormal.csv`) โดยครอบคลุมตั้งแต่การโหลดข้อมูล การเตรียมข้อมูลและการปรับสเกล การจัดกลุ่ม การประเมินผล และการปรับจูนค่า `k` พร้อมบันทึกผลลัพธ์เป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ
## การตั้งค่าชุดข้อมูลและการทดลอง (Dataset and Experiment Setup)
| รายการตั้งค่า | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล (Dataset) | PTB Diagnostic ECG Database (Kaggle ECG Heartbeat Categorization Dataset) |
| ไฟล์ข้อมูล | `ptbdb_normal.csv` (`0` = ปกติ), `ptbdb_abnormal.csv` (`1` = ผิดปกติ) ในโฟลเดอร์หลักของโปรเจกต์ (`ML-02-Clustering/`) |
| รูปแบบสัญญาณ | สัญญาณคลื่นไฟฟ้าหัวใจแต่ละรอบ (heartbeat) จำนวน `14,552` ตัวอย่าง ประกอบด้วย `187` คุณลักษณะและป้ายกำกับคลาส |
| การเตรียมข้อมูล (Preprocessing) | จัดการค่าว่างและค่าไม่จำกัด (`NaN`, `inf`) และปรับมาตรฐานข้อมูล |
| การปรับสเกล (Scaling) | `StandardScaler` (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1) |
| อัลกอริทึม | K-Means (`k-means++`, `n_init=10`, `random_state=42`) |
| โมเดล / ค่า `k` | `k = 2` (ปกติ เทียบกับ ผิดปกติ) และทดลองเปรียบเทียบค่า `k` ในช่วง `2–6` |
| การเลือกค่า `k` | วิธี Elbow (`Inertia`) ร่วมกับ `Silhouette Score` และ `Davies-Bouldin Index` |
| การแสดงผลกราฟ | กราฟเปรียบเทียบค่าตัวชี้วัดตามค่า `k` (`k_tuning.png`) และกราฟกระจายตัว PCA 2 มิติ (`pca_clusters_k2.png`) |
## โครงสร้างโปรเจกต์ (Project Structure)
```text
ML-02-Clustering/
├── k_cluster_run.py      # รันกระบวนการจัดกลุ่มทั้งหมดตั้งแต่ต้นจนจบ
├── load_data.py          # โหลดชุดข้อมูล ECG (ptbdb_normal.csv, ptbdb_abnormal.csv) และป้ายกำกับ
├── preprocess.py         # ทำความสะอาดข้อมูล (NaN/inf) และปรับสเกลด้วย StandardScaler
├── k_mean.py             # รันการจัดกลุ่มด้วย K-Means บนข้อมูล ECG ที่เตรียมไว้
├── evaluation.py         # ประเมินผลการจัดกลุ่มด้วย Silhouette Score และ Davies-Bouldin Index
├── tune_kmean.py         # ทดลองปรับจูนค่า k (2 ถึง 6) และคำนวณค่าตัวชี้วัดแต่ละค่า k
├── plot_result.py        # สร้างและบันทึกกราฟผลลัพธ์ลงในโฟลเดอร์ figures/
├── requirements.txt      # รายการไลบรารี Python ที่ต้องใช้
├── results/              # ไฟล์ .csv ที่บันทึกผลการจูนค่า k (k_tuning_results.csv)
└── figures/              # ไฟล์กราฟ .png ที่สร้างขึ้น (k_tuning.png, pca_clusters_k2.png)
## เทคโนโลยีที่ใช้ (Tech Stack)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
## การติดตั้งและใช้งานบน Windows (Installation on Windows)
รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์หลักของโปรเจกต์ (`ML-02-Clustering/`)
### 1. ตั้งค่าสภาพแวดล้อม (Set Up)
~~~powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
~~~
### 2. ติดตั้งไลบรารี (Install)
~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~
### 3. เตรียมชุดข้อมูล (Dataset)
ดาวน์โหลดชุดข้อมูล ECG Heartbeat Categorization Dataset (PTB-DB) จาก Kaggle และนำไฟล์มาวางไว้ในโฟลเดอร์หลักของโปรเจกต์:
~~~text
ML-02-Clustering/ptbdb_normal.csv
ML-02-Clustering/ptbdb_abnormal.csv
~~~
### 4. รันโปรแกรม (Run)
~~~powershell
python k_cluster_run.py
~~~
## ผลการทดลอง (Experimental Results)
* **ชุดข้อมูลและขนาดข้อมูล:** ข้อมูลสัญญาณ ECG (PTB-DB) จำนวน 14,552 ตัวอย่าง และ 187 คุณลักษณะ (`X` ขนาด `(14552, 187)`, `y` ขนาด `(14552,)`)
* **การเตรียมข้อมูล:** ทำความสะอาดค่าผิดปกติ (`NaN` / `inf`) และปรับสเกลด้วย `StandardScaler`
* **การตั้งค่าโมเดล:** ใช้ขั้นตอนวิธี K-Means Clustering โดยเลือกจำนวนกลุ่มสุดท้ายที่ `k = 2`

| ตัวชี้วัด (Metric) | ค่าที่วัดได้ (`k = 2`) | การแปลผลเบื้องต้น |
| :--- | :---: | :--- |
| **Silhouette Score** | `0.3009` | การแยกตัวของกลุ่มอยู่ในระดับปานกลางและสูงสุดเมื่อเทียบกับ `k` ค่าอื่น |
| **Davies-Bouldin Index** | `1.5783` | ความกระชับและการแยกออกจากกันระหว่างกลุ่มดีที่สุดในทุกค่า `k` ที่ทดลอง |
| **Inertia** | `2,078,587.4` | ผลรวมระยะทางกำลังสองของข้อมูลไปยังจุดศูนย์กลางกลุ่มที่ `k = 2` |

*(ดูตารางค่าตัวชี้วัดและกราฟเพิ่มเติมได้ใน `results/k_tuning_results.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png`)*
*(ดูตารางค่าตัวชี้วัดและกราฟเพิ่มเติมได้ใน `results/k_tuning_results.csv`, `figures/k_tuning.png` และ `figures/pca_clusters_k2.png`)*
## สรุป (Summary)
จากการทดลองใช้ K-Means Clustering จัดกลุ่มสัญญาณ ECG บนชุดข้อมูล PTB-DB (`14,552` ตัวอย่าง, `187` คุณลักษณะ) หลังทำ Preprocessing และปรับสเกลด้วย `StandardScaler` พบว่าที่ **`k = 2`** ให้ค่า **Silhouette Score เท่ากับ `0.3009`** และ **Davies-Bouldin Index เท่ากับ `1.5783`** ซึ่งเป็นจุดที่แบ่งกลุ่มได้ชัดเจนและเหมาะสมที่สุดเมื่อเทียบกับ `k = 3..6`
- **จุดแข็ง:** มีไปป์ไลน์ครบวงจรตั้งแต่โหลดข้อมูล ปรับสเกล ทดลองจูนค่า `k` ประเมินผล ไปจนถึงสร้างไฟล์ตาราง `.csv` และกราฟ `.png` อัตโนมัติ
- **ข้อจำกัด:** K-Means ใช้ระยะทาง Euclidean บนข้อมูลดิบ `187` มิติโดยตรง ซึ่งอาจยังมีบางส่วนของรูปคลื่น ECG ที่คาบเกี่ยวกันระหว่างกลุ่มปกติและผิดปกติ
- **แนวทางพัฒนาต่อ:** ทดลองลดมิติข้อมูลด้วย PCA ก่อนจัดกลุ่ม เปรียบเทียบอัลกอริทึมอื่น (เช่น GMM หรือ Agglomerative Clustering) และเพิ่มการคำนวณตัวชี้วัดเทียบกับป้ายกำกับจริง (เช่น Purity, ARI, NMI)
## เอกสารอ้างอิง (References)
- Kaggle ECG Heartbeat Categorization Dataset (PTB Diagnostic ECG Database): `ptbdb_normal.csv` และ `ptbdb_abnormal.csv`
- Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. *arXiv preprint arXiv:1805.00794*
- Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik*, Band 40, Ergänzungsband 1, S. 317
