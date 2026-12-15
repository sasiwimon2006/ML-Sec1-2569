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
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
 
ML-02-Clustering/ptbdb_normal.csv

ML-02-Clustering/ptbdb_abnormal.csv
 
python k_cluster_run.py
 
