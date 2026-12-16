# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

**Author:** Imelda Cyntia (`imeldacyntia`)

## Business Understanding

**Jaya Jaya Institut** adalah sebuah institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi sangat baik. Meskipun demikian, institusi ini menghadapi tantangan serius berupa tingginya jumlah mahasiswa yang tidak menyelesaikan pendidikannya (*dropout*). Berdasarkan data historis 4.424 mahasiswa, sebanyak **1.421 mahasiswa (32,1%)** mengalami *dropout*, sementara **2.209 mahasiswa (49,9%)** lulus (*graduate*) dan **794 mahasiswa (17,9%)** masih berstatus aktif (*enrolled*).

Tingginya tingkat *dropout* berdampak langsung terhadap reputasi institusi, stabilitas pendapatan operasional, serta tingkat keberhasilan program akademik. Oleh karena itu, Jaya Jaya Institut membutuhkan pendekatan berbasis data untuk memahami faktor pemicu *dropout* sekaligus mendeteksi sedini mungkin mahasiswa yang berisiko agar dapat segera diberikan bimbingan khusus.

### Permasalahan Bisnis
1. **Tingginya angka *dropout* (32,1%)**: Institusi perlu mengetahui faktor akademik, finansial, dan demografis apa saja yang paling kuat membedakan mahasiswa *dropout* dengan mahasiswa yang lulus.
2. **Belum adanya sistem deteksi dini (*early warning system*)**: Manajemen dan penasihat akademik belum memiliki alat prediksi untuk mengidentifikasi mahasiswa aktif (`Enrolled`) yang berisiko tinggi *dropout* secara cepat dan objektif.
3. **Keterbatasan visibilitas performa mahasiswa**: Belum tersedianya *business dashboard* interaktif yang merangkum performa akademik, status finansial, dan sebaran risiko *dropout* lintas program studi.

### Cakupan Proyek
1. **Exploratory Data Analysis (EDA)** mendalam pada dataset *Students' Performance* (4.424 mahasiswa, 37 kolom) untuk mengungkap pola dan akar penyebab *dropout*.
2. **Pembuatan *Business Dashboard*** menggunakan **Google Looker Studio** yang menampilkan KPI utama, faktor finansial, demografi, performa akademik semester 1 & 2, sebaran *dropout* per program studi, serta segmentasi risiko mahasiswa aktif.
3. **Pengembangan Model *Machine Learning*** (perbandingan 4 algoritma dengan 5-Fold Stratified Cross-Validation & Hyperparameter Tuning) untuk memprediksi probabilitas risiko *dropout* mahasiswa.
4. **Pengembangan & *Deployment* *Prototype* Aplikasi Web** menggunakan **Streamlit** yang di-*deploy* ke **Streamlit Community Cloud** sehingga dapat diakses secara *remote* oleh penasihat akademik.
5. **Penyusunan *Conclusion* & Rekomendasi *Action Items*** yang terukur dan dapat langsung dieksekusi oleh manajemen Jaya Jaya Institut.

### Persiapan

**Sumber data:** [Students' Performance Dataset — Dicoding / UCI ML Repository](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md) (`data/data.csv`).

**Setup environment:**
```bash
# 1. Buat dan aktifkan virtual environment (opsional namun disarankan)
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 2. Install seluruh library yang dibutuhkan
pip install -r requirements.txt
```

## Business Dashboard

*Business dashboard* dibangun menggunakan **Google Looker Studio** dengan sumber data bersih `data/students_dashboard_data.csv` (hasil *preprocessing* dan *risk scoring* dari `notebook.ipynb`). Dashboard ini dirancang dengan prinsip desain yang bersih dan terfokus agar manajemen Jaya Jaya Institut dapat memantau performa siswa secara cepat melalui beberapa komponen utama:

1. **KPI Scorecards:** Total Mahasiswa (`4.424`), Total Dropout (`1.421`), Overall Dropout Rate (`32,1%`), Mahasiswa Aktif/Enrolled (`794`), dan Mahasiswa Aktif Berisiko Tinggi (`312`).
2. **Faktor Finansial vs Dropout Rate:** Perbandingan tingkat *dropout* berdasarkan kelancaran pembayaran SPP (*Overdue* 86,6% vs *Up to Date* 24,7%), status hutang (*Debtor* 62,0% vs *Non-Debtor* 28,3%), dan status beasiswa (*Scholarship* 12,2% vs *Non-Scholarship* 38,7%).
3. **Tingkat Dropout per Program Studi:** *Horizontal bar chart* yang mengurutkan program studi dari tingkat *dropout* tertinggi (*Biofuel Production Tech*, *Equinculture*, *Informatics Engineering*, *Management Evening*) hingga terendah (*Nursing*, *Social Service*).
4. **Faktor Demografis & Performa Akademik:** Perbandingan *dropout* berdasarkan jenis kelamin, kelompok usia saat mendaftar, serta rata-rata nilai & jumlah mata kuliah lulus semester 1 dan 2.
5. **Segmentasi Risiko Mahasiswa Aktif (`Enrolled`):** Pemetaan 794 mahasiswa aktif ke dalam kategori *High Risk* (≥70%), *Medium Risk* (40–69%), dan *Low Risk* (<40%) lengkap dengan *filter* interaktif (Program Studi, Status SPP, Status Beasiswa, dan Gender).

- **Link Dashboard Looker Studio:** [Jaya Jaya Institut — Student Dropout & Performance Dashboard](https://datastudio.google.com/reporting/e0e3fada-0fd5-4b8f-97b8-4a2dd7c7f1e5/page/FQfFG)
- **Screenshot Dashboard:** `imeldacyntia_dicoding-dashboard.png`

## Menjalankan Sistem Machine Learning

*Prototype* sistem deteksi dini risiko *dropout* dibangun menggunakan **Streamlit** (`app.py`) dengan model terbaik **Logistic Regression (Tuned)** yang disimpan pada `model/dropout_model.joblib`. Aplikasi ini mendukung:
- **Prediksi Individu:** Penasihat akademik memasukkan 16 informasi utama mahasiswa (profil, kondisi finansial, performa semester 1 & 2) — atau menggunakan tombol *preset* cepat — untuk langsung mendapatkan kategori risiko (*Tinggi/Sedang/Rendah*), probabilitas *dropout*, perbandingan visual terhadap rata-rata lulusan, dan rekomendasi bimbingan personal.
- **Prediksi Batch (CSV):** Unggah file CSV atau gunakan data 794 mahasiswa aktif (`Enrolled`) untuk memprioritaskan daftar mahasiswa berisiko tinggi dan mengunduh hasilnya dalam format CSV.

### Menjalankan Secara Lokal
```bash
# Pastikan berada di root direktori proyek dan dependencies sudah terpasang
streamlit run app.py
```
Setelah perintah dijalankan, aplikasi akan otomatis terbuka di *browser* pada alamat `http://localhost:8501`.

### Akses Prototype Online (Streamlit Community Cloud)
- **Link Aplikasi Streamlit:** [Jaya Jaya Institut — Early Dropout Detection App](https://jaya-jaya-institut-dropout-prediction-4uzakduri8etri5c8re2qy.streamlit.app/)

## Conclusion

Berdasarkan hasil analisis data (*EDA*) dan pemodelan *machine learning* terhadap 4.424 data mahasiswa Jaya Jaya Institut, diperoleh kesimpulan utama sebagai berikut:

1. **Tingkat Dropout Sangat Tinggi (32,1%):** Dari total 4.424 mahasiswa, 1.421 mahasiswa berhenti studi (*dropout*), 2.209 lulus (*graduate*), dan 794 masih aktif (*enrolled*).
2. **Performa Akademik Semester 1 & 2 Merupakan Prediktor Terkuat:** Mahasiswa yang akhirnya *dropout* rata-rata hanya meluluskan **2,55 mata kuliah di semester 1** dan turun menjadi **1,94 mata kuliah di semester 2** (rata-rata nilai **5,90/20**), jauh tertinggal dibandingkan mahasiswa lulusan (**6,18 mata kuliah lulus** dan rata-rata nilai **12,70/20** di semester 2).
3. **Kendala Finansial Memicu Risiko Dropout Secara Ekstrem:** Mahasiswa yang menunggak SPP memiliki tingkat *dropout* **86,6%** (vs 24,7% bagi yang lancar) dan mahasiswa berstatus *debtor* mencatat *dropout* **62,0%**. Sebaliknya, penerima beasiswa menunjukkan retensi jauh lebih tinggi dengan *dropout rate* hanya **12,2%** (76,0% lulus).
4. **Kesenjangan Demografi dan Program Studi:** Mahasiswa laki-laki (**45,1%**) dan mahasiswa yang mendaftar di usia **>25 tahun (>50%)** memiliki risiko *dropout* signifikan lebih tinggi. Secara prodi, *Biofuel Production Tech* (66,7%), *Equinculture* (55,3%), *Informatics Engineering* (54,1%), dan kelas malam (*Management Evening* 50,7%) memerlukan perhatian prioritas.
5. **Model Deteksi Dini Sangat Andal:** Model terpilih **Logistic Regression (Tuned)** pada 16 fitur utama mencapai **Accuracy 92,01%**, **Recall 93,66%**, **Precision 86,93%**, **F1-Score 90,17%**, dan **ROC-AUC 0,9761** pada data uji. Saat diterapkan pada **794 mahasiswa aktif (`Enrolled`)**, model berhasil memetakan **312 mahasiswa (39,3%) berisiko tinggi (≥70%)** dan **220 mahasiswa (27,7%) berisiko sedang (40–69%)** yang perlu segera ditindaklanjuti.

### Rekomendasi Action Items

- **Intervensi Finansial Proaktif & Skema Cicilan SPP:** Membangun sistem peringatan otomatis saat mahasiswa terlambat membayar SPP lebih dari 14 hari. Bagian keuangan dan kemahasiswaan segera menghubungi mahasiswa tersebut untuk menawarkan skema cicilan fleksibel, penundaan pembayaran, atau skema bantuan darurat — mengingat 86,6% penunggak SPP berujung *dropout*.
- **Perluasan Program Beasiswa Berbasis Kebutuhan & Performa:** Memperluas kuota beasiswa parsial/penuh khususnya bagi mahasiswa non-beasiswa berprestasi dari keluarga kurang mampu atau yang mulai menunjukkan tunggakan, karena penerima beasiswa terbukti memiliki tingkat kelulusan 76,0% (hanya 12,2% *dropout*).
- **Program *Early Academic Mentoring* di Akhir Semester 1:** Mewajibkan sesi konsultasi akademik, *peer tutoring*, dan kelas remedial bagi mahasiswa yang meluluskan ≤3 mata kuliah atau memiliki nilai rata-rata <10 pada semester 1 sebelum memasuki semester 2.
- **Audit & Pendampingan Khusus pada Program Studi Berisiko Tinggi dan Kelas Malam:** Melakukan evaluasi kurikulum, beban SKS, dan ketersediaan pembelajaran *hybrid*/rekaman materi khususnya pada prodi *Informatics Engineering*, *Biofuel Production Tech*, *Equinculture*, dan kelas *Evening* serta bagi segmen mahasiswa dewasa (usia >25 tahun).
- **Operasionalisasi Dashboard Looker Studio & Aplikasi Streamlit Secara Berkala:** Mengintegrasikan *prototype* Streamlit ke alur kerja dosen pembimbing akademik setiap akhir semester untuk memprioritaskan bimbingan terhadap **312 mahasiswa aktif berisiko tinggi** terlebih dahulu.
