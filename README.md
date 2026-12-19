# Proyek Akhir: Menyelesaikan Permasalahan Institusi Pendidikan (Jaya Jaya Institut)

**Author:** Imelda Cyntia (`imelda_cyntia`)

## Business Understanding

**Jaya Jaya Institut** adalah sebuah institusi pendidikan perguruan tinggi yang telah berdiri sejak tahun 2000 dan berhasil mencetak banyak lulusan dengan reputasi yang sangat baik. Meskipun demikian, institusi ini menghadapi tantangan serius karena masih banyak mahasiswa yang tidak menyelesaikan pendidikannya hingga lulus atau mengalami *dropout*.

Tingginya jumlah *dropout* menjadi permasalahan besar bagi institusi pendidikan karena berdampak langsung pada reputasi kampus, efektivitas proses pembelajaran, serta stabilitas operasional. Oleh karena itu, Jaya Jaya Institut ingin mendeteksi sedini mungkin mahasiswa yang berpotensi melakukan *dropout* agar dapat segera diberikan bimbingan khusus, sekaligus memiliki *dashboard* interaktif untuk memahami data dan memonitor performa mahasiswa secara berkelanjutan.

### Permasalahan Bisnis
1. **Tingginya potensi *dropout* mahasiswa:** Institusi perlu mengidentifikasi faktor-faktor utama (baik akademik, finansial, maupun demografis) yang paling berkaitan dengan keputusan mahasiswa untuk berhenti studi.
2. **Belum adanya sistem deteksi dini (*early warning system*):** Pihak institusi belum memiliki alat bantu berbasis *machine learning* untuk memprediksi mahasiswa yang berpotensi *dropout* sejak awal sehingga program bimbingan khusus dapat diberikan tepat waktu.
3. **Keterbatasan visibilitas performa mahasiswa:** Belum tersedianya *business dashboard* yang memudahkan manajemen dalam memantau kondisi akademik, status finansial, dan sebaran performa mahasiswa di seluruh program studi.

### Cakupan Proyek
1. **Exploratory Data Analysis (EDA)** untuk memahami karakteristik data serta menggali faktor-faktor pemicu utama *dropout* mahasiswa.
2. **Pembuatan *Business Dashboard*** menggunakan **Google Looker Studio** untuk memvisualisasikan indikator kunci dan memonitor performa mahasiswa secara interaktif.
3. **Pengembangan Model *Machine Learning*** melalui proses *data preparation*, pembandingan beberapa algoritma klasifikasi, *hyperparameter tuning*, dan evaluasi performa untuk memprediksi risiko *dropout*.
4. **Pengembangan & *Deployment* *Prototype* Aplikasi Web** menggunakan **Streamlit** yang dihubungkan ke **Streamlit Community Cloud** agar dapat diakses secara *remote* oleh pengguna.
5. **Penyusunan *Conclusion* & Rekomendasi *Action Items*** berbasis temuan data yang dapat langsung ditindaklanjuti oleh manajemen Jaya Jaya Institut.

### Persiapan

**Sumber data:** [Students' Performance Dataset — Dicoding / UCI Machine Learning Repository](https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/README.md) (tersimpan pada `data/data.csv`).

Dataset ini berasal dari institusi pendidikan tinggi dan memuat informasi mahasiswa yang terdaftar pada berbagai program sarjana (seperti *Agronomy*, *Design*, *Education*, *Nursing*, *Journalism*, *Management*, *Social Service*, dan *Informatics Engineering*). Secara ringkas:
- **Ukuran data:** 4.424 baris (mahasiswa) dan 37 kolom (36 fitur dan 1 kolom target `Status` dengan tiga kategori: `Dropout`, `Enrolled`, dan `Graduate`).
- **Fitur-fitur utama yang tersedia:**
  - *Profil pendaftaran & demografi:* program studi (`Course`), jenis kelamin (`Gender`), usia saat mendaftar (`Age_at_enrollment`), status pernikahan (`Marital_status`), jalur pendaftaran (`Application_mode`), nilai ujian masuk (`Admission_grade`), serta kualifikasi & nilai pendidikan sebelumnya.
  - *Kondisi finansial & sosial-ekonomi:* ketepatan pembayaran SPP (`Tuition_fees_up_to_date`), status tunggakan/hutang (`Debtor`), status penerima beasiswa (`Scholarship_holder`), serta indikator makroekonomi (`Unemployment_rate`, `Inflation_rate`, `GDP`).
  - *Performa akademik semester 1 & 2:* jumlah mata kuliah yang diambil (`enrolled`), dievaluasi (`evaluations`), lulus (`approved`), dan rata-rata nilai (`grade`) pada semester 1 dan semester 2.
- **Penggunaan dalam proyek:** Dataset ini digunakan pada `notebook.ipynb` untuk eksplorasi faktor penyebab *dropout*, melatih dan mengevaluasi model klasifikasi risiko *dropout* (`model/dropout_model.joblib`), serta menghasilkan dataset bersih berlabel terbaca (`data/students_dashboard_data.csv`) sebagai sumber data *dashboard* Looker Studio.

**Setup environment:**

- **Versi Python yang digunakan:** `Python 3.13.7` (direkomendasikan Python `3.10` – `3.13`).

Ikuti langkah berikut pada terminal/PowerShell dari direktori root proyek (tempat berkas `app.py`, `notebook.ipynb`, dan `requirements.txt` berada):

```bash
# 1. (Opsional) Clone repository jika belum mengunduh berkas proyek
git clone https://github.com/imeldacyntia/jaya-jaya-institut-dropout-prediction.git
cd jaya-jaya-institut-dropout-prediction

# 2. Pastikan versi Python sesuai
python --version

# 3. Buat dan aktifkan virtual environment
python -m venv venv

# Aktifkan virtual environment di Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# Aktifkan virtual environment di Windows (Command Prompt):
venv\Scripts\activate.bat

# Aktifkan virtual environment di macOS / Linux:
source venv/bin/activate

# 4. Install seluruh library yang dibutuhkan dari requirements.txt
pip install -r requirements.txt
```

## Business Dashboard

*Business dashboard* dibangun menggunakan **Google Looker Studio** dengan sumber data bersih `data/students_dashboard_data.csv` (hasil *preprocessing* dan *risk scoring* dari `notebook.ipynb`). Dashboard ini dilengkapi 3 filter interaktif (`Course_Name`, `Tuition_Status`, `Scholarship_Status`) serta beberapa visualisasi utama:

1. **KPI Scorecards:** Total Mahasiswa (`4.424`), Total Dropout (`1.421`), Dropout Rate (`32,12%`), dan Rata-rata MK Lulus Semester 2 (`4,44`).
2. **Distribusi Status & Faktor Finansial:** Diagram donat proporsi status mahasiswa (`Graduate` 49,9%, `Dropout` 32,1%, `Enrolled` 17,9%) serta dua diagram kolom bertumpuk 100% yang membandingkan status mahasiswa berdasarkan kelancaran pembayaran SPP (`Tuition_Status`: *Overdue* 86,6% *dropout* vs *Up to Date* 24,7%) dan status beasiswa (`Scholarship_Status`: *Scholarship Holder* 12,2% *dropout* vs *Non-Scholarship* 38,7%).
3. **Dropout Rate per Program Studi:** Diagram batang horizontal yang mengurutkan seluruh program studi dari tingkat *dropout* tertinggi (*Biofuel Production Tech* 66,67%, *Equinculture* 55,32%, *Informatics Engineering* 54,12%, *Management Evening* 50,75%) hingga terendah (*Nursing* 15,40%).
4. **Dropout Rate per Kelompok Usia & Distribusi Risiko Prediksi:** Perbandingan tingkat *dropout* berdasarkan kelompok usia yang diurutkan secara logis (`17-20`, `21-25`, `26-35`, `>35`) serta *grouped bar chart* `Distribusi Risiko Prediksi per Status` yang memetakan hasil skor risiko model (`High Risk >=70%`, `Medium Risk 40-69%`, `Low Risk <40%`) pada tiap status mahasiswa termasuk 312 mahasiswa aktif (`Enrolled`) berisiko tinggi.

- **Link Dashboard Looker Studio:** [Jaya Jaya Institut — Student Dropout & Performance Dashboard](https://datastudio.google.com/reporting/e0e3fada-0fd5-4b8f-97b8-4a2dd7c7f1e5/page/FQfFG)
- **Screenshot Dashboard:** `imelda_cyntia-dashboard.png`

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
