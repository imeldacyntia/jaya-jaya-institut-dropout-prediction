import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Jaya Jaya Institut — Early Dropout Detection",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1D3557 0%, #264653 60%, #2A9D8F 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 4px 14px rgba(29, 53, 87, 0.16);
    }
    .main-header h1 {
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .main-header p {
        color: #E8F1F2;
        margin: 0;
        font-size: 0.98rem;
    }
    .risk-card {
        padding: 1.4rem 1.6rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #FDF2F2;
        border-left-color: #D9534F;
        color: #7A1C1A;
    }
    .risk-medium {
        background-color: #FFFBEB;
        border-left-color: #D97706;
        color: #78350F;
    }
    .risk-low {
        background-color: #ECFDF5;
        border-left-color: #2A9D8F;
        color: #065F46;
    }
    .metric-pill {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        text-align: center;
    }
    .metric-pill .label {
        font-size: 0.8rem;
        color: #64748B;
        margin-bottom: 0.2rem;
    }
    .metric-pill .val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1E293B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# LOAD ARTIFACTS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
DATA_PATH = BASE_DIR / "data" / "data.csv"


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        # Fallback: rebuild identical tuned pipeline if sklearn/python version differs on cloud
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        meta = load_metadata()
        features = meta["selected_features"]
        cat_cols = ["Course"]
        num_cols = [c for c in features if c not in cat_cols]

        df_raw = pd.read_csv(DATA_PATH, sep=";")
        df_res = df_raw[df_raw["Status"] != "Enrolled"].copy()
        y_res = (df_res["Status"] == "Dropout").astype(int)
        X_res = df_res[features]

        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ]
        )
        pipe = Pipeline(
            [
                ("preprocessor", prep),
                ("classifier", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=42)),
            ]
        )
        pipe.fit(X_res, y_res)
        return pipe


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_enrolled_sample():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, sep=";")
        return df[df["Status"] == "Enrolled"].reset_index(drop=True)
    return None


model = load_model()
metadata = load_metadata()
SELECTED_FEATURES = metadata["selected_features"]
COURSE_MAP = {int(k): v for k, v in metadata["course_map"].items()}
COURSE_NAME_TO_CODE = {v: k for k, v in COURSE_MAP.items()}
METRICS = metadata["test_metrics"]
SUMMARY = metadata["dataset_summary"]


def get_risk_tier(prob: float):
    if prob >= 0.70:
        return "Risiko Tinggi", "risk-high", "🔴", "#D9534F"
    if prob >= 0.40:
        return "Risiko Sedang", "risk-medium", "🟠", "#D97706"
    return "Risiko Rendah", "risk-low", "🟢", "#2A9D8F"


def build_recommendations(row: dict, prob: float) -> list[str]:
    recs = []
    if row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        recs.append(
            "**Konseling & Skema Keringanan Finansial:** Mahasiswa memiliki kendala pembayaran SPP/tunggakan. "
            "Segera hubungi untuk opsi cicilan, penundaan pembayaran, atau pengajuan bantuan finansial/beasiswa."
        )
    if row["Curricular_units_2nd_sem_approved"] <= 3 or row["Curricular_units_2nd_sem_grade"] < 10.0:
        recs.append(
            "**Bimbingan Akademik Intensif (Semester 2):** Jumlah mata kuliah lulus atau nilai semester 2 rendah. "
            "Jadwalkan sesi *academic coaching*, kelas remedial, atau *peer tutoring* segera."
        )
    if row["Curricular_units_1st_sem_approved"] <= 3 or row["Curricular_units_1st_sem_grade"] < 10.0:
        recs.append(
            "**Evaluasi Fondasi Akademik Semester 1:** Terdapat ketertinggalan sejak semester awal. "
            "Tinjau beban SKS yang diambil agar sesuai dengan kapasitas belajar mahasiswa."
        )
    if row["Age_at_enrollment"] >= 26:
        recs.append(
            "**Fleksibilitas Belajar Mahasiswa Dewasa:** Mahasiswa berusia ≥26 tahun berisiko lebih tinggi mengalami kendala manajemen waktu. "
            "Tawarkan jadwal konsultasi fleksibel atau opsi pembelajaran *hybrid*."
        )
    if row["Scholarship_holder"] == 0 and prob >= 0.40:
        recs.append(
            "**Informasi Peluang Beasiswa:** Arahkan mahasiswa pada program beasiswa internal atau eksternal untuk meningkatkan retensi studi."
        )
    if not recs:
        recs.append(
            "**Pertahankan Performa & Monitoring Berkala:** Profil mahasiswa saat ini sehat. "
            "Lakukan pemantauan rutin di akhir setiap semester dan libatkan dalam program *peer mentor*."
        )
    return recs


# ==============================================================================
# PRESET STATE INITIALIZATION
# ==============================================================================
PRESETS = {
    "Tinggi": {
        "course_name": "Informatics Engineering",
        "gender": 1,
        "age": 28,
        "adm_grade": 115.0,
        "prev_grade": 118.0,
        "tuition": 0,
        "scholarship": 0,
        "debtor": 1,
        "sem1_enr": 6,
        "sem1_eval": 5,
        "sem1_app": 1,
        "sem1_grade": 8.5,
        "sem2_enr": 6,
        "sem2_eval": 3,
        "sem2_app": 0,
        "sem2_grade": 0.0,
    },
    "Sedang": {
        "course_name": "Management",
        "gender": 1,
        "age": 23,
        "adm_grade": 124.0,
        "prev_grade": 126.0,
        "tuition": 1,
        "scholarship": 0,
        "debtor": 0,
        "sem1_enr": 6,
        "sem1_eval": 7,
        "sem1_app": 4,
        "sem1_grade": 11.2,
        "sem2_enr": 6,
        "sem2_eval": 6,
        "sem2_app": 3,
        "sem2_grade": 10.5,
    },
    "Rendah": {
        "course_name": "Nursing",
        "gender": 0,
        "age": 19,
        "adm_grade": 145.0,
        "prev_grade": 148.0,
        "tuition": 1,
        "scholarship": 1,
        "debtor": 0,
        "sem1_enr": 6,
        "sem1_eval": 6,
        "sem1_app": 6,
        "sem1_grade": 14.2,
        "sem2_enr": 6,
        "sem2_eval": 6,
        "sem2_app": 6,
        "sem2_grade": 14.8,
    },
}

if "preset_vals" not in st.session_state:
    st.session_state.preset_vals = PRESETS["Sedang"].copy()


def apply_preset(name: str):
    st.session_state.preset_vals = PRESETS[name].copy()


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎓 Jaya Jaya Institut")
    st.caption("Prototype Sistem Deteksi Dini Risiko Dropout Mahasiswa")
    st.divider()

    st.markdown("#### ⚡ Contoh Profil Cepat")
    st.caption("Klik untuk mengisi formulir prediksi secara otomatis:")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        if st.button("🔴 Tinggi", use_container_width=True):
            apply_preset("Tinggi")
            st.rerun()
    with c_p2:
        if st.button("🟠 Sedang", use_container_width=True):
            apply_preset("Sedang")
            st.rerun()
    with c_p3:
        if st.button("🟢 Rendah", use_container_width=True):
            apply_preset("Rendah")
            st.rerun()

    st.divider()
    st.markdown("#### 📊 Performa Model")
    st.markdown(f"**Algoritma:** `{metadata['model_name']}`")
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Accuracy", f"{METRICS['accuracy']*100:.1f}%")
    col_m2.metric("Recall", f"{METRICS['recall']*100:.1f}%")
    col_m3, col_m4 = st.columns(2)
    col_m3.metric("F1-Score", f"{METRICS['f1_score']*100:.1f}%")
    col_m4.metric("ROC-AUC", f"{METRICS['roc_auc']:.3f}")

    st.divider()
    st.caption("Dibuat oleh **Imelda Cyntia** (`imeldacyntia`) • Dicoding Proyek Akhir Data Science")

# ==============================================================================
# HEADER BANNER
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Sistem Deteksi Dini Risiko Dropout Mahasiswa</h1>
        <p>Jaya Jaya Institut — Membantu penasihat akademik mengidentifikasi mahasiswa berisiko dropout lebih awal agar dapat segera diberikan bimbingan khusus.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# MAIN TABS
# ==============================================================================
tab1, tab2, tab3 = st.tabs(
    ["🔍 Prediksi Individu", "📂 Prediksi Batch (CSV)", "📈 Ringkasan & Insight Model"]
)

# ------------------------------------------------------------------------------
# TAB 1: PREDIKSI INDIVIDU
# ------------------------------------------------------------------------------
with tab1:
    pv = st.session_state.preset_vals

    with st.form("student_prediction_form"):
        col_left, col_mid, col_right = st.columns([1.05, 1.0, 1.15], gap="large")

        with col_left:
            st.markdown("#### 👤 Profil & Pendaftaran")
            course_options = sorted(COURSE_NAME_TO_CODE.keys())
            course_name = st.selectbox(
                "Program Studi",
                options=course_options,
                index=course_options.index(pv["course_name"]),
            )
            gender_label = st.radio(
                "Jenis Kelamin",
                options=["Perempuan", "Laki-laki"],
                index=pv["gender"],
                horizontal=True,
            )
            age = st.slider(
                "Usia Saat Mendaftar (Tahun)",
                min_value=17,
                max_value=70,
                value=int(pv["age"]),
            )
            adm_grade = st.number_input(
                "Nilai Ujian Masuk (0–200)",
                min_value=0.0,
                max_value=200.0,
                value=float(pv["adm_grade"]),
                step=0.5,
            )
            prev_grade = st.number_input(
                "Nilai Pendidikan Sebelumnya (0–200)",
                min_value=0.0,
                max_value=200.0,
                value=float(pv["prev_grade"]),
                step=0.5,
            )

        with col_mid:
            st.markdown("#### 💳 Kondisi Finansial")
            tuition_label = st.selectbox(
                "Status Pembayaran SPP",
                options=["Lancar (Up to Date)", "Menunggak (Overdue)"],
                index=0 if pv["tuition"] == 1 else 1,
            )
            scholarship_label = st.selectbox(
                "Status Beasiswa",
                options=["Penerima Beasiswa", "Non-Beasiswa"],
                index=0 if pv["scholarship"] == 1 else 1,
            )
            debtor_label = st.selectbox(
                "Catatan Tunggakan / Hutang",
                options=["Tidak Memiliki Hutang", "Memiliki Hutang (Debtor)"],
                index=0 if pv["debtor"] == 0 else 1,
            )

            st.markdown("#### 📘 Akademik Semester 1")
            c1a, c1b = st.columns(2)
            sem1_enr = c1a.number_input("MK Diambil (Sem 1)", 0, 26, int(pv["sem1_enr"]))
            sem1_eval = c1b.number_input("Evaluasi (Sem 1)", 0, 45, int(pv["sem1_eval"]))
            c1c, c1d = st.columns(2)
            sem1_app = c1c.number_input("MK Lulus (Sem 1)", 0, 26, int(pv["sem1_app"]))
            sem1_grade = c1d.number_input("Nilai Rata2 (0–20)", 0.0, 20.0, float(pv["sem1_grade"]), step=0.1)

        with col_right:
            st.markdown("#### 📗 Akademik Semester 2")
            c2a, c2b = st.columns(2)
            sem2_enr = c2a.number_input("MK Diambil (Sem 2)", 0, 26, int(pv["sem2_enr"]))
            sem2_eval = c2b.number_input("Evaluasi (Sem 2)", 0, 45, int(pv["sem2_eval"]))
            c2c, c2d = st.columns(2)
            sem2_app = c2c.number_input("MK Lulus (Sem 2)", 0, 26, int(pv["sem2_app"]))
            sem2_grade = c2d.number_input("Nilai Rata2 Sem 2 (0–20)", 0.0, 20.0, float(pv["sem2_grade"]), step=0.1)

            st.info(
                "💡 **Tips Penggunaan:** Masukkan data akademik semester 1 & 2 serta status SPP mahasiswa, "
                "lalu klik tombol **Prediksi Risiko Dropout** di bawah ini."
            )

        submitted = st.form_submit_button(
            "🚀 Prediksi Risiko Dropout",
            type="primary",
            use_container_width=True,
        )

    input_row = {
        "Course": COURSE_NAME_TO_CODE[course_name],
        "Gender": 1 if gender_label == "Laki-laki" else 0,
        "Age_at_enrollment": int(age),
        "Admission_grade": float(adm_grade),
        "Previous_qualification_grade": float(prev_grade),
        "Tuition_fees_up_to_date": 1 if "Lancar" in tuition_label else 0,
        "Scholarship_holder": 1 if "Penerima" in scholarship_label else 0,
        "Debtor": 1 if "Memiliki" in debtor_label else 0,
        "Curricular_units_1st_sem_enrolled": int(sem1_enr),
        "Curricular_units_1st_sem_evaluations": int(sem1_eval),
        "Curricular_units_1st_sem_approved": int(sem1_app),
        "Curricular_units_1st_sem_grade": float(sem1_grade),
        "Curricular_units_2nd_sem_enrolled": int(sem2_enr),
        "Curricular_units_2nd_sem_evaluations": int(sem2_eval),
        "Curricular_units_2nd_sem_approved": int(sem2_app),
        "Curricular_units_2nd_sem_grade": float(sem2_grade),
    }

    input_df = pd.DataFrame([input_row])[SELECTED_FEATURES]
    dropout_prob = float(model.predict_proba(input_df)[0, 1])
    graduate_prob = 1.0 - dropout_prob
    risk_label, css_class, icon, bar_color = get_risk_tier(dropout_prob)

    st.markdown("---")
    st.subheader("📋 Hasil Analisis Risiko Dropout")

    res_col1, res_col2 = st.columns([1.25, 1.0], gap="large")

    with res_col1:
        st.markdown(
            f"""
            <div class="risk-card {css_class}">
                <h3 style="margin:0 0 0.4rem 0;">{icon} Kategori: {risk_label}</h3>
                <p style="margin:0; font-size:1.05rem;">
                    Probabilitas <b>Dropout</b>: <b>{dropout_prob*100:.1f}%</b> &nbsp;|&nbsp;
                    Probabilitas <b>Lulus (Graduate)</b>: <b>{graduate_prob*100:.1f}%</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(dropout_prob, 0.0), 1.0), text=f"Skor Risiko Dropout: {dropout_prob*100:.1f}%")

        st.markdown("#### 🎯 Rekomendasi Tindakan Bimbingan")
        for rec in build_recommendations(input_row, dropout_prob):
            st.markdown(f"- {rec}")

    with res_col2:
        st.markdown("#### ⚖️ Perbandingan Profil vs Rata-rata Lulusan")
        comp_df = pd.DataFrame(
            {
                "Indikator": [
                    "MK Lulus Sem 1",
                    "Nilai Sem 1 (0–20)",
                    "MK Lulus Sem 2",
                    "Nilai Sem 2 (0–20)",
                ],
                "Mahasiswa Ini": [
                    sem1_app,
                    sem1_grade,
                    sem2_app,
                    sem2_grade,
                ],
                "Rata-rata Graduate": [6.23, 12.64, 6.18, 12.70],
            }
        )

        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        y_pos = np.arange(len(comp_df))
        height = 0.35
        ax.barh(y_pos + height / 2, comp_df["Rata-rata Graduate"], height, label="Rata-rata Lulusan", color="#2A9D8F", alpha=0.85)
        ax.barh(y_pos - height / 2, comp_df["Mahasiswa Ini"], height, label="Mahasiswa Ini", color=bar_color)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp_df["Indikator"])
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
        ax.set_xlabel("Skor / Jumlah MK")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ------------------------------------------------------------------------------
# TAB 2: PREDIKSI BATCH (CSV)
# ------------------------------------------------------------------------------
with tab2:
    st.markdown(
        "Unggah file CSV mahasiswa (berisi 16 fitur yang dibutuhkan) untuk memprediksi risiko *dropout* secara massal, "
        "atau gunakan data **794 mahasiswa aktif (`Enrolled`)** dari Jaya Jaya Institut."
    )

    col_u1, col_u2 = st.columns([1.4, 1.0])
    with col_u1:
        uploaded_file = st.file_uploader("Unggah CSV Mahasiswa (pemisah `,` atau `;`)", type=["csv"])
    with col_u2:
        st.markdown("<br>", unsafe_allow_html=True)
        use_sample = st.checkbox("Gunakan Data Mahasiswa Aktif (Enrolled — 794 mahasiswa)", value=True)

    batch_df = None
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
    elif use_sample:
        batch_df = load_enrolled_sample()

    if batch_df is not None:
        missing_cols = [c for c in SELECTED_FEATURES if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan pada file CSV: `{missing_cols}`")
        else:
            probs = model.predict_proba(batch_df[SELECTED_FEATURES])[:, 1]
            result_df = batch_df.copy()
            result_df["Program_Studi"] = result_df["Course"].map(COURSE_MAP).fillna(result_df["Course"].astype(str))
            result_df["Dropout_Probability (%)"] = np.round(probs * 100, 1)
            result_df["Kategori_Risiko"] = [get_risk_tier(p)[0] for p in probs]

            n_total = len(result_df)
            n_high = int((result_df["Kategori_Risiko"] == "Risiko Tinggi").sum())
            n_med = int((result_df["Kategori_Risiko"] == "Risiko Sedang").sum())
            n_low = int((result_df["Kategori_Risiko"] == "Risiko Rendah").sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Mahasiswa Dinilai", f"{n_total:,}")
            k2.metric("🔴 Risiko Tinggi (≥70%)", f"{n_high:,}", f"{n_high/n_total*100:.1f}%", delta_color="inverse")
            k3.metric("🟠 Risiko Sedang (40–69%)", f"{n_med:,}", f"{n_med/n_total*100:.1f}%", delta_color="off")
            k4.metric("🟢 Risiko Rendah (<40%)", f"{n_low:,}", f"{n_low/n_total*100:.1f}%")

            f_col1, f_col2 = st.columns(2)
            with f_col1:
                risk_filter = st.multiselect(
                    "Filter Kategori Risiko",
                    options=["Risiko Tinggi", "Risiko Sedang", "Risiko Rendah"],
                    default=["Risiko Tinggi", "Risiko Sedang"],
                )
            with f_col2:
                prodi_list = sorted(result_df["Program_Studi"].unique().tolist())
                prodi_filter = st.multiselect("Filter Program Studi (Opsional)", options=prodi_list)

            filtered = result_df[result_df["Kategori_Risiko"].isin(risk_filter)]
            if prodi_filter:
                filtered = filtered[filtered["Program_Studi"].isin(prodi_filter)]

            display_cols = [
                "Program_Studi",
                "Age_at_enrollment",
                "Tuition_fees_up_to_date",
                "Scholarship_holder",
                "Curricular_units_1st_sem_approved",
                "Curricular_units_2nd_sem_approved",
                "Curricular_units_2nd_sem_grade",
                "Dropout_Probability (%)",
                "Kategori_Risiko",
            ]
            st.dataframe(
                filtered[display_cols].sort_values("Dropout_Probability (%)", ascending=False),
                use_container_width=True,
                height=380,
            )

            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Unduh Hasil Prediksi Prioritas (CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_risiko_dropout.csv",
                mime="text/csv",
                type="primary",
            )

# ------------------------------------------------------------------------------
# TAB 3: RINGKASAN & INSIGHT MODEL
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("📊 Ringkasan Data & Performa Model")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f'<div class="metric-pill"><div class="label">Total Data Historis</div><div class="val">{SUMMARY["total_students"]:,}</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="metric-pill"><div class="label">Tingkat Dropout Historis</div><div class="val">{SUMMARY["dropout_count"]/SUMMARY["total_students"]*100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="metric-pill"><div class="label">Recall Deteksi Dropout</div><div class="val">{METRICS["recall"]*100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    m4.markdown(
        f'<div class="metric-pill"><div class="label">ROC-AUC Score</div><div class="val">{METRICS["roc_auc"]:.3f}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    col_i1, col_i2 = st.columns(2, gap="large")
    with col_i1:
        st.markdown("#### 🔑 Temuan Kunci Faktor Dropout")
        st.markdown(
            """
            1. **Kelancaran SPP sangat menentukan:** 86,6% mahasiswa yang menunggak SPP berakhir *dropout* (vs 24,7% jika lancar).
            2. **Performa Semester 1 & 2 adalah sinyal terkuat:** Mahasiswa *dropout* rata-rata hanya meluluskan 1,94 MK di semester 2 (nilai 5,90), jauh di bawah lulusan (6,18 MK; nilai 12,70).
            3. **Beasiswa menurunkan risiko secara drastis:** *Dropout rate* penerima beasiswa hanya 12,2%, dibandingkan 38,7% pada non-beasiswa.
            4. **Faktor Demografi & Program Studi:** Mahasiswa laki-laki (45,1%) dan mahasiswa berusia >25 tahun (>50%) memiliki risiko lebih tinggi, terutama pada prodi *Biofuel Production Tech*, *Equinculture*, *Informatics Engineering*, dan kelas malam.
            """
        )
    with col_i2:
        st.markdown("#### 🚨 Prioritas Mahasiswa Aktif (`Enrolled`)")
        st.markdown(
            f"""
            Dari **{SUMMARY['enrolled_count']} mahasiswa aktif (`Enrolled`)** saat ini, model mengidentifikasi:
            - 🔴 **{SUMMARY['enrolled_high_risk_count']} mahasiswa ({SUMMARY['enrolled_high_risk_count']/SUMMARY['enrolled_count']*100:.1f}%)** berada pada **Risiko Tinggi (≥70%)** — prioritas utama bimbingan khusus & konseling finansial.
            - 🟠 **{SUMMARY['enrolled_medium_risk_count']} mahasiswa ({SUMMARY['enrolled_medium_risk_count']/SUMMARY['enrolled_count']*100:.1f}%)** berada pada **Risiko Sedang (40–69%)** — perlu pemantauan akademik berkala.
            - 🟢 **{SUMMARY['enrolled_count'] - SUMMARY['enrolled_high_risk_count'] - SUMMARY['enrolled_medium_risk_count']} mahasiswa** berada pada **Risiko Rendah (<40%)**.
            """
        )
