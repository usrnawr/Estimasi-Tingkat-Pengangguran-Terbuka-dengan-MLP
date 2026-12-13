from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ================================================================
# KONFIGURASI APLIKASI
# ================================================================
st.set_page_config(
    page_title="Estimasi TPT Kabupaten/Kota",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = ASSETS_DIR / "results"
FIGURES_DIR = ASSETS_DIR / "figures"
DATA_DIR = ASSETS_DIR / "data"

with (MODELS_DIR / "konfigurasi.json").open(encoding="utf-8") as file:
    CONFIG = json.load(file)

FEATURES = CONFIG["fitur"]
TARGET = CONFIG.get("target", "tpt")
TEST_YEAR = int(CONFIG.get("uji", 2024))
TRAIN_PERIOD = CONFIG.get("latih", "2020-2023")
SEED = int(CONFIG.get("random_state", 42))

# Model yang benar-benar tersedia sebagai artefak .joblib.
# MLP-A adalah model utama Tahap 4. MLP-B hanya eksperimen post-hoc.
MODEL_INFO = {
    "MLP-A (utama)": {
        "file": "mlp_tpt.joblib",
        "column": "prediksi_mlp_a",
        "role": "Model utama penelitian",
        "color": "#C4527F",
        "status": "Utama",
    },
    "Linear Regression": {
        "file": "lr_tpt.joblib",
        "column": "prediksi_lr",
        "role": "Baseline",
        "color": "#D99A36",
        "status": "Baseline",
    },
    "Random Forest": {
        "file": "rf_tpt.joblib",
        "column": "prediksi_rf",
        "role": "Model pembanding",
        "color": "#26977B",
        "status": "Pembanding",
    },
    "MLP-B (post-hoc)": {
        "file": "mlp_b_tpt.joblib",
        "column": "prediksi_mlp_b",
        "role": "Eksperimen tambahan temporal (post-hoc)",
        "color": "#8272B5",
        "status": "Post-hoc",
    },
}

FEATURE_INFO = {
    "ahh": ("AHH", "Angka Harapan Hidup", "tahun", 70.085),
    "hls": ("HLS", "Harapan Lama Sekolah", "tahun", 12.975),
    "rls": ("RLS", "Rata-rata Lama Sekolah", "tahun", 8.4175),
    "p0": ("P0", "Persentase Penduduk Miskin", "%", 10.015),
    "jpm": ("JPM", "Jumlah Penduduk Miskin", "ribu jiwa", 28.66),
    "ppk": ("PPK", "Pengeluaran per Kapita", "ribu Rp/orang/tahun", 10380.0),
}

# ================================================================
# TAMPILAN
# ================================================================
st.markdown(
    """
    <style>
    :root{--bg:#FFFCFD;--soft:#FDF0F3;--line:#F1DEE5;--accent:#C4527F;
          --ink:#3F3439;--mute:#85777E}
    html,body,[class*="css"],.stApp{font-family:Inter,"Segoe UI",system-ui,sans-serif}
    .stApp,[data-testid="stSidebar"],[data-testid="stSidebar"]>div:first-child
      {background:var(--bg)!important}
    [data-testid="stSidebar"]{border-right:1px solid var(--line)}
    [data-testid="stHeader"]{background:transparent}
    .block-container{padding-top:1.8rem;max-width:1280px}
    h1,h2,h3{color:var(--ink);letter-spacing:-.02em}
    .hero{background:linear-gradient(135deg,#FDF0F3 0%,#FFFFFF 75%);
      border:1px solid var(--line);border-radius:20px;padding:27px 30px;margin-bottom:18px}
    .hero h1{margin:0 0 8px;font-size:2rem;font-weight:750}
    .hero p{margin:0;color:var(--mute);font-size:1rem;line-height:1.65}
    .pill{display:inline-block;padding:5px 11px;margin:13px 7px 0 0;border-radius:999px;
      font-size:.77rem;font-weight:650;background:#fff;border:1px solid var(--line);color:var(--accent)}
    [data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:14px;
      padding:13px 16px;box-shadow:0 1px 3px rgba(196,82,127,.05)}
    [data-testid="stMetricLabel"]{color:var(--mute)}
    .info-card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px;height:100%}
    .info-card b{color:var(--accent);font-size:1.02rem}
    .info-card span{display:block;color:var(--mute);font-size:.82rem;line-height:1.45}
    .small-note{color:var(--mute);font-size:.86rem}
    [data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_chart(fig, height: int = 370):
    fig.update_layout(
        template="simple_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#3F3439"),
        height=height,
        margin=dict(l=12, r=12, t=45, b=12),
        legend_title_text="",
    )
    fig.update_yaxes(gridcolor="#F1DEE5")
    return fig


def read_result(filename: str, **kwargs) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Berkas hasil Tahap 4 tidak ditemukan: {path}")
    return pd.read_csv(path, **kwargs)


@st.cache_resource

def load_models():
    loaded = {}
    for name, info in MODEL_INFO.items():
        path = MODELS_DIR / info["file"]
        if not path.exists():
            raise FileNotFoundError(f"Model {name} tidak ditemukan: {path}")
        loaded[name] = joblib.load(path)
    return loaded


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data.columns = data.columns.astype(str).str.strip().str.lower()

    missing = [feature for feature in FEATURES if feature not in data.columns]
    if missing:
        raise ValueError(
            "Kolom fitur belum lengkap: " + ", ".join(missing)
            + ". Gunakan dataset dengan kolom: " + ", ".join(FEATURES)
        )
    if data.empty:
        raise ValueError("Dataset tidak memiliki baris data.")

    numeric_columns = FEATURES + [
        col for col in (TARGET, "tahun") if col in data.columns
    ]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    feature_values = data[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(feature_values).all():
        raise ValueError("Kolom fitur berisi nilai kosong, teks, atau angka tidak valid.")

    if "tahun" in data.columns and data["tahun"].isna().any():
        raise ValueError("Kolom tahun memiliki nilai kosong atau bukan angka.")

    return data


def make_predictions(data: pd.DataFrame, models: dict) -> pd.DataFrame:
    output = data.copy()
    x = output[FEATURES]

    for name, info in MODEL_INFO.items():
        prediction = np.asarray(models[name].predict(x), dtype=float).reshape(-1)
        if not np.isfinite(prediction).all():
            raise ValueError(f"Prediksi dari {name} mengandung nilai tidak valid.")
        output[info["column"]] = prediction

    if "tahun" in output.columns:
        output["kelompok_data"] = np.select(
            [output["tahun"] <= TEST_YEAR - 1, output["tahun"] == TEST_YEAR],
            [f"Data latih ({TRAIN_PERIOD})", f"Data uji ({TEST_YEAR})"],
            default="Di luar periode penelitian",
        )
    return output


def calculate_metrics(predictions: pd.DataFrame):
    if not {"tahun", TARGET}.issubset(predictions.columns):
        return predictions.iloc[0:0], None

    test = predictions[
        (predictions["tahun"] == TEST_YEAR) & predictions[TARGET].notna()
    ].copy()
    if len(test) < 2:
        return test, None

    rows = []
    for name, info in MODEL_INFO.items():
        y_true = test[TARGET].to_numpy(dtype=float)
        y_pred = test[info["column"]].to_numpy(dtype=float)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R²": r2_score(y_true, y_pred),
            "Bias": float(np.mean(y_pred - y_true)),
        })
    return test, pd.DataFrame(rows)


def format_table(frame: pd.DataFrame, digits: int = 4):
    numeric = frame.select_dtypes(include=[np.number]).columns
    return frame.style.format({column: f"{{:.{digits}f}}" for column in numeric})


# ================================================================
# STATE DAN SIDEBAR
# ================================================================
for key, default in {
    "uploaded_results": None,
    "uploaded_key": None,
    "upload_error": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("### 📊 Estimasi TPT")
    st.caption("PjBL Machine Learning · Tahap 4")
    st.divider()
    st.markdown("**Masukkan dataset**")
    uploaded_file = st.file_uploader(
        "Unggah dataset CSV",
        type=["csv"],
        help="Kolom wajib: " + ", ".join(FEATURES)
        + ". Kolom tahun dan tpt diperlukan untuk evaluasi 2024.",
    )
    sample_path = DATA_DIR / "dataset_TPT_2020_2024.csv"
    if st.button("Gunakan dataset penelitian", use_container_width=True):
        if sample_path.exists():
            sample_bytes = sample_path.read_bytes()
            sample_key = hashlib.md5(sample_bytes).hexdigest()
            try:
                sample_data = validate_dataset(pd.read_csv(sample_path))
                with st.spinner("Menghitung prediksi dengan model Tahap 4..."):
                    st.session_state.uploaded_results = make_predictions(sample_data, load_models())
                st.session_state.uploaded_key = sample_key
                st.session_state.upload_error = None
            except Exception as exc:
                st.session_state.upload_error = str(exc)
        else:
            st.session_state.upload_error = "Dataset contoh tidak ditemukan di assets/data."

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        current_key = hashlib.md5(raw_bytes).hexdigest()
        if current_key != st.session_state.uploaded_key:
            try:
                source_data = validate_dataset(pd.read_csv(uploaded_file))
                with st.spinner("Menghitung prediksi dengan model Tahap 4..."):
                    st.session_state.uploaded_results = make_predictions(source_data, load_models())
                st.session_state.uploaded_key = current_key
                st.session_state.upload_error = None
            except Exception as exc:
                st.session_state.uploaded_results = None
                st.session_state.uploaded_key = current_key
                st.session_state.upload_error = str(exc)

    if st.session_state.upload_error:
        st.error(st.session_state.upload_error)
    elif st.session_state.uploaded_results is not None:
        st.success("Dataset berhasil diproses.")
        st.metric("Jumlah baris", f"{len(st.session_state.uploaded_results):,}")
    else:
        st.info("Unggah CSV atau klik tombol untuk memakai dataset penelitian.")

    st.divider()
    st.markdown("**Model tersimpan**")
    st.caption("MLP-A · model utama")
    st.caption("Linear Regression · baseline")
    st.caption("Random Forest · pembanding")
    st.caption("MLP-B · eksperimen post-hoc")
    st.divider()
    st.caption(f"Periode latih: {TRAIN_PERIOD}")
    st.caption(f"Tahun uji: {TEST_YEAR} · seed utama: {SEED}")

# ================================================================
# HEADER DAN NAVIGASI
# ================================================================
st.markdown(
    f"""<div class="hero">
      <h1>Estimasi Tingkat Pengangguran Terbuka</h1>
      <p>Estimasi TPT kabupaten/kota Indonesia menggunakan enam indikator sosial-ekonomi.
      MLP-A menjadi metode utama, dengan Linear Regression dan Random Forest sebagai pembanding.
      MLP-B ditampilkan terpisah sebagai eksperimen tambahan post-hoc.</p>
      <span class="pill">BPS 2020–2024</span>
      <span class="pill">514 kabupaten/kota</span>
      <span class="pill">6 indikator</span>
      <span class="pill">MLP-A sebagai model utama</span>
    </div>""",
    unsafe_allow_html=True,
)

tab_est, tab_eval, tab_result, tab_about = st.tabs(
    ["Estimasi", "Evaluasi 2024", "Hasil Tahap 4", "Tentang"]
)
current_results = st.session_state.uploaded_results

# ================================================================
# TAB 1 — ESTIMASI
# ================================================================
with tab_est:
    st.subheader("Hasil estimasi TPT")
    if current_results is None:
        st.info("Unggah dataset CSV di sidebar atau gunakan dataset penelitian.")
        st.markdown("**Enam indikator yang dibutuhkan**")
        columns = st.columns(3)
        for index, feature in enumerate(FEATURES):
            short, full, unit, _ = FEATURE_INFO[feature]
            columns[index % 3].markdown(
                f'<div class="info-card"><b>{short}</b><span>{full}</span><span>({unit})</span></div>',
                unsafe_allow_html=True,
            )
        st.caption("Kolom tambahan yang dikenali: provinsi, wilayah, tahun, dan tpt aktual.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah data", f"{len(current_results):,}")
        c2.metric("Jumlah fitur", str(len(FEATURES)))
        c3.metric("Tahun uji penelitian", str(TEST_YEAR))

        if "kelompok_data" in current_results.columns:
            choices = ["Semua"] + sorted(current_results["kelompok_data"].dropna().unique().tolist())
            selected_group = st.selectbox("Filter periode data", choices)
            displayed = current_results if selected_group == "Semua" else current_results[current_results["kelompok_data"] == selected_group]
        else:
            displayed = current_results

        display_columns = [
            col for col in [
                "provinsi", "wilayah", "tahun", "kelompok_data", "tpt",
                "prediksi_mlp_a", "prediksi_lr", "prediksi_rf", "prediksi_mlp_b",
            ] if col in displayed.columns
        ]
        st.dataframe(
            displayed[display_columns].round(3),
            hide_index=True,
            use_container_width=True,
            column_config={
                "provinsi": "Provinsi",
                "wilayah": "Kabupaten/Kota",
                "tahun": "Tahun",
                "kelompok_data": "Kelompok data",
                "tpt": "TPT aktual (%)",
                "prediksi_mlp_a": "MLP-A utama (%)",
                "prediksi_lr": "Linear Regression (%)",
                "prediksi_rf": "Random Forest (%)",
                "prediksi_mlp_b": "MLP-B post-hoc (%)",
            },
        )
        st.caption(
            "MLP-A adalah model utama. MLP-B merupakan eksperimen post-hoc. "
            "Prediksi pada data latih bukan ukuran kinerja generalisasi; gunakan data uji 2024 untuk evaluasi."
        )
        st.download_button(
            "Unduh hasil estimasi (CSV)",
            current_results.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_estimasi_TPT_tahap4.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ================================================================
# TAB 2 — EVALUASI ULANG DATA YANG DIUNGGAH
# ================================================================
with tab_eval:
    st.subheader("Evaluasi model pada data tahun 2024")
    st.write(
        "Bagian ini menghitung ulang metrik dari prediksi model tersimpan terhadap "
        "TPT aktual pada dataset yang sedang dimuat. Angkanya dapat berbeda dari "
        "ringkasan eksperimen resmi karena model tersimpan merupakan satu artefak/seed."
    )
    if current_results is None:
        st.info("Muat dataset terlebih dahulu melalui sidebar.")
    else:
        test_data, metrics = calculate_metrics(current_results)
        if metrics is None:
            st.warning(
                "Evaluasi tidak dapat dihitung. Dataset harus memiliki kolom 'tahun' dan 'tpt', "
                f"serta minimal dua baris data tahun {TEST_YEAR} dengan TPT aktual."
            )
        else:
            st.caption(
                f"Dihitung dari {len(test_data):,} baris tahun {TEST_YEAR} menggunakan "
                "artefak model yang tersedia di folder models/."
            )
            st.dataframe(format_table(metrics), hide_index=True, use_container_width=True)

            primary = metrics[metrics["Model"] == "MLP-A (utama)"]
            if not primary.empty:
                row = primary.iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("MLP-A · MAE", f"{row['MAE']:.4f}")
                m2.metric("MLP-A · RMSE", f"{row['RMSE']:.4f}")
                m3.metric("MLP-A · R²", f"{row['R²']:.4f}")

            st.markdown("**Perbandingan RMSE berdasarkan dataset yang dimuat**")
            chart = px.bar(
                metrics,
                x="Model",
                y="RMSE",
                color="Model",
                text_auto=".3f",
                color_discrete_map={name: info["color"] for name, info in MODEL_INFO.items()},
            )
            chart.update_layout(showlegend=False, xaxis_title="Model", yaxis_title="RMSE")
            st.plotly_chart(style_chart(chart), use_container_width=True)

            chosen_model = st.selectbox(
                "Model untuk melihat hubungan aktual dan prediksi",
                list(MODEL_INFO.keys()),
                index=0,
            )
            chosen_column = MODEL_INFO[chosen_model]["column"]
            scatter = px.scatter(
                test_data,
                x=TARGET,
                y=chosen_column,
                opacity=0.65,
                color_discrete_sequence=[MODEL_INFO[chosen_model]["color"]],
                labels={TARGET: "TPT aktual (%)", chosen_column: "TPT prediksi (%)"},
                title=f"TPT aktual dan prediksi — {chosen_model}",
            )
            upper = float(max(test_data[TARGET].max(), test_data[chosen_column].max()))
            scatter.add_shape(
                type="line", x0=0, y0=0, x1=upper, y1=upper,
                line=dict(color="#85777E", dash="dash"),
            )
            st.plotly_chart(style_chart(scatter), use_container_width=True)

            residual_frame = pd.DataFrame({
                "Residual (prediksi − aktual)": test_data[chosen_column] - test_data[TARGET]
            })
            hist = px.histogram(
                residual_frame,
                x="Residual (prediksi − aktual)",
                nbins=35,
                color_discrete_sequence=[MODEL_INFO[chosen_model]["color"]],
                title=f"Distribusi residual — {chosen_model}",
            )
            hist.add_vline(x=0, line_dash="dash", line_color="#85777E")
            st.plotly_chart(style_chart(hist, 310), use_container_width=True)

            st.info(
                "Catatan: tabel di atas adalah evaluasi ulang dari dataset yang dimuat. "
                "Untuk angka eksperimen resmi Tahap 4 (termasuk rata-rata 10 seed dan GroupKFold), "
                "buka tab 'Hasil Tahap 4'."
            )

            # Rekomendasi dihitung dari metrik pada dataset 2024 yang sedang dimuat.
            # MAE dan RMSE terbaik adalah yang paling kecil, sedangkan R² terbaik
            # adalah yang paling besar. Rata-rata peringkat dipakai agar ketiganya
            # dipertimbangkan secara seimbang tanpa mencampur skala metrik.
            ranked_metrics = metrics.copy()
            ranked_metrics["Peringkat MAE"] = ranked_metrics["MAE"].rank(
                ascending=True, method="average"
            )
            ranked_metrics["Peringkat RMSE"] = ranked_metrics["RMSE"].rank(
                ascending=True, method="average"
            )
            ranked_metrics["Peringkat R²"] = ranked_metrics["R²"].rank(
                ascending=False, method="average"
            )
            ranked_metrics["Skor peringkat"] = ranked_metrics[
                ["Peringkat MAE", "Peringkat RMSE", "Peringkat R²"]
            ].mean(axis=1)

            best_row = ranked_metrics.sort_values(
                ["Skor peringkat", "MAE", "RMSE"],
                ascending=[True, True, True],
            ).iloc[0]

            st.info(
                f"**Catatan rekomendasi:** Berdasarkan evaluasi pada data tahun {TEST_YEAR} "
                f"yang sedang dimuat, metode dengan hasil paling baik secara keseluruhan "
                f"adalah **{best_row['Model']}**. Pemilihan ini mempertimbangkan tiga metrik "
                f"secara seimbang: MAE sebesar **{best_row['MAE']:.4f}**, "
                f"RMSE sebesar **{best_row['RMSE']:.4f}**, dan R² sebesar "
                f"**{best_row['R²']:.4f}**. MAE dan RMSE yang lebih kecil serta R² "
                f"yang lebih besar menunjukkan hasil prediksi yang lebih baik. "
                f"Rekomendasi ini berlaku untuk dataset evaluasi yang sedang digunakan, "
                f"dan tidak otomatis menjadi kesimpulan untuk dataset lain."
            )

# ================================================================
# TAB 3 — HASIL EKSPERIMEN RESMI TAHAP 4
# ================================================================
with tab_result:
    st.subheader("Ringkasan eksperimen Tahap 4")
    st.write(
        "Tabel dan grafik pada halaman ini membaca hasil yang sudah tersimpan dari eksperimen Tahap 4. "
        "Halaman ini tidak menjalankan ulang eksperimen notebook."
    )

    try:
        summary = read_result("ringkasan_akhir.csv")
        test_view = summary[["Model", "uji2024_MAE", "uji2024_RMSE", "uji2024_R2"]].rename(columns={
            "uji2024_MAE": "MAE",
            "uji2024_RMSE": "RMSE",
            "uji2024_R2": "R²",
        })
        group_view = summary[["Model", "groupkfold_MAE", "groupkfold_RMSE", "groupkfold_R2"]].rename(columns={
            "groupkfold_MAE": "MAE",
            "groupkfold_RMSE": "RMSE",
            "groupkfold_R2": "R²",
        })

        st.markdown("#### A. Pengujian tahun 2024")
        st.caption(
            "Skema utama: model dilatih menggunakan data 2020–2023 dan diuji pada 514 wilayah tahun 2024. "
            "MLP dan Random Forest merupakan rata-rata 10 seed (42–51)."
        )
        st.dataframe(format_table(test_view), hide_index=True, use_container_width=True)

        st.markdown("#### B. Validasi GroupKFold")
        st.caption(
            "Validasi silang 5 lipatan berdasarkan wilayah. Nilai MLP dan Random Forest diringkas dari 10 seed."
        )
        st.dataframe(format_table(group_view), hide_index=True, use_container_width=True)

        st.markdown("#### C. MLP-A dan MLP-B")
        mlp_compare = read_result("perbandingan_mlp_a_b.csv", index_col=0).reset_index(names="Eksperimen")
        st.dataframe(mlp_compare, hide_index=True, use_container_width=True)
        st.caption(
            "MLP-A adalah hasil utama (tuning GroupKFold). MLP-B menggunakan tuning temporal dan berstatus post-hoc; "
            "hasil MLP-B tidak menggantikan hasil utama penelitian."
        )

        st.markdown("#### D. Grafik dan analisis Tahap 4")
        image_captions = [
            ("01_perbandingan_model_uji2024.png", "Perbandingan model pada pengujian 2024"),
            ("02_analisis_residual_mlp.png", "Analisis residual MLP-A"),
            ("03_kurva_loss_mlp.png", "Kurva loss MLP-A"),
            ("04_pentingnya_fitur.png", "Pentingnya fitur"),
        ]
        for start in range(0, len(image_captions), 2):
            left, right = st.columns(2)
            for column, (filename, caption) in zip((left, right), image_captions[start:start + 2]):
                image_path = FIGURES_DIR / filename
                if image_path.exists():
                    column.image(str(image_path), caption=caption, use_container_width=True)
                else:
                    column.warning(f"Gambar belum ditemukan: {filename}")

        with st.expander("Lihat analisis tambahan Tahap 4"):
            extra_options = {
                "Backtesting per tahun": "backtest_per_tahun.csv",
                "Diagnosis overfitting": "diagnosis_overfitting.csv",
                "Pentingnya fitur": "pentingnya_fitur.csv",
                "Uji sensitivitas": "uji_sensitivitas.csv",
                "Kesalahan terbesar MLP": "kesalahan_terbesar_mlp.csv",
                "Pembanding persistensi": "pembanding_persistensi.csv",
                "Dekomposisi bias": "dekomposisi_bias_uji2024.csv",
                "Tuning MLP-A (GroupKFold)": "tuning_mlp_cv.csv",
                "Tuning MLP-B (temporal, post-hoc)": "tuning_mlp_temporal.csv",
            }
            selected_extra = st.selectbox("Pilih hasil analisis", list(extra_options))
            extra_data = read_result(extra_options[selected_extra])
            st.dataframe(extra_data, hide_index=True, use_container_width=True)

    except FileNotFoundError as exc:
        st.error(str(exc))

# ================================================================
# TAB 4 — TENTANG PENELITIAN
# ================================================================
with tab_about:
    st.subheader("Tentang proyek")
    st.markdown(
        f"""
**Tujuan.** Mengestimasi Tingkat Pengangguran Terbuka (TPT) kabupaten/kota di Indonesia
berdasarkan enam indikator sosial-ekonomi dari data BPS.

**Dataset.** 514 kabupaten/kota pada periode 2020–2024, sebanyak 2.570 baris.

**Fitur masukan.** AHH, HLS, RLS, P0, JPM, dan PPK. Target prediksi adalah TPT dalam persen.

**Pembagian data utama.** Data {TRAIN_PERIOD} digunakan untuk pelatihan dan data {TEST_YEAR}
untuk pengujian. Proses penskalaan berada di dalam pipeline model.

**Model penelitian.**
- **MLP-A:** model utama penelitian, dengan konfigurasi dari `models/konfigurasi.json`.
- **Linear Regression:** baseline.
- **Ridge:** model pembanding pada tabel hasil eksperimen; artefak prediksi Ridge tidak disertakan di folder models.
- **Random Forest:** model pembanding.
- **Dummy:** baseline sederhana pada hasil eksperimen.
- **MLP-B:** eksperimen tuning temporal tambahan berstatus post-hoc.

**Cara membaca hasil.** MAE dan RMSE yang lebih kecil menunjukkan kesalahan prediksi lebih rendah.
Nilai R² yang lebih tinggi menunjukkan kemampuan penjelasan variasi target yang lebih baik.
Hasil estimasi merupakan keluaran model penelitian dan bukan pengganti angka resmi BPS.

**Versi lingkungan penelitian:** Python {CONFIG.get('versi', {}).get('python', '-')},
scikit-learn {CONFIG.get('versi', {}).get('scikit-learn', '-')},
NumPy {CONFIG.get('versi', {}).get('numpy', '-')},
pandas {CONFIG.get('versi', {}).get('pandas', '-')}.

Sumber data: Badan Pusat Statistik (BPS), https://www.bps.go.id.
"""
    )
