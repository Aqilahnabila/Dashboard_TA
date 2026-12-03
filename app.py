# ============================================================
# DASHBOARD FORECASTING INFLASI INDONESIA
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import pickle
import json

st.set_page_config(
    page_title="Dashboard Forecasting Inflasi Indonesia", layout="wide", page_icon="📈"
)


# ============================================================
# 1. HYPERPARAMETER FINAL (HASIL TUNING DI COLAB)
# ============================================================
VAR_MODEL_PATH = "var_inflation.pkl"
VAR_META_PATH = "var_inflation_meta.json"

VAR_ENDOG_COLS = ["d_log_oil", "d_log_exchange_rate", "inflation"]

VAR_TARGET = "inflation"

MONTHS_ID = [
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
]


# ============================================================
# 2. PARSER UNTUK FILE SUMBER MENTAH (RAW SOURCE FILES)
# ============================================================


def parse_oil_file(file) -> pd.DataFrame:
    """Format FRED: observation_date dan POILBREUSDM; menerima CSV/XLSX."""
    file.seek(0)
    if file.name.lower().endswith(".csv"):
        df = pd.read_csv(file)
    elif file.name.lower().endswith(".xlsx"):
        df = pd.read_excel(file)
    else:
        raise ValueError(f"Format file oil tidak didukung: {file.name}")
    date_col = [c for c in df.columns if "date" in c.lower()]
    val_col = [c for c in df.columns if c not in date_col]
    if not date_col or not val_col:
        raise ValueError(
            "Format kolom file oil tidak dikenali. "
            "Diharapkan ada kolom tanggal & kolom nilai (mis. POILBREUSDM)."
        )
    date_col, val_col = date_col[0], val_col[0]
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(df[date_col]),
            "oil": pd.to_numeric(df[val_col], errors="coerce"),
        }
    )
    out["Date"] = out["Date"].dt.to_period("M").dt.to_timestamp()
    return out.dropna().groupby("Date", as_index=False)["oil"].mean()


def parse_kurs_file(file):
    """
    Membaca data kurs BI/JISDOR dari CSV atau XLSX.
    Mendukung variasi nama kolom tanggal dan kurs serta format angka
    Indonesia maupun internasional.
    """
    file.seek(0)

    # --------------------------------------------------------
    # MEMBACA FILE
    # --------------------------------------------------------
    if file.name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(file)
        except UnicodeDecodeError:
            file.seek(0)
            df = pd.read_csv(file, encoding="latin1")

    elif file.name.lower().endswith(".xlsx"):
        raw = pd.read_excel(file, header=None)
        header_row = None

        for i in range(min(20, len(raw))):
            row_values = [str(x).strip().lower() for x in raw.iloc[i].values]

            if any(x in ["date", "tanggal"] for x in row_values):
                header_row = i
                break

        if header_row is None:
            raise ValueError(
                "Header tanggal tidak ditemukan dalam 20 baris pertama "
                "file Excel. Periksa format file JISDOR."
            )

        file.seek(0)
        df = pd.read_excel(file, header=header_row)

    else:
        raise ValueError(f"Format file kurs tidak didukung: {file.name}")

    # --------------------------------------------------------
    # MEMBERSIHKAN NAMA KOLOM
    # --------------------------------------------------------
    df.columns = (
        df.columns.astype(str)
        .str.replace("\\ufeff", "", regex=False)
        .str.strip()
        .str.lower()
    )

    # --------------------------------------------------------
    # MENCARI KOLOM TANGGAL DAN KURS
    # --------------------------------------------------------
    date_col = next(
        (col for col in df.columns if col in ["date", "tanggal"]),
        None,
    )

    kurs_col = next(
        (
            col
            for col in df.columns
            if col
            in [
                "exchange rates",
                "exchange rate",
                "exchange_rate",
                "kurs",
                "nilai tukar",
            ]
        ),
        None,
    )

    if date_col is None:
        raise ValueError(
            f"Kolom tanggal tidak ditemukan. Kolom terbaca: {df.columns.tolist()}"
        )

    if kurs_col is None:
        raise ValueError(
            f"Kolom kurs tidak ditemukan. Kolom terbaca: {df.columns.tolist()}"
        )

    # --------------------------------------------------------
    # KONVERSI ANGKA KURS
    # --------------------------------------------------------
    def parse_number(value):
        if pd.isna(value):
            return np.nan

        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)

        s = str(value).strip()
        s = s.replace("Rp", "").replace("rp", "")
        s = s.replace(" ", "")

        if not s:
            return np.nan

        if "," in s and "." in s:
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")

        elif "," in s:
            bagian = s.split(",")
            if len(bagian[-1]) in [1, 2]:
                s = s.replace(",", ".")
            else:
                s = s.replace(",", "")

        elif "." in s:
            bagian = s.split(".")
            if len(bagian[-1]) not in [1, 2]:
                s = s.replace(".", "")

        return pd.to_numeric(s, errors="coerce")

    result = df[[date_col, kurs_col]].copy()
    result.columns = ["Date", "exchange_rate"]

    result["Date"] = pd.to_datetime(
        result["Date"],
        errors="coerce",
        dayfirst=True,
    )

    result["exchange_rate"] = result["exchange_rate"].apply(parse_number)
    result = result.dropna(subset=["Date", "exchange_rate"])
    result = result[result["exchange_rate"] > 0].copy()

    # --------------------------------------------------------
    # AGREGASI MENJADI RATA-RATA BULANAN
    # --------------------------------------------------------
    result["Date"] = result["Date"].dt.to_period("M").dt.to_timestamp()

    result = (
        result.groupby("Date", as_index=False)["exchange_rate"]
        .mean()
        .sort_values("Date")
    )

    if result.empty:
        raise ValueError(
            "Data kurs tidak berhasil dibaca. Periksa isi kolom tanggal "
            "dan nilai kurs pada file."
        )

    return result


def parse_inflasi_file(file) -> pd.DataFrame:
    """Format asli BPS: tabel lebar per kota x bulan, 1 file = 1 tahun. Ambil baris INDONESIA; menerima CSV/XLSX."""
    file.seek(0)
    if file.name.lower().endswith(".csv"):
        raw = pd.read_csv(file, header=None)
    elif file.name.lower().endswith(".xlsx"):
        raw = pd.read_excel(file, header=None)
    else:
        raise ValueError(f"Format file inflasi tidak didukung: {file.name}")

    year, year_row = None, None
    for i in range(min(10, len(raw))):
        for v in raw.iloc[i]:
            s = str(v).strip()
            if s.isdigit() and len(s) == 4 and 2000 < int(s) < 2100:
                year, year_row = int(s), i
                break
        if year:
            break
    if year is None:
        raise ValueError(
            "Tahun tidak ditemukan di file inflasi. Pastikan format sesuai unduhan BPS asli."
        )

    header_vals = [str(v).strip() for v in raw.iloc[year_row + 1].tolist()]

    indo_row = None
    for i in range(year_row + 2, len(raw)):
        if str(raw.iloc[i, 0]).strip().upper() == "INDONESIA":
            indo_row = i
            break
    if indo_row is None:
        raise ValueError("Baris 'INDONESIA' tidak ditemukan di file inflasi.")

    result = []
    for m_idx, m_name in enumerate(MONTHS_ID):
        matches = [j for j, v in enumerate(header_vals) if v == m_name]
        if not matches:
            continue
        try:
            val = float(str(raw.iloc[indo_row, matches[0]]).replace(",", "."))
        except (ValueError, TypeError):
            continue
        result.append(
            {"Date": pd.Timestamp(year=year, month=m_idx + 1, day=1), "inflation": val}
        )

    return pd.DataFrame(result)


def merge_updates(base_df: pd.DataFrame, updates: dict) -> pd.DataFrame:
    """Gabungkan data baru (dict berisi DataFrame per kolom) ke data historis dasar.
    Bulan yang sudah ada akan ditimpa (update), bulan baru akan ditambahkan."""
    combined = base_df.copy()
    for col, new_df in updates.items():
        if new_df is None or len(new_df) == 0:
            continue
        new_df = new_df.set_index("Date")
        for date, row in new_df.iterrows():
            combined.loc[date, col] = row[col]
    for col in ["oil", "exchange_rate", "inflation"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    return combined.sort_index()


# ============================================================
# 3. FEATURE ENGINEERING (SAMA PERSIS DENGAN NOTEBOOK)
# ============================================================


def build_data_model(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    for col in ["oil", "exchange_rate", "inflation"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    if (d[["oil", "exchange_rate"]] <= 0).any().any():
        raise ValueError(
            "Harga minyak dan nilai tukar harus lebih besar dari nol "
            "karena keduanya ditransformasikan menggunakan logaritma."
        )

    # Transformasi logaritma
    d["log_oil"] = np.log(d["oil"])
    d["log_exchange_rate"] = np.log(d["exchange_rate"])

    # Differencing pertama pada variabel log
    d["d_log_oil"] = d["log_oil"].diff()
    d["d_log_exchange_rate"] = d["log_exchange_rate"].diff()

    # Inflasi tetap dalam level
    return d[["d_log_oil", "d_log_exchange_rate", "inflation"]].dropna()


# ============================================================
# MODEL PKL
# ============================================================


@st.cache_resource
def load_models():

    with open(VAR_MODEL_PATH, "rb") as f:
        model_inflation = pickle.load(f)

    with open(VAR_META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return {"inflation": model_inflation, "metadata": metadata}


def forecast_with_models(data_model: pd.DataFrame, models, n_future: int):

    model_var = models["inflation"]
    metadata = models["metadata"]

    endog_cols = metadata["endog_cols"]
    target_col = metadata["target"]

    # Pastikan metadata sesuai dengan model terbaru
    if endog_cols != VAR_ENDOG_COLS:
        raise ValueError(
            "Variabel pada metadata model tidak sesuai. "
            "Model harus menggunakan d_log_oil, "
            "d_log_exchange_rate, dan inflation. "
            "Periksa kembali file model dan metadata."
        )

    if target_col != VAR_TARGET:
        raise ValueError("Target model tidak sesuai dengan konfigurasi dashboard.")

    # Ambil variabel sesuai urutan ketika model diestimasi
    history = data_model[endog_cols].copy()

    history.index = pd.to_datetime(history.index)
    history = history.sort_index()

    if history.empty:
        raise ValueError("Data historis kosong.")

    # Memastikan periode bulanan lengkap dan berurutan
    expected_index = pd.date_range(
        start=history.index.min(), end=history.index.max(), freq="MS"
    )

    if not history.index.equals(expected_index):
        raise ValueError(
            "Terdapat bulan yang belum tersedia atau hilang "
            "pada data hasil transformasi. "
            "Lengkapi data ketiga variabel sebelum forecasting."
        )

    if history.isna().any().any():
        raise ValueError(
            "Data historis tidak lengkap. " "Periksa kembali kelengkapan data bulanan."
        )

    if not np.isfinite(history.to_numpy(dtype=float)).all():
        raise ValueError("Data historis mengandung nilai tidak valid.")

    if n_future < 1:
        raise ValueError("Horizon forecasting minimal 1 bulan.")

    # Mengambil lag model VAR
    k = int(model_var.k_ar)

    if len(history) < k:
        raise ValueError("Data historis tidak mencukupi untuk lag VAR.")

    # Mengambil k observasi terakhir
    lag_input = history.to_numpy(dtype=float)[-k:]

    # Forecast rekursif untuk seluruh variabel endogen
    forecast_result = model_var.forecast(y=lag_input, steps=int(n_future))

    # Mengambil posisi variabel inflasi
    target_idx = endog_cols.index(target_col)

    forecast_inflasi = forecast_result[:, target_idx]

    # Membentuk tanggal forecast
    future_dates = pd.date_range(
        start=history.index[-1] + pd.offsets.MonthBegin(1),
        periods=int(n_future),
        freq="MS",
    )

    # Format output tetap sama agar bagian dashboard lain
    # tidak perlu diubah
    forecast_df = pd.DataFrame(
        {"Forecast Inflasi (%)": forecast_inflasi}, index=future_dates
    )

    return forecast_df


# ============================================================
# 6. LOAD Master DATA HISTORIS DARI CSV
# ============================================================

MASTER_PATH = "master_data.csv"


@st.cache_data
def load_master_data():
    try:
        hist = pd.read_csv(MASTER_PATH, parse_dates=["Date"], index_col="Date")

        for col in ["oil", "exchange_rate", "inflation"]:
            if col not in hist.columns:
                hist[col] = np.nan

        return hist.sort_index()

    except FileNotFoundError:
        return None


hist_base = load_master_data()


def save_master_data(df):
    save_df = df.copy()
    save_df = save_df.reset_index()

    save_df["Date"] = pd.to_datetime(save_df["Date"])

    save_df.to_csv(MASTER_PATH, index=False)

    st.cache_data.clear()


# ============================================================
# 7. UI — SIDEBAR: UPDATE / SIMPAN DATA
# ============================================================

st.sidebar.title("⚙️ Data Dashboard")

if hist_base is None:
    st.sidebar.warning(
        "Belum ada master_data.csv. " "Silakan upload data awal atau input manual."
    )
else:
    st.sidebar.success(f"Master data tersedia: {len(hist_base)} observasi")

mode = st.sidebar.radio(
    "Metode input data:",
    ["Tidak ada update", "Upload CSV/XLSX sumber asli", "Input manual per bulan"],
)

updates = {"oil": None, "exchange_rate": None, "inflation": None}


# ------------------------------------------------------------
# UPLOAD FILE SUMBER ASLI
# ------------------------------------------------------------

if mode == "Upload CSV/XLSX sumber asli":

    st.sidebar.markdown("**Oil (FRED POILBREUSDM)**")
    f_oil = st.sidebar.file_uploader(
        "Data Oil (CSV/XLSX)",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
        key="oil",
    )
    if f_oil:
        st.sidebar.markdown("**File oil yang dipilih:**")
        for i, file in enumerate(f_oil, 1):
            st.sidebar.markdown(f"{i}. 📄 `{file.name}`")

    st.sidebar.markdown("**Kurs (BI Jisdor)**")
    f_kurs = st.sidebar.file_uploader(
        "Data Kurs (CSV/XLSX)",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
        key="kurs",
    )
    if f_kurs:
        st.sidebar.markdown("**File kurs yang dipilih:**")
        for i, file in enumerate(f_kurs, 1):
            st.sidebar.markdown(f"{i}. 📄 `{file.name}`")

    st.sidebar.markdown("**Inflasi (BPS)**")
    f_inf = st.sidebar.file_uploader(
        "Data Inflasi (CSV/XLSX)",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
        key="inf",
    )
    if f_inf:
        st.sidebar.markdown("**File inflasi yang dipilih:**")
        for i, file in enumerate(f_inf, 1):
            st.sidebar.markdown(f"{i}. 📄 `{file.name}`")

    try:

        if f_oil:
            oil_parts = []

            for file in f_oil:
                parsed = parse_oil_file(file)
                oil_parts.append(parsed)

            if oil_parts:
                updates["oil"] = (
                    pd.concat(oil_parts, ignore_index=True)
                    .groupby("Date", as_index=False)["oil"]
                    .mean()
                )

        st.sidebar.success(
            f"Oil: {len(f_oil) if f_oil is not None else 0} file berhasil dibaca"
        )

        if f_kurs:
            kurs_parts = []

            for file in f_kurs:
                parsed = parse_kurs_file(file)
                kurs_parts.append(parsed)

            if kurs_parts:
                updates["exchange_rate"] = (
                    pd.concat(kurs_parts, ignore_index=True)
                    .groupby("Date", as_index=False)["exchange_rate"]
                    .mean()
                )
        st.sidebar.success(
            f"Kurs: {len(f_kurs) if f_kurs is not None else 0} file berhasil dibaca"
        )

        if f_inf:
            inf_parts = []

            for file in f_inf:
                parsed = parse_inflasi_file(file)
                inf_parts.append(parsed)

            if inf_parts:
                updates["inflation"] = (
                    pd.concat(inf_parts, ignore_index=True)
                    .groupby("Date", as_index=False)["inflation"]
                    .mean()
                )

        st.sidebar.success(
            f"Inflasi: {len(f_inf) if f_inf is not None else 0} file berhasil dibaca"
        )

    except ValueError as e:
        st.sidebar.error(f"Gagal membaca file: {e}")


# ------------------------------------------------------------
# INPUT MANUAL
# ------------------------------------------------------------

elif mode == "Input manual per bulan":

    c1, c2 = st.sidebar.columns(2)

    bulan = c1.selectbox(
        "Bulan", list(range(1, 13)), format_func=lambda m: MONTHS_ID[m - 1]
    )

    tahun = c2.number_input("Tahun", min_value=2016, max_value=2100, value=2026, step=1)

    oil_val = st.sidebar.number_input(
        "Harga Oil (USD/barrel)",
        min_value=0.01,
        value=0.01,
        step=0.01,
        format="%.2f",
        help="Masukkan harga minyak positif dalam USD per barrel.",
    )

    kurs_val = st.sidebar.number_input(
        "Kurs Rata-rata (Rp)",
        min_value=0.01,
        value=0.01,
        step=1.0,
        format="%.2f",
        help="Masukkan nilai tukar positif Rupiah per 1 USD.",
    )

    inf_val = st.sidebar.number_input(
        "Inflasi M-to-M (%)", value=0.0, step=0.01, format="%.2f"
    )

    tanggal = pd.Timestamp(year=int(tahun), month=int(bulan), day=1)

    if st.sidebar.button("Tambahkan data bulan ini"):
        if oil_val <= 0 or kurs_val <= 0:
            st.sidebar.error(
                "Harga minyak dan nilai tukar harus lebih besar dari nol. "
                "Inflasi boleh bernilai negatif atau nol."
            )
        else:
            updates["oil"] = pd.DataFrame({"Date": [tanggal], "oil": [oil_val]})

            updates["exchange_rate"] = pd.DataFrame(
                {"Date": [tanggal], "exchange_rate": [kurs_val]}
            )

            updates["inflation"] = pd.DataFrame(
                {"Date": [tanggal], "inflation": [inf_val]}
            )

            st.sidebar.success(f"Data {MONTHS_ID[bulan - 1]} {tahun} siap disimpan.")


# ------------------------------------------------------------
# SIAPKAN DATA DASAR
# ------------------------------------------------------------

if hist_base is None:

    hist_for_merge = pd.DataFrame(columns=["oil", "exchange_rate", "inflation"])

    hist_for_merge.index = pd.DatetimeIndex([], name="Date")

else:

    hist_for_merge = hist_base.copy()


# Gabungkan data lama + data baru
combined_raw = merge_updates(hist_for_merge, updates)


# ------------------------------------------------------------
# TOMBOL SIMPAN PERMANEN
# ------------------------------------------------------------

has_update = any(v is not None and len(v) > 0 for v in updates.values())

if has_update:

    st.sidebar.markdown("---")

    # CSS tombol Simpan Permanen
    st.sidebar.markdown(
        """
        <style>
        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
            background-color: #722F37 !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            border: 1px solid #722F37 !important;
            border-radius: 9px !important;
            font-weight: 700 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] * {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }

        section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
            background-color: #B95A4A !important;
            border-color: #B95A4A !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("💾 Simpan Permanen", type="primary"):

        save_master_data(combined_raw)

        st.sidebar.success("Data berhasil disimpan ke master_data.csv")

        st.rerun()


# ------------------------------------------------------------
# FORECAST SETTINGS
# ------------------------------------------------------------

n_future = st.sidebar.slider("Forecast berapa bulan ke depan?", 1, 6, 3)


# ============================================================
# 8. HALAMAN UTAMA
# ============================================================

st.markdown(
    """
    <div class="dashboard-heading">
        <div class="dashboard-eyebrow"><span class="eyebrow-mark"></span> INDIKATOR EKONOMI INDONESIA</div>
        <h1>Dashboard Forecasting Inflasi Indonesia</h1>
        <p>Perkembangan inflasi, harga minyak dunia, nilai tukar rupiah, dan forecast inflasi.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# DATA UNTUK KARTU METRIK, GRAFIK HISTORIS, DAN FORECAST
# ------------------------------------------------------------
# Seluruh tampilan analisis memakai irisan bulan yang memiliki ketiga
# variabel sekaligus: oil, exchange_rate, dan inflation.
data_dashboard = combined_raw[["oil", "exchange_rate", "inflation"]].copy()

for col in ["oil", "exchange_rate", "inflation"]:
    data_dashboard[col] = pd.to_numeric(
        data_dashboard[col],
        errors="coerce",
    )

data_dashboard = data_dashboard.sort_index()

# Hanya gunakan bulan ketika ketiga variabel tersedia bersamaan
complete_data = data_dashboard.dropna(
    subset=["oil", "exchange_rate", "inflation"]
).copy()

# Pastikan data memiliki tanggal bulanan yang valid
complete_data = complete_data[complete_data.index.notna()].sort_index()


def latest_two_valid_values(df: pd.DataFrame, column: str):
    series = df[column].dropna().sort_index()
    if series.empty:
        raise ValueError(f"Belum tersedia data untuk variabel {column}.")
    latest_value = float(series.iloc[-1])
    latest_date = series.index[-1]
    previous_value = float(series.iloc[-2]) if len(series) >= 2 else None
    return latest_value, latest_date, previous_value


if not complete_data.empty:
    last_inflation, date_inflation, prev_inflation = latest_two_valid_values(
        complete_data, "inflation"
    )
    last_oil, date_oil, prev_oil = latest_two_valid_values(complete_data, "oil")
    last_exchange, date_exchange, prev_exchange = latest_two_valid_values(
        complete_data, "exchange_rate"
    )
else:
    last_inflation = date_inflation = prev_inflation = None
    last_oil = date_oil = prev_oil = None
    last_exchange = date_exchange = prev_exchange = None

forecast_df = None
next_forecast = None

if len(complete_data) < 13:
    st.info(
        "Data belum cukup untuk forecasting. "
        "Diperlukan minimal 13 observasi bulanan lengkap "
        "yang memiliki ketiga variabel secara bersamaan."
    )
else:
    try:
        data_model = build_data_model(complete_data)
        models = load_models()

        with st.spinner("Membuat forecast... (menggunakan data lengkap terbaru)"):
            forecast_df = forecast_with_models(data_model, models, n_future)

        next_forecast = forecast_df.iloc[0]

        st.sidebar.caption(
            "Periode terakhir yang digunakan untuk forecast: "
            f"{complete_data.index[-1].strftime('%B %Y')}"
        )
    except ValueError as e:
        st.warning(
            "Forecast belum dapat dihitung. Periksa kelengkapan periode "
            f"dan nilai data untuk ketiga variabel. Detail: {e}"
        )

st.markdown(
    """
<style>
/* ---------------------------------------------------------
   PALET WARNA: MERAH BATA, MARUN, KREM, DAN HIJAU REDUP
   --------------------------------------------------------- */
:root {
    --ink: #302B28;
    --muted: #81766E;
    --paper: #F7F4EF;
    --surface: #FFFEFC;
    --line: #E9E1D8;
    --maroon: #813B3A;
    --brick: #B95A4A;
    --terracotta: #D17A4A;
    --sage: #55796D;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}

.main .block-container {
    max-width: 1440px;
    padding-top: 2.1rem;
    padding-bottom: 3rem;
}

/* Header */
.dashboard-heading {
    padding: 1.35rem 0 1.2rem 0;
    border-bottom: 1px solid var(--line);
    margin-bottom: 1.45rem;
}
.dashboard-eyebrow {
    color: var(--brick);
    font-size: 0.72rem;
    font-weight: 750;
    letter-spacing: 0.13em;
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.55rem;
}
.eyebrow-mark {
    width: 7px;
    height: 7px;
    background: var(--terracotta);
    border-radius: 50%;
    display: inline-block;
}
.dashboard-heading h1 {
    color: var(--ink);
    font-size: clamp(1.8rem, 3vw, 2.45rem);
    line-height: 1.18;
    font-weight: 750;
    letter-spacing: -0.035em;
    margin: 0;
}
.dashboard-heading p {
    color: var(--muted);
    font-size: 0.96rem;
    margin: 0.55rem 0 0 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #F0EBE4;
    border-right: 1px solid #E4DBD1;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.25rem;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: var(--ink);
    letter-spacing: -0.02em;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: #554C46;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #FAF8F4;
    border: 1px dashed #CDBEB1;
    border-radius: 10px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--brick);
}
section[data-testid="stSidebar"] .stButton button[kind="primary"],
section[data-testid="stSidebar"] .stButton button {
    border-radius: 9px;
    font-weight: 650;
    border-color: #B95A4A;
}
section[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: var(--maroon);
    color: white;
}
section[data-testid="stSidebar"] .stButton button:hover {
    border-color: var(--brick);
    color: var(--maroon);
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-top: 3px solid var(--brick);
    border-radius: 13px;
    padding: 1.05rem 1.15rem;
    min-height: 142px;
    box-sizing: border-box;
    box-shadow: 0 3px 12px rgba(67, 49, 38, 0.045);
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricLabel"] span {
    color: #756960 !important;
    font-size: 0.84rem !important;
    font-weight: 650 !important;
    text-align: center !important;
    justify-content: center !important;
    width: 100%;
}
div[data-testid="stMetricValue"] {
    color: var(--ink);
    font-size: clamp(1.45rem, 2vw, 1.9rem);
    font-weight: 750;
    letter-spacing: -0.035em;
    text-align: center;
    justify-content: center;
    width: 100%;
}
div[data-testid="stMetricDelta"] {
    font-size: 0.76rem;
    font-weight: 600;
    text-align: center;
    justify-content: center;
    width: 100%;
}
div[data-testid="stMetricLabel"] > div,
div[data-testid="stMetricValue"] > div,
div[data-testid="stMetricDelta"] > div {
    justify-content: center;
    text-align: center;
}

/* Section headings and dividers */
h2, h3 {
    color: var(--ink);
    letter-spacing: -0.025em;
}
[data-testid="stMarkdownContainer"] h3 {
    font-weight: 720;
}
hr {
    border-color: var(--line) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #786E66;
    font-weight: 650;
    padding-top: 0.7rem;
    padding-bottom: 0.7rem;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--maroon);
}
div[data-baseweb="tab-highlight"] {
    background-color: var(--brick);
}

/* Tables */
.forecast-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    border: 1px solid var(--line);
    border-radius: 11px;
    overflow: hidden;
    background: var(--surface);
    font-size: 0.9rem;
}
.forecast-table thead th {
    background: #F0E9E1;
    color: #65584F;
    font-weight: 700;
    text-align: center !important;
    padding: 13px 12px;
    border-bottom: 1px solid var(--line);
}
.forecast-table tbody td {
    background: var(--surface);
    color: var(--ink);
    padding: 12px;
    text-align: center !important;
    border-bottom: 1px solid #F0EAE3;
}
.forecast-table tbody tr:nth-child(even) td {
    background: #FBF8F4;
}
.forecast-table tbody tr:last-child td {
    border-bottom: none;
}

/* Info/warning blocks */
div[data-testid="stAlert"] {
    border-radius: 10px;
    border: 1px solid var(--line);
}

@media (max-width: 900px) {
    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    div[data-testid="stMetric"] {
        min-height: 125px;
        padding: 0.85rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)

if not complete_data.empty:
    c1.metric(
        f"Inflasi Terakhir ({date_inflation.strftime('%b %Y')})",
        f"{last_inflation:.2f}%",
        (
            f"{last_inflation - prev_inflation:+.2f} pp vs data sebelumnya"
            if prev_inflation is not None
            else None
        ),
        delta_color="inverse",
    )

    c2.metric(
        f"Harga Minyak Mentah Terakhir ({date_oil.strftime('%b %Y')})",
        f"${last_oil:.2f}",
        (
            f"${last_oil - prev_oil:+.2f} vs data sebelumnya"
            if prev_oil is not None
            else None
        ),
        delta_color="inverse",
    )

    c3.metric(
        f"Nilai Tukar Terakhir ({date_exchange.strftime('%b %Y')})",
        f"Rp {last_exchange:,.0f}",
        (
            f"Rp {last_exchange - prev_exchange:+,.0f} vs data sebelumnya"
            if prev_exchange is not None
            else None
        ),
        delta_color="inverse",
    )
else:
    c1.metric("Inflasi Terakhir", "Belum tersedia")
    c2.metric("Harga Minyak Mentah Terakhir", "Belum tersedia")
    c3.metric("Nilai Tukar Terakhir", "Belum tersedia")

if forecast_df is not None:
    c4.metric(
        f"Prediksi Forecast Inflasi ({forecast_df.index[0].strftime('%b %Y')})",
        f"{next_forecast['Forecast Inflasi (%)']:.2f}%",
    )
else:
    c4.metric("Prediksi Forecast Inflasi", "Belum tersedia")

st.divider()


# ------------------------------------------------------------
# TEMA VISUAL GRAFIK
# ------------------------------------------------------------
def apply_chart_style(fig, height=360, yaxis_title=""):
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFEFC",
        plot_bgcolor="#FFFEFC",
        font=dict(family="Arial, sans-serif", size=12, color="#554C46"),
        margin=dict(l=18, r=22, t=28, b=18),
        hovermode="closest",
        yaxis_title=yaxis_title,
        xaxis=dict(
            showgrid=False,
            showline=True,
            linecolor="#DED4CA",
            tickfont=dict(color="#786E66"),
            title_font=dict(color="#786E66"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#EEE8E1",
            zeroline=True,
            zerolinecolor="#D8CEC4",
            tickfont=dict(color="#786E66"),
            title_font=dict(color="#786E66"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#62574F"),
        ),
        hoverlabel=dict(
            bgcolor="#302B28",
            bordercolor="#302B28",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    return fig


# ------------------------------------------------------------
# 3 CHART TIME SERIES HISTORIS
# ------------------------------------------------------------
st.subheader("Data Historis")

t1, t2, t3 = st.tabs(["Inflasi", "Harga Minyak Mentah", "Nilai Tukar"])


# ============================================================
# INFLASI
# ============================================================

with t1:

    hist_inflasi = complete_data[["inflation"]].copy()

    hist_inflasi["bulan"] = hist_inflasi.index.strftime("%B %Y")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_inflasi.index,
            y=hist_inflasi["inflation"],
            mode="lines+markers",
            name="Inflasi Aktual",
            line=dict(color="#9B4642", width=2.8),
            marker=dict(size=6, color="#B95A4A", line=dict(width=1.2, color="#FFFEFC")),
            customdata=hist_inflasi[["bulan"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Inflasi Aktual: <b>%{y:.2f}%</b>"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(fig, height=360, yaxis_title="Inflasi M-to-M (%)")

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# HARGA MINYAK MENTAH
# ============================================================

with t2:

    hist_oil = complete_data[["oil"]].copy()

    hist_oil["bulan"] = hist_oil.index.strftime("%B %Y")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_oil.index,
            y=hist_oil["oil"],
            mode="lines+markers",
            name="Harga Minyak Mentah",
            line=dict(color="#C17A3D", width=2.8),
            marker=dict(size=6, color="#D18A4D", line=dict(width=1.2, color="#FFFEFC")),
            customdata=hist_oil[["bulan"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Harga Minyak Mentah: <b>$%{y:.2f}</b>"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(fig, height=360, yaxis_title="USD per barrel")

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# NILAI TUKAR
# ============================================================

with t3:

    hist_kurs = complete_data[["exchange_rate"]].copy()

    hist_kurs["bulan"] = hist_kurs.index.strftime("%B %Y")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_kurs.index,
            y=hist_kurs["exchange_rate"],
            mode="lines+markers",
            name="Nilai Tukar",
            line=dict(color="#55796D", width=2.8),
            marker=dict(size=6, color="#6F9285", line=dict(width=1.2, color="#FFFEFC")),
            customdata=hist_kurs[["bulan"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Nilai Tukar: <b>Rp %{y:,.0f}</b>"
                "<extra></extra>"
            ),
        )
    )

    apply_chart_style(fig, height=360, yaxis_title="Rp per USD")

    st.plotly_chart(fig, use_container_width=True)


st.divider()

if forecast_df is not None:
    # ------------------------------------------------------------
    # GRAFIK FORECASTING
    # ------------------------------------------------------------
    st.subheader("Forecast Inflasi")

    # ============================================================
    # KISARAN PERKIRAAN UNTUK INFLASI
    # ============================================================

    # Data aktual 12 bulan terakhir
    recent_inflasi = complete_data["inflation"].iloc[-12:]

    # ============================================================
    # TAB FORECAST
    # ============================================================
    (f1,) = st.tabs(["Inflasi"])

    # ============================================================
    # 1. FORECAST INFLASI
    # ============================================================
    with f1:

        fig = go.Figure()

        # --------------------------------------------------------
        # Titik terakhir aktual
        # --------------------------------------------------------
        last_actual_date = recent_inflasi.index[-1]
        last_actual_value = recent_inflasi.iloc[-1]

        # --------------------------------------------------------
        # DATA AKTUAL
        # --------------------------------------------------------
        fig.add_trace(
            go.Scatter(
                x=recent_inflasi.index,
                y=recent_inflasi.values,
                mode="lines+markers",
                name="Inflasi Aktual",
                line=dict(color="#9B4642", width=2.8),
                marker=dict(
                    size=6, color="#B95A4A", line=dict(width=1.2, color="#FFFEFC")
                ),
                hovertemplate="<b>%{x|%B %Y}</b><br>"
                + "Inflasi Aktual: <b>%{y:.2f}%</b>"
                + "<extra></extra>",
            )
        )

        # --------------------------------------------------------
        # GARIS TRANSISI AKTUAL → FORECAST
        # --------------------------------------------------------
        fig.add_trace(
            go.Scatter(
                x=[last_actual_date, forecast_df.index[0]],
                y=[last_actual_value, forecast_df["Forecast Inflasi (%)"].iloc[0]],
                mode="lines",
                name="Transisi",
                line=dict(color="#8B8179", dash="dot", width=2),
                hoverinfo="skip",
                showlegend=True,
            )
        )

        # --------------------------------------------------------
        # FORECAST
        # --------------------------------------------------------
        fig.add_trace(
            go.Scatter(
                x=forecast_df.index,
                y=forecast_df["Forecast Inflasi (%)"],
                mode="lines+markers",
                name="Perkiraan Inflasi",
                line=dict(color="#D17A4A", dash="dash", width=2.8),
                marker=dict(
                    size=7, color="#D17A4A", line=dict(width=1.2, color="#FFFEFC")
                ),
                hovertemplate="<b>%{x|%B %Y}</b><br>"
                + "Perkiraan Inflasi: <b>%{y:.2f}%</b>"
                + "<extra></extra>",
            )
        )

        # --------------------------------------------------------
        # LAYOUT
        # --------------------------------------------------------
        apply_chart_style(fig, height=430, yaxis_title="Inflasi M-to-M (%)")
        fig.update_layout(hovermode="x unified")

        st.plotly_chart(fig, use_container_width=True)

    # ============================================================
    # CATATAN
    # ============================================================
    st.info(
        "ℹ️ **Catatan:** Hasil forecast merupakan perkiraan berdasarkan "
        "pola data historis. Perubahan kondisi ekonomi yang tiba-tiba, "
        "seperti perubahan harga komoditas atau nilai tukar yang besar, "
        "dapat menyebabkan hasil aktual berbeda dari perkiraan."
    )

    # ============================================================
    # TABEL HASIL FORECAST
    # ============================================================

    forecast_table = forecast_df.sort_index().copy()
    forecast_table = forecast_table[["Forecast Inflasi (%)"]]
    forecast_table.insert(0, "Bulan", forecast_table.index.strftime("%B %Y"))

    html_table = forecast_table.to_html(
        index=False,
        formatters={"Forecast Inflasi (%)": lambda x: f"{x:.2f}%"},
        classes="forecast-table",
    )

    # Tampilkan tabel
    st.markdown(html_table, unsafe_allow_html=True)

    st.divider()
else:
    st.info(
        "Grafik dan tabel forecasting akan tersedia setelah terdapat "
        "minimal 13 observasi bulanan lengkap untuk ketiga variabel."
    )
