import io
import os
import re
from urllib.parse import quote_plus
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

st.set_page_config(
    page_title="Rekomendasi Penginapan Yogyakarta",
    page_icon="🏨",
    layout="wide",
)

WEIGHT_SCENARIOS = {
    "Seimbang (40 / 35 / 25)": (0.40, 0.35, 0.25),
    "Lokasi-Prioritas (60 / 20 / 20)": (0.60, 0.20, 0.20),
    "Anggaran-Prioritas (20 / 60 / 20)": (0.20, 0.60, 0.20),
    "Kualitas-Prioritas (20 / 20 / 60)": (0.20, 0.20, 0.60),
}


def find_column(df, candidates):
    lower_map = {col.strip().lower(): col for col in df.columns}
    for cand in candidates:
        key = cand.strip().lower()
        if key in lower_map:
            return lower_map[key]
    for cand in candidates:
        key = cand.strip().lower()
        for col_lower, original in lower_map.items():
            if key in col_lower:
                return original
    return None


def parse_harga(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).strip()
    if not text:
        return np.nan
    text = re.sub(r"[^0-9.,]", "", text)
    if not text:
        return np.nan
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "." in text:
        parts = text.split(".")
        if len(parts[-1]) == 3 and len(parts) >= 2:
            text = text.replace(".", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts[-1]) == 3 and len(parts) >= 2:
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_rating(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).strip().replace(",", ".")
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return np.nan
    try:
        return float(match.group(0))
    except ValueError:
        return np.nan


def buat_link_traveloka(nama_hotel):
    query = quote_plus(f"site:traveloka.com {nama_hotel} Yogyakarta")
    return f"https://www.google.com/search?q={query}"


def buat_link_maps(nama_hotel):
    query = quote_plus(f"{nama_hotel} Yogyakarta")
    return f"https://www.google.com/maps/search/?api=1&query={query}"


def auto_detect_csv():
    keywords = ("traveloka", "penginapan", "hotel", "yogyakarta")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for name in sorted(os.listdir(base_dir)):
        lower_name = name.lower()
        if lower_name.endswith(".csv") and "sepakbola" not in lower_name:
            if any(key in lower_name for key in keywords):
                return os.path.join(base_dir, name)
    return None


@st.cache_data(show_spinner=False)
def load_and_preprocess(raw_bytes=None, file_path=None):
    if raw_bytes is not None:
        df_raw = pd.read_csv(io.BytesIO(raw_bytes))
    else:
        df_raw = pd.read_csv(file_path)

    col_id = find_column(df_raw, ["ID", "id", "hotel_id"])
    col_nama = find_column(df_raw, ["Nama Hotel", "nama_hotel", "Nama", "Hotel", "name"])
    col_harga = find_column(df_raw, ["Harga", "harga", "price", "tarif"])
    col_rating = find_column(df_raw, ["Rating Angka", "rating_angka", "Rating", "rating", "score"])
    col_predikat = find_column(df_raw, ["Predikat", "predikat", "kategori_rating"])
    col_wilayah = find_column(df_raw, ["Wilayah", "wilayah", "lokasi", "location", "area"])
    col_link = find_column(df_raw, ["Link", "link", "url", "URL"])

    missing_required = []
    if col_nama is None:
        missing_required.append("Nama Hotel")
    if col_harga is None:
        missing_required.append("Harga")
    if col_wilayah is None:
        missing_required.append("Wilayah")
    if missing_required:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing_required)
            + ". Kolom tersedia: " + ", ".join(df_raw.columns)
        )

    df = df_raw.copy()
    valid_wilayah_mask = df[col_wilayah].notna()
    df = df.loc[valid_wilayah_mask].copy()
    df["Wilayah Asli"] = df[col_wilayah].astype(str).str.strip()
    df = df.loc[
        (df["Wilayah Asli"] != "")
        & (~df["Wilayah Asli"].str.lower().isin(["nan", "none", "null"]))
    ].copy()

    df["Wilayah Utama"] = df["Wilayah Asli"].apply(lambda x: x.split(",")[0].strip())
    df["Nama Hotel"] = df[col_nama].fillna("Tanpa Nama").astype(str).str.strip()
    df["Harga"] = df[col_harga].apply(parse_harga)
    df = df.dropna(subset=["Harga"]).copy()
    df = df.loc[df["Harga"] >= 0].copy()

    if col_rating is not None:
        df["Rating Angka"] = df[col_rating].apply(parse_rating)
    else:
        df["Rating Angka"] = np.nan

    median_rating = float(df["Rating Angka"].median()) if df["Rating Angka"].notna().any() else 8.0
    df["Rating Missing"] = df["Rating Angka"].isna().astype(int)
    df["Rating Model"] = df["Rating Angka"].fillna(median_rating)
    df["Status Rating"] = np.where(df["Rating Missing"] == 1, "Imputasi Median", "Data Asli")

    if col_predikat is not None:
        df["Predikat"] = df[col_predikat].fillna("Tidak Diketahui").astype(str).str.strip()
    else:
        df["Predikat"] = "Tidak Diketahui"

    if col_id is not None:
        df["ID"] = df[col_id].astype(str)
    else:
        df["ID"] = [str(i + 1) for i in range(len(df))]

    if col_link is not None:
        df["Link"] = df[col_link].fillna("").astype(str).str.strip()
    else:
        df["Link"] = ""

    df["Link Traveloka"] = df["Nama Hotel"].apply(buat_link_traveloka)
    df["Link Maps"] = df["Nama Hotel"].apply(buat_link_maps)

    df["Harga_Log"] = np.log1p(df["Harga"])
    df = df.reset_index(drop=True)

    return df, median_rating, len(df_raw)


def build_feature_artifacts(df):
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    wilayah_mat = encoder.fit_transform(df[["Wilayah Utama"]])

    scaler_harga = StandardScaler()
    harga_mat = scaler_harga.fit_transform(df[["Harga_Log"]])

    scaler_rating = StandardScaler()
    rating_mat = scaler_rating.fit_transform(df[["Rating Model"]])

    return encoder, scaler_harga, scaler_rating, wilayah_mat, harga_mat, rating_mat


def combine_and_normalize(wilayah_mat, harga_mat, rating_mat, w_w, w_h, w_r):
    total_w = w_w + w_h + w_r
    if total_w <= 0:
        w_w, w_h, w_r = 0.40, 0.35, 0.25
    else:
        w_w, w_h, w_r = w_w / total_w, w_h / total_w, w_r / total_w

    combined = np.hstack([
        np.sqrt(w_w) * wilayah_mat,
        np.sqrt(w_h) * harga_mat,
        np.sqrt(w_r) * rating_mat,
    ])
    return normalize(combined, norm="l2", axis=1)


def compute_ild(item_matrix, indices):
    if len(indices) < 2:
        return 0.0
    sub = item_matrix[indices]
    sim = cosine_similarity(sub)
    upper = sim[np.triu_indices(len(indices), k=1)]
    return float(np.mean(1.0 - upper))


def evaluate_profile_precision(df_top, target_wilayah, max_budget, min_rating, selected_predikat):
    if len(df_top) == 0:
        return 0.0
    match = pd.Series(True, index=df_top.index)
    if target_wilayah != "Semua Wilayah":
        match &= df_top["Wilayah Utama"] == target_wilayah
    match &= df_top["Harga"] <= max_budget
    match &= df_top["Rating Model"] >= min_rating
    if selected_predikat:
        match &= df_top["Predikat"].isin(selected_predikat)
    return float(match.mean())


def rank_by_profile(
    df,
    artifacts,
    target_wilayah,
    target_budget,
    max_budget,
    target_rating,
    min_rating,
    selected_predikat,
    strict_mode,
    top_n,
    weights,
):
    encoder, scaler_harga, scaler_rating, wilayah_mat, harga_mat, rating_mat = artifacts
    w_w, w_h, w_r = weights

    item_matrix = combine_and_normalize(wilayah_mat, harga_mat, rating_mat, w_w, w_h, w_r)

    if target_wilayah == "Semua Wilayah":
        user_wilayah = np.zeros((1, wilayah_mat.shape[1]))
    else:
        user_wilayah = encoder.transform(pd.DataFrame({"Wilayah Utama": [target_wilayah]}))

    user_harga = scaler_harga.transform(pd.DataFrame({"Harga_Log": [np.log1p(target_budget)]}))
    user_rating = scaler_rating.transform(pd.DataFrame({"Rating Model": [target_rating]}))
    user_vec = combine_and_normalize(user_wilayah, user_harga, user_rating, w_w, w_h, w_r)

    scores = cosine_similarity(user_vec, item_matrix).ravel()
    result = df.copy()
    result["Skor Kemiripan"] = scores

    if strict_mode:
        mask = (result["Harga"] <= max_budget) & (result["Rating Model"] >= min_rating)
        if target_wilayah != "Semua Wilayah":
            mask &= result["Wilayah Utama"] == target_wilayah
        if selected_predikat:
            mask &= result["Predikat"].isin(selected_predikat)
        filtered = result.loc[mask].copy()
    else:
        filtered = result.copy()

    filtered = filtered.sort_values(
        by=["Skor Kemiripan", "Rating Model", "Harga"],
        ascending=[False, False, True],
    )
    top_df = filtered.head(top_n).copy()
    top_indices = top_df.index.tolist()
    precision_k = evaluate_profile_precision(
        top_df, target_wilayah, max_budget, min_rating, selected_predikat
    )
    coverage = len(top_df) / len(df) if len(df) > 0 else 0.0
    ild = compute_ild(item_matrix, top_indices)

    return top_df, len(filtered), precision_k, coverage, ild, item_matrix


def format_rupiah(value):
    return f"Rp{int(round(value)):,}".replace(",", ".")


st.title("Dashboard Sistem Rekomendasi Penginapan Yogyakarta")
st.caption(
    "Hybrid Filtering (Knowledge-Based + Weighted Content-Based Cosine Similarity) | "
    "Kelompok 13 - Universitas AMIKOM Yogyakarta"
)

with st.sidebar:
    st.header("Sumber Data")
    uploaded_file = st.file_uploader(
        "Unggah CSV Traveloka Yogyakarta",
        type=["csv"],
        help="Gunakan Traveloka Hotel Dataset Yogyakarta Indonesia (.csv).",
    )
    default_csv = auto_detect_csv()
    if uploaded_file is not None:
        st.success(f"Menggunakan file unggahan: {uploaded_file.name}")
    elif default_csv is not None:
        st.info(f"File lokal terdeteksi: {os.path.basename(default_csv)}")
    else:
        st.warning("Belum ada CSV terdeteksi. Unggah file dataset terlebih dahulu.")

if uploaded_file is None and default_csv is None:
    st.info(
        "Silakan unggah file CSV **Traveloka Hotel Dataset Yogyakarta Indonesia** lewat panel kiri, "
        "atau letakkan file `.csv` tersebut satu folder dengan file aplikasi ini."
    )
    st.markdown(
        """
        **Kolom utama yang dikenali otomatis:**
- `Nama Hotel`
- `Harga`
- `Wilayah`
- `Rating Angka` (opsional, nilai kosong otomatis diisi median)
- `Predikat` (opsional, untuk filter kualitas)
- `ID` & `Link` (opsional, metadata)
        """
    )
    st.stop()

try:
    if uploaded_file is not None:
        df, median_rating, raw_count = load_and_preprocess(raw_bytes=uploaded_file.getvalue())
    else:
        df, median_rating, raw_count = load_and_preprocess(file_path=default_csv)
except Exception as err:
    st.error(f"Gagal membaca dataset: {err}")
    st.stop()

if len(df) == 0:
    st.error("Tidak ada baris valid tersisa setelah pembersihan data.")
    st.stop()

artifacts = build_feature_artifacts(df)
daftar_wilayah = ["Semua Wilayah"] + sorted(df["Wilayah Utama"].unique().tolist())
daftar_predikat = sorted(df["Predikat"].unique().tolist())
min_price = int(np.floor(df["Harga"].min()))
max_price = int(np.ceil(df["Harga"].max()))
median_price = float(df["Harga"].median())
jml_imputasi = int(df["Rating Missing"].sum())

col_k1, col_k2, col_k3, col_k4 = st.columns(4)
col_k1.metric("Total Penginapan Bersih", f"{len(df):,}", f"dari {raw_count:,} baris awal")
col_k2.metric("Jumlah Wilayah Utama", f"{df['Wilayah Utama'].nunique()}")
col_k3.metric("Median Harga / Malam", format_rupiah(median_price))
col_k4.metric("Median Rating", f"{median_rating:.2f}", f"{jml_imputasi} rating imputasi")

tab_profil, tab_acuan, tab_eda, tab_sensitivitas = st.tabs([
    "Rekomendasi Profil",
    "Serupa Penginapan Acuan",
    "Eksplorasi Data",
    "Sensitivitas Bobot",
])

with st.sidebar:
    st.divider()
    st.header("Pengaturan Profil Pengguna")
    target_wilayah = st.selectbox("Pilih Wilayah Utama", daftar_wilayah, index=0)
    default_budget = int(min(max_price, max(min_price, round(median_price, -4))))
    if max_price > min_price:
        default_max_budget = min(max_price, max(min_price, int(np.percentile(df["Harga"], 75))))
        step_val = 50000 if (max_price - min_price) >= 50000 else max(1, (max_price - min_price) // 10)
        max_budget = st.slider(
            "Batas Maksimum Budget (Rp)",
            min_value=min_price,
            max_value=max_price,
            value=default_max_budget,
            step=step_val,
        )
        target_budget = st.number_input(
            "Target Harga Ideal (Rp)",
            min_value=min_price,
            max_value=max_price,
            value=min(default_budget, max_budget),
            step=min(25000, step_val),
        )
    else:
        max_budget = max_price
        target_budget = min_price
        st.caption(f"Seluruh penginapan memiliki harga {format_rupiah(min_price)}.")

    min_rating = st.slider("Batas Minimum Rating", 0.0, 10.0, 7.5, 0.1)
    target_rating = st.slider("Target Rating Ideal", 0.0, 10.0, max(min_rating, min(10.0, round(median_rating, 1))), 0.1)
    selected_predikat = st.multiselect("Filter Predikat (Opsional)", daftar_predikat)
    mode_label = st.radio(
        "Mode Filter Knowledge-Based",
        ["Ketat (Harus sesuai syarat)", "Fleksibel (Tampilkan terdekat)"],
        index=0,
    )
    strict_mode = mode_label.startswith("Ketat")
    max_n = max(1, min(20, len(df)))
    top_n = st.slider("Jumlah Rekomendasi (Top-N)", 1, max_n, min(10, max_n))

    st.divider()
    st.header("Skenario Bobot Fitur")
    weight_choice = st.selectbox(
        "Pilih Preset Bobot",
        list(WEIGHT_SCENARIOS.keys()) + ["Kustom"],
        index=0,
    )
    if weight_choice == "Kustom":
        w_w = st.slider("Bobot Wilayah", 0.0, 1.0, 0.40, 0.05)
        w_h = st.slider("Bobot Harga", 0.0, 1.0, 0.35, 0.05)
        w_r = st.slider("Bobot Rating", 0.0, 1.0, 0.25, 0.05)
    else:
        w_w, w_h, w_r = WEIGHT_SCENARIOS[weight_choice]
        st.caption(f"Wilayah: {w_w:.0%} | Harga: {w_h:.0%} | Rating: {w_r:.0%}")

with tab_profil:
    top_df, total_kandidat, precision_k, coverage, ild, _ = rank_by_profile(
        df=df,
        artifacts=artifacts,
        target_wilayah=target_wilayah,
        target_budget=target_budget,
        max_budget=max_budget,
        target_rating=target_rating,
        min_rating=min_rating,
        selected_predikat=selected_predikat,
        strict_mode=strict_mode,
        top_n=top_n,
        weights=(w_w, w_h, w_r),
    )

    st.subheader(f"Top-{len(top_df)} Rekomendasi Penginapan")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kandidat Lolos Filter", f"{total_kandidat:,}")
    m2.metric("Precision@K (Sesuai Syarat)", f"{precision_k * 100:.1f}%")
    m3.metric("Catalog Coverage", f"{coverage * 100:.2f}%")
    m4.metric("Intra-List Diversity", f"{ild:.3f}")

    if len(top_df) == 0:
        st.warning(
            "Tidak ada penginapan yang memenuhi semua syarat pada Mode Ketat. "
            "Coba naikkan batas budget, turunkan minimum rating, atau ubah ke Mode Fleksibel."
        )
    else:
        display_df = top_df[[
            "Nama Hotel",
            "Wilayah Utama",
            "Harga",
            "Rating Model",
            "Predikat",
            "Status Rating",
            "Skor Kemiripan",
            "Link Traveloka",
            "Link Maps",
        ]].copy()
        display_df.insert(0, "Peringkat", range(1, len(display_df) + 1))
        display_df["Harga Formatted"] = display_df["Harga"].apply(format_rupiah)
        display_df = display_df.rename(columns={"Rating Model": "Rating"})

        st.dataframe(
            display_df[[
                "Peringkat",
                "Nama Hotel",
                "Wilayah Utama",
                "Harga Formatted",
                "Rating",
                "Predikat",
                "Status Rating",
                "Skor Kemiripan",
                "Link Traveloka",
                "Link Maps",
            ]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Harga Formatted": st.column_config.TextColumn("Harga / Malam"),
                "Rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                "Skor Kemiripan": st.column_config.ProgressColumn(
                    "Skor Kemiripan",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "Link Traveloka": st.column_config.LinkColumn("Traveloka", display_text="Cari di Traveloka"),
                "Link Maps": st.column_config.LinkColumn("Lokasi", display_text="Buka Maps"),
            },
        )

        fig_top = px.bar(
            display_df.sort_values("Skor Kemiripan", ascending=True),
            x="Skor Kemiripan",
            y="Nama Hotel",
            color="Wilayah Utama",
            orientation="h",
            title=f"Perbandingan Skor Kemiripan Top-{len(display_df)}",
            hover_data=["Harga Formatted", "Rating", "Predikat"],
        )
        fig_top.update_layout(height=max(360, len(display_df) * 32), xaxis_range=[0, 1.05])
        st.plotly_chart(fig_top, use_container_width=True)

        csv_out = top_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Hasil Rekomendasi (CSV)",
            data=csv_out,
            file_name="rekomendasi_penginapan_topn.csv",
            mime="text/csv",
        )

with tab_acuan:
    st.subheader("Cari Penginapan Serupa Berdasarkan Penginapan Acuan")
    nama_options = sorted(df["Nama Hotel"].unique().tolist())
    selected_hotel_name = st.selectbox("Pilih Penginapan Acuan", nama_options, index=0)
    col_opt1, col_opt2 = st.columns(2)
    same_area_only = col_opt1.checkbox("Hanya dari wilayah utama yang sama", value=False)
    apply_budget_ref = col_opt2.checkbox("Batasi sesuai batas budget di sidebar", value=False)

    ref_matches = df.loc[df["Nama Hotel"] == selected_hotel_name]
    ref_row = ref_matches.iloc[0]
    ref_idx = int(ref_matches.index[0])

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Wilayah Utama", ref_row["Wilayah Utama"])
    r2.metric("Harga / Malam", format_rupiah(ref_row["Harga"]))
    r3.metric("Rating", f"{ref_row['Rating Model']:.2f}")
    r4.metric("Predikat", ref_row["Predikat"])

    _, _, _, wilayah_mat, harga_mat, rating_mat = artifacts
    item_matrix = combine_and_normalize(wilayah_mat, harga_mat, rating_mat, w_w, w_h, w_r)
    sim_scores = cosine_similarity(item_matrix[ref_idx : ref_idx + 1], item_matrix).ravel()

    ref_candidates = df.copy()
    ref_candidates["Skor Kemiripan"] = sim_scores
    ref_candidates = ref_candidates.drop(index=ref_idx)

    if same_area_only:
        ref_candidates = ref_candidates.loc[ref_candidates["Wilayah Utama"] == ref_row["Wilayah Utama"]]
    if apply_budget_ref:
        ref_candidates = ref_candidates.loc[ref_candidates["Harga"] <= max_budget]

    ref_top = ref_candidates.sort_values(
        by=["Skor Kemiripan", "Rating Model", "Harga"],
        ascending=[False, False, True],
    ).head(top_n)

    if len(ref_top) == 0:
        st.warning("Tidak ada penginapan pembanding dengan filter yang dipilih.")
    else:
        ref_disp = ref_top[[
            "Nama Hotel",
            "Wilayah Utama",
            "Harga",
            "Rating Model",
            "Predikat",
            "Status Rating",
            "Skor Kemiripan",
            "Link Traveloka",
            "Link Maps",
        ]].copy()
        ref_disp.insert(0, "Peringkat", range(1, len(ref_disp) + 1))
        ref_disp["Harga Formatted"] = ref_disp["Harga"].apply(format_rupiah)
        st.dataframe(
            ref_disp[[
                "Peringkat",
                "Nama Hotel",
                "Wilayah Utama",
                "Harga Formatted",
                "Rating Model",
                "Predikat",
                "Status Rating",
                "Skor Kemiripan",
                "Link Traveloka",
                "Link Maps",
            ]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Harga Formatted": st.column_config.TextColumn("Harga / Malam"),
                "Rating Model": st.column_config.NumberColumn("Rating", format="%.2f"),
                "Skor Kemiripan": st.column_config.ProgressColumn(
                    "Skor Kemiripan",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "Link Traveloka": st.column_config.LinkColumn("Traveloka", display_text="Cari di Traveloka"),
                "Link Maps": st.column_config.LinkColumn("Lokasi", display_text="Buka Maps"),
            },
        )

with tab_eda:
    st.subheader("Sebaran & Karakteristik Dataset Penginapan Yogyakarta")
    c_left, c_right = st.columns(2)

    wilayah_counts = df["Wilayah Utama"].value_counts().head(15).reset_index()
    wilayah_counts.columns = ["Wilayah Utama", "Jumlah"]
    fig_wilayah = px.bar(
        wilayah_counts.sort_values("Jumlah", ascending=True),
        x="Jumlah",
        y="Wilayah Utama",
        orientation="h",
        title="15 Wilayah Utama dengan Penginapan Terbanyak",
        text="Jumlah",
    )
    fig_wilayah.update_layout(height=420)
    c_left.plotly_chart(fig_wilayah, use_container_width=True)

    pred_counts = df["Predikat"].value_counts().reset_index()
    pred_counts.columns = ["Predikat", "Jumlah"]
    fig_pred = px.pie(
        pred_counts,
        names="Predikat",
        values="Jumlah",
        hole=0.45,
        title="Proporsi Predikat Penginapan",
    )
    fig_pred.update_layout(height=420)
    c_right.plotly_chart(fig_pred, use_container_width=True)

    h_left, h_right = st.columns(2)
    fig_harga = px.histogram(
        df,
        x="Harga",
        nbins=40,
        title="Distribusi Harga Asli (Menceng ke Kanan)",
        labels={"Harga": "Harga per Malam (Rp)"},
    )
    h_left.plotly_chart(fig_harga, use_container_width=True)

    fig_harga_log = px.histogram(
        df,
        x="Harga_Log",
        nbins=40,
        title="Distribusi Harga Setelah Transformasi log1p",
        labels={"Harga_Log": "log(1 + Harga)"},
    )
    h_right.plotly_chart(fig_harga_log, use_container_width=True)

    fig_scatter = px.scatter(
        df,
        x="Harga",
        y="Rating Model",
        color="Predikat",
        hover_data=["Nama Hotel", "Wilayah Utama", "Status Rating"],
        title="Hubungan Harga dan Rating Penginapan",
        labels={"Harga": "Harga per Malam (Rp)", "Rating Model": "Rating (0-10)"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab_sensitivitas:
    st.subheader("Perbandingan 4 Skenario Bobot (Normalisasi L2 Konsisten)")
    st.write(
        "Pengujian ini memakai profil pengguna di panel kiri untuk melihat bagaimana perubahan bobot "
        "Wilayah, Harga, dan Rating memengaruhi Precision@K, keragaman hasil, dan susunan Top-5."
    )

    eval_rows = []
    all_recommended_ids = set()
    top_preview = {}

    for label, (sw, sh, sr) in WEIGHT_SCENARIOS.items():
        s_top, s_kandidat, s_prec, s_cov, s_ild, _ = rank_by_profile(
            df=df,
            artifacts=artifacts,
            target_wilayah=target_wilayah,
            target_budget=target_budget,
            max_budget=max_budget,
            target_rating=target_rating,
            min_rating=min_rating,
            selected_predikat=selected_predikat,
            strict_mode=strict_mode,
            top_n=top_n,
            weights=(sw, sh, sr),
        )
        all_recommended_ids.update(s_top["ID"].tolist())
        top_preview[label] = s_top[["Nama Hotel", "Wilayah Utama", "Harga", "Rating Model", "Skor Kemiripan"]].head(5)
        eval_rows.append({
            "Skenario": label,
            "Bobot Wilayah": sw,
            "Bobot Harga": sh,
            "Bobot Rating": sr,
            "Precision@K": round(s_prec, 4),
            "Coverage": round(s_cov, 4),
            "Intra-List Diversity": round(s_ild, 4),
            "Jumlah Hasil": len(s_top),
        })

    eval_df = pd.DataFrame(eval_rows)
    total_cov = len(all_recommended_ids) / len(df) if len(df) > 0 else 0.0
    st.metric(
        "Total Cakupan Katalog Gabungan (4 Skenario)",
        f"{total_cov * 100:.2f}%",
        f"{len(all_recommended_ids)} penginapan unik",
    )

    st.dataframe(eval_df, use_container_width=True, hide_index=True)

    melted = eval_df.melt(
        id_vars="Skenario",
        value_vars=["Precision@K", "Intra-List Diversity"],
        var_name="Metrik",
        value_name="Nilai",
    )
    fig_sens = px.bar(
        melted,
        x="Skenario",
        y="Nilai",
        color="Metrik",
        barmode="group",
        title="Perbandingan Precision@K dan Intra-List Diversity Antar Skenario",
    )
    fig_sens.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig_sens, use_container_width=True)

    st.markdown("**Pratinjau Top-5 per Skenario**")
    for label, sub_df in top_preview.items():
        with st.expander(label):
            if len(sub_df) == 0:
                st.write("Tidak ada rekomendasi yang memenuhi syarat pada skenario ini.")
            else:
                show = sub_df.copy()
                show["Harga"] = show["Harga"].apply(format_rupiah)
                st.dataframe(show, use_container_width=True, hide_index=True)
