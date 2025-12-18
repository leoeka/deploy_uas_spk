import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import os

# ================= KONFIGURASI HALAMAN =================
st.set_page_config(
    page_title="SPK Clustering Produk",
    layout="wide"
)

# ================= CSS =================
st.markdown("""
<style>
.card {
    padding: 1.5rem;
    border-radius: 14px;
    background-color: #f9fafb;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    margin-bottom: 1.5rem;
}
.title {
    font-size: 22px;
    font-weight: 600;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ================= JUDUL =================
st.title("📊 Sistem Pendukung Keputusan Stok Produk")
st.write("Implementasi **Metode K-Means Clustering** untuk Segmentasi Produk Terlaris")

# ================= LOAD DATA =================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("📂 data uas spk")

DATA_PATH = "data/data uas spk.xlsx"  # ⬅️ GANTI JIKA PERLU

if not os.path.exists(DATA_PATH):
    st.error("❌ File data tidak ditemukan di folder data/")
    st.stop()

# BACA FILE
if DATA_PATH.endswith(".xlsx"):
    raw = pd.read_excel(DATA_PATH, header=None)
else:
    raw = pd.read_csv(DATA_PATH, header=None)

st.success("✅ Data berhasil dimuat")
st.markdown("</div>", unsafe_allow_html=True)

# ================= PREPARASI DATA =================
df = raw.iloc[2:, [1, 2, 3]].copy()
df.columns = ["Produk", "Jumlah", "Harga"]

df = df.dropna()

df["Jumlah"] = pd.to_numeric(
    df["Jumlah"].astype(str).str.replace(r"[^\d]", "", regex=True),
    errors="coerce"
)

df["Harga"] = pd.to_numeric(
    df["Harga"].astype(str).str.replace(r"[^\d]", "", regex=True),
    errors="coerce"
)

df = df.dropna(subset=["Jumlah", "Harga"])
df = df[(df["Jumlah"] > 0) & (df["Harga"] > 0)]

# ================= NORMALISASI =================
scaler = MinMaxScaler()
X = scaler.fit_transform(df[["Jumlah", "Harga"]])

# ================= K-MEANS =================
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X)

# ================= INTERPRETASI KLASTER =================
summary = df.groupby("Cluster")["Jumlah"].mean().sort_values(ascending=False)

mapping = {
    summary.index[0]: "Sangat Laris (Restock)",
    summary.index[1]: "Laris / Sedang",
    summary.index[2]: "Kurang Laris (Diskon)"
}

df["Keterangan"] = df["Cluster"].map(mapping)

# ================= HASIL =================
st.subheader("📊 Hasil Analisis Clustering")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='title'>📋 Tabel Hasil Clustering</div>", unsafe_allow_html=True)
    st.dataframe(
        df[["Produk", "Jumlah", "Harga", "Keterangan"]],
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='title'>🧩 Visualisasi Clustering Produk</div>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(6, 4))

    colors = df["Keterangan"].map({
        "Sangat Laris (Restock)": "green",
        "Laris / Sedang": "blue",
        "Kurang Laris (Diskon)": "red"
    })

    ax.scatter(df["Jumlah"], df["Harga"], c=colors, alpha=0.7)
    ax.set_xlabel("Jumlah Terjual")
    ax.set_ylabel("Harga Produk")
    ax.set_title("Clustering Produk (K-Means)")
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)

# ================= CEK PRODUK =================
st.divider()
st.subheader("🔍 Pengecekan Kategori Produk")

st.markdown("<div class='card'>", unsafe_allow_html=True)

nama_produk = st.text_input(
    "Nama Produk",
    placeholder="Contoh: Beras Premium 5kg"
)

if st.button("🔎 Cek Kategori"):
    hasil = df[df["Produk"].str.lower() == nama_produk.lower()]

    if hasil.empty:
        st.error("❌ Produk tidak ditemukan")
    else:
        row = hasil.iloc[0]
        st.success("✅ Produk ditemukan")

        c1, c2, c3 = st.columns(3)
        c1.metric("📊 Jumlah Terjual", int(row["Jumlah"]))
        c2.metric("💰 Harga", f"Rp {int(row['Harga']):,}".replace(",", "."))
        c3.metric("🏷️ Kategori", row["Keterangan"])

st.markdown("</div>", unsafe_allow_html=True)

# ================= FOOTER =================
st.markdown(
    "<p style='text-align:center; color:gray;'>© Sistem Pendukung Keputusan – K-Means Clustering</p>",
    unsafe_allow_html=True
)
