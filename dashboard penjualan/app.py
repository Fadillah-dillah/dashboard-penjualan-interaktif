import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="Dashboard Penjualan Interaktif",
    page_icon="📊",
    layout="wide"
)

# 2. Fungsi Generate Data Sampel Otomatis
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    jumlah_data = 300
    tanggal_awal = datetime(2025, 1, 1)
    tanggal = [tanggal_awal + timedelta(days=int(x)) for x in np.random.randint(0, 90, jumlah_data)]
    
    kategori = np.random.choice(['Elektronik', 'Fashion', 'Makanan & Minuman', 'Kesehatan'], jumlah_data)
    kota = np.random.choice(['Makassar', 'Jakarta', 'Surabaya', 'Bandung'], jumlah_data)
    metode_bayar = np.random.choice(['QRIS', 'Transfer Bank', 'Kartu Kredit', 'Tunai'], jumlah_data)
    jumlah_beli = np.random.randint(1, 10, jumlah_data)
    
    harga_satuan = []
    for k in kategori:
        if k == 'Elektronik':
            harga_satuan.append(np.random.randint(500000, 3000000))
        elif k == 'Fashion':
            harga_satuan.append(np.random.randint(100000, 500000))
        elif k == 'Makanan & Minuman':
            harga_satuan.append(np.random.randint(20000, 100000))
        else:
            harga_satuan.append(np.random.randint(50000, 300000))
            
    df = pd.DataFrame({
        'Tanggal': pd.to_datetime(tanggal),
        'Kategori': kategori,
        'Kota': kota,
        'Metode_Pembayaran': metode_bayar,
        'Jumlah': jumlah_beli,
        'Harga_Satuan': harga_satuan
    })
    df['Total_Penjualan'] = df['Jumlah'] * df['Harga_Satuan']
    return df.sort_values('Tanggal').reset_index(drop=True)

# 3. Header Aplikasi
st.title("📊 Dashboard Penjualan Interaktif & Prediksi Omzet")
st.markdown("Aplikasi visualisasi data penjualan dan peramalan tren berbasis **Machine Learning**.")

# 4. Sidebar: Sumber Data & Filter
st.sidebar.header("⚙️ Pengaturan & Filter")

uploaded_file = st.sidebar.file_uploader("Upload Dataset Penjualan (CSV)", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    if 'Tanggal' in df.columns:
        df['Tanggal'] = pd.to_datetime(df['Tanggal'])
    st.sidebar.success("Dataset berhasil dimuat!")
else:
    df = generate_sample_data()
    st.sidebar.info("Menggunakan dataset simulasi bawaan.")

# Filter Kategori & Kota
pilihan_kategori = st.sidebar.multiselect(
    "Pilih Kategori Produk:",
    options=df['Kategori'].unique(),
    default=df['Kategori'].unique()
)

pilihan_kota = st.sidebar.multiselect(
    "Pilih Kota:",
    options=df['Kota'].unique(),
    default=df['Kota'].unique()
)

# Filter Rentang Tanggal
min_date = df['Tanggal'].min().date()
max_date = df['Tanggal'].max().date()
rentang_tanggal = st.sidebar.date_input(
    "Rentang Tanggal:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Terapkan Filter
if len(rentang_tanggal) == 2:
    start_date, end_date = rentang_tanggal
    df_filtered = df[
        (df['Kategori'].isin(pilihan_kategori)) &
        (df['Kota'].isin(pilihan_kota)) &
        (df['Tanggal'].dt.date >= start_date) &
        (df['Tanggal'].dt.date <= end_date)
    ]
else:
    df_filtered = df[
        (df['Kategori'].isin(pilihan_kategori)) &
        (df['Kota'].isin(pilihan_kota))
    ]

# Cek jika data kosong setelah difilter
if df_filtered.empty:
    st.warning("⚠️ Tidak ada data yang sesuai dengan filter yang dipilih. Silakan ubah filter di sidebar.")
    st.stop()

# 5. KPI Cards (Metrik Utama)
st.subheader("Ringkasan Performa Penjualan")
col1, col2, col3, col4 = st.columns(4)

total_omzet = df_filtered['Total_Penjualan'].sum()
total_transaksi = len(df_filtered)
rata_transaksi = df_filtered['Total_Penjualan'].mean()
total_produk_terjual = df_filtered['Jumlah'].sum()

col1.metric("Total Omzet", f"Rp {total_omzet:,.0f}")
col2.metric("Total Transaksi", f"{total_transaksi:,} Transaksi")
col3.metric("Rata-rata Transaksi", f"Rp {rata_transaksi:,.0f}")
col4.metric("Total Unit Terjual", f"{total_produk_terjual:,} Unit")

st.markdown("---")

# 6. Visualisasi Grafik Interaktif
col_grafik1, col_grafik2 = st.columns(2)

with col_grafik1:
    st.subheader("📈 Tren Penjualan Harian")
    tren_harian = df_filtered.groupby('Tanggal')['Total_Penjualan'].sum().reset_index()
    fig_line = px.line(
        tren_harian, 
        x='Tanggal', 
        y='Total_Penjualan',
        markers=True,
        labels={'Total_Penjualan': 'Total Omzet (Rp)', 'Tanggal': 'Tanggal'},
        template='plotly_white'
    )
    st.plotly_chart(fig_line, use_container_width=True)

with col_grafik2:
    st.subheader("📦 Penjualan per Kategori Produk")
    per_kategori = df_filtered.groupby('Kategori')['Total_Penjualan'].sum().reset_index()
    fig_bar = px.bar(
        per_kategori, 
        x='Kategori', 
        y='Total_Penjualan',
        color='Kategori',
        text_auto='.2s',
        labels={'Total_Penjualan': 'Total Omzet (Rp)'},
        template='plotly_white'
    )
    st.plotly_chart(fig_bar, use_container_width=True)

col_grafik3, col_grafik4 = st.columns(2)

with col_grafik3:
    st.subheader("🏙️ Distribusi Penjualan per Kota")
    per_kota = df_filtered.groupby('Kota')['Total_Penjualan'].sum().reset_index()
    fig_pie = px.pie(
        per_kota, 
        values='Total_Penjualan', 
        names='Kota',
        hole=0.4
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col_grafik4:
    st.subheader("💳 Metode Pembayaran Favorit")
    per_metode = df_filtered.groupby('Metode_Pembayaran')['Total_Penjualan'].count().reset_index()
    per_metode.columns = ['Metode_Pembayaran', 'Jumlah_Transaksi']
    fig_metode = px.bar(
        per_metode,
        x='Jumlah_Transaksi',
        y='Metode_Pembayaran',
        orientation='h',
        color='Metode_Pembayaran',
        template='plotly_white'
    )
    st.plotly_chart(fig_metode, use_container_width=True)

st.markdown("---")

# 7. Fitur AI / Machine Learning: Prediksi Tren Omzet
st.subheader("🤖 Prediksi Tren Omzet (Linear Regression)")
hari_prediksi = st.slider("Pilih jumlah hari ke depan untuk diprediksi:", min_value=3, max_value=30, value=7)

tren_harian['Hari_Ke'] = (tren_harian['Tanggal'] - tren_harian['Tanggal'].min()).dt.days
X = tren_harian[['Hari_Ke']]
y = tren_harian['Total_Penjualan']

if len(tren_harian) > 1:
    model = LinearRegression()
    model.fit(X, y)
    
    hari_terakhir = tren_harian['Hari_Ke'].max()
    hari_mendatang = np.array([[hari_terakhir + i] for i in range(1, hari_prediksi + 1)])
    prediksi_omzet = model.predict(hari_mendatang)
    
    tanggal_mendatang = [tren_harian['Tanggal'].max() + timedelta(days=i) for i in range(1, hari_prediksi + 1)]
    df_prediksi = pd.DataFrame({
        'Tanggal': tanggal_mendatang,
        'Prediksi_Omzet': np.maximum(prediksi_omzet, 0) # Pastikan tidak negatif
    })
    
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(x=tren_harian['Tanggal'], y=tren_harian['Total_Penjualan'], mode='lines+markers', name='Data Aktual'))
    fig_pred.add_trace(go.Scatter(x=df_prediksi['Tanggal'], y=df_prediksi['Prediksi_Omzet'], mode='lines+markers', name='Prediksi AI', line=dict(dash='dash', color='red')))
    fig_pred.update_layout(title="Proyeksi Omzet Harian", xaxis_title="Tanggal", yaxis_title="Omzet (Rp)", template="plotly_white")
    
    st.plotly_chart(fig_pred, use_container_width=True)
else:
    st.info("Data harian terlalu sedikit untuk melakukan prediksi tren.")

# 8. Tabel Data & Unduh Laporan
with st.expander("📄 Lihat & Unduh Data Transaksi Terfilter"):
    st.dataframe(df_filtered, use_container_width=True)
    csv = df_filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Unduh Data sebagai CSV",
        data=csv,
        file_name="laporan_penjualan_terfilter.csv",
        mime="text/csv"
    )