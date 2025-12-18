import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

# ================= DATA =================
data = {
    'Produk': [
        'Susu UHT Kotak 1L','Sayur Sop (Paket)','Roti Tawar','Coca Cola',
        'Minuman Yogurt Cimory','Bawang Merah & Putih','Pisang Ambon (Sisir)',
        'Air Mineral 600ml','Sosis Siap Makan (Toples)','Jeruk Lokal (kg)',
        'Jajanan Pasar / Kue Basah','Keripik Singkong / Chiki','Tepung Terigu 1kg',
        'Minuman Kaleng (Teh/Susu)','Margarin Sachet','Beras Premium 5kg',
        'Telur Ayam (kg)','Cokelat Batang','Kopi Bubuk Sachet (Renceng)',
        'Gula Pasir 1kg','Buah Apel/Pir','Keju','Deterjen Bubuk',
        'Sarden Kaleng','Minyak Goreng 2L','Sabun Mandi Cair','Tisu Wajah',
        'Bumbu Masak Instan','Lilin','Koran/Majalah'
    ],
    'Jumlah': [
        2502,1898,1716,1514,1334,1071,1032,933,924,812,
        785,744,731,717,687,662,596,580,571,566,
        566,534,518,516,514,491,476,425,422,362
    ],
    'Harga': [
        18000,5000,12000,6000,9000,25000,15000,3000,1000,18000,
        2000,5000,12000,7000,6000,65000,28000,15000,15000,16000,
        25000,22000,25000,10000,38000,20000,10000,2000,2000,5000
    ]
}

df = pd.DataFrame(data)

# ================= SCALING =================
scaler = MinMaxScaler()
X = scaler.fit_transform(df[['Jumlah', 'Harga']])

# ================= K-MEANS =================
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df['Cluster'] = kmeans.fit_predict(X)

# ================= INTERPRETASI CLUSTER =================
summary = (
    df.groupby('Cluster')['Jumlah']
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)

cluster_order = summary['Cluster'].tolist()

mapping = {
    cluster_order[0]: 'Sangat Laris (Restock)',
    cluster_order[1]: 'Laris / Sedang',
    cluster_order[2]: 'Kurang Laris (Diskon)'
}

df['Keterangan'] = df['Cluster'].map(mapping)

# ================= OUTPUT =================
print(df[['Produk', 'Jumlah', 'Harga', 'Keterangan']])
print("\nDistribusi Klaster:")
print(df['Keterangan'].value_counts())

# ================= VISUALISASI =================
colors = []
for k in df['Keterangan']:
    if 'Sangat' in k:
        colors.append('green')
    elif 'Kurang' in k:
        colors.append('red')
    else:
        colors.append('blue')

plt.figure(figsize=(8, 6))
plt.scatter(df['Jumlah'], df['Harga'], c=colors)

plt.xlabel('Jumlah Terjual')
plt.ylabel('Harga Produk')
plt.title('Visualisasi Clustering Produk')
plt.grid(alpha=0.3)

legend = [
    mpatches.Patch(color='green', label='Sangat Laris'),
    mpatches.Patch(color='blue', label='Sedang'),
    mpatches.Patch(color='red', label='Kurang Laris')
]
plt.legend(handles=legend)

plt.show()
