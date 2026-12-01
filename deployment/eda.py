import os
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
palette = {'defective': '#eb6834', 'good': '#2a78d6'}


def run():
    # membuat title
    st.title('Klasifikasi Kondisi Ban dari Foto')

    # membuat sub header
    st.subheader('Page ini berisi Exploratory Data Analysis')

    # menulis baris
    st.write('By *Rizqi Utama*')
    st.write('Data foto ban dari Kaggle (Tyre Quality Classification), berisi ban `defective` (rusak) dan `good` (bagus).')

    # loading dataset
    img_df = pd.read_csv(os.path.join(BASE_DIR, 'img_df.csv'))
    st.write('Jumlah data:', len(img_df), 'gambar')
    st.dataframe(img_df.head(100))

    # 1. Jumlah gambar per kelas
    st.write('### 1. Apakah jumlah ban rusak dan ban bagus seimbang?')
    fig = plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=img_df, x='label', hue='label', palette=palette)
    for container in ax.containers:
        ax.bar_label(container)
    plt.title('Jumlah Gambar per Kelas')
    plt.xlabel('Kelas')
    plt.ylabel('Jumlah gambar')
    st.pyplot(fig)
    st.write('**Insight:** ada **1.028 gambar `defective`** (sekitar 55%) dan **828 gambar `good`** (sekitar 45%). '
             'Jumlahnya cukup seimbang, jadi data tidak perlu ditambah atau dikurangi.')

    # 2. Contoh gambar
    st.write('### 2. Seperti apa ban rusak dan ban bagus?')
    for label in ['defective', 'good']:
        st.write('Kelas:', label)
        st.image(os.path.join(BASE_DIR, f'sample_{label}.png'))
    st.write('**Insight:** ban `defective` terlihat **retak, aus, atau sobek** dan warnanya cenderung abu-abu. '
             'Ban `good` berwarna **hitam pekat** dengan pola tapak yang tebal dan rapi.')

    # 3. Ukuran dan bentuk gambar
    st.write('### 3. Seberapa beragam ukuran dan bentuk gambarnya?')
    fig = plt.figure(figsize=(15, 5))
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=img_df, x='width', y='height', hue='label', palette=palette, alpha=0.6)
    plt.title('Lebar vs Tinggi Gambar (px)')
    plt.subplot(1, 2, 2)
    sns.countplot(data=img_df, x='orientation', hue='label', palette=palette, order=['persegi', 'landscape', 'portrait'])
    plt.title('Bentuk Gambar per Kelas')
    st.pyplot(fig)
    st.write('**Insight:** ukuran gambar sangat beragam, dari **224 px** sampai lebih dari **4.000 px**, jadi semua gambar di-resize ke ukuran yang sama. '
             'Bentuk gambar juga berhubungan dengan kelas: sekitar **8 dari 10 gambar portrait** adalah `good` dan sekitar **7 dari 10 gambar landscape** adalah `defective`. '
             'Ini jalan pintas yang bisa membuat model menebak dari bentuk gambar, bukan dari kondisi ban.')

    # 4. Kecerahan
    st.write('### 4. Apakah ban rusak dan ban bagus punya tingkat kecerahan yang berbeda?')
    fig = plt.figure(figsize=(8, 4))
    sns.histplot(data=img_df, x='brightness', hue='label', palette=palette, kde=True, stat='density', common_norm=False, bins=30)
    plt.title('Distribusi Kecerahan Gambar per Kelas')
    plt.xlabel('Kecerahan (0 = hitam, 255 = putih)')
    st.pyplot(fig)
    st.write('**Insight:** ban `defective` cenderung **lebih terang** (karet tua memudar jadi abu-abu) dibanding ban `good` yang hitam pekat. '
             'Tapi grafiknya banyak bertumpuk, jadi kecerahan saja tidak cukup untuk membedakan keduanya.')

    # 5. Warna
    st.write('### 5. Apakah warna gambar berbeda?')
    st.dataframe(img_df.groupby('label')[['R', 'G', 'B']].median().round(1))
    st.write('**Insight:** nilai R, G, dan B hampir sama, artinya gambar didominasi **hitam, abu-abu, dan putih**. '
             'Warna bukan pembeda yang kuat.')

    # 6. Gambar kembar
    st.write('### 6. Apakah ada gambar yang sama persis?')
    duplicate = img_df[img_df.duplicated('hash', keep=False)]
    st.write('Jumlah gambar kembar:', len(duplicate), 'file')
    st.write('**Insight:** ada **28 pasang gambar kembar** (56 file), semuanya dari kelas `defective`. '
             'Gambar kembar tidak dihapus, tetapi dimasukkan ke bagian data yang sama saat data dibagi, supaya nilai test tidak palsu.')

    # kesimpulan
    st.write('### Kesimpulan')
    st.write('- Perbedaan ban rusak dan ban bagus ada pada **tekstur** (retakan tidak beraturan vs pola tapak rapi), bukan pada warna atau ukuran.')
    st.write('- Data punya jalan pintas (bentuk gambar, kecerahan, gambar kembar), jadi dilakukan resize dengan frame, '
             'augmentation, dan splitting data.')
    st.write('- Untuk mencoba model pada foto ban anda, buka halaman **Prediction**.')


if __name__ == '__main__':
    run()