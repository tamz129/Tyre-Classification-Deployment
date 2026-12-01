import os
import gdown
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_tl.keras')
MODEL_URL = 'https://drive.google.com/file/d/1PE9iLmxPgPeAC_RSumGZ253LewstA5ja/view?usp=sharing'
class_names = ['good', 'defective']
label_id = {'good': 'Ban Bagus', 'defective': 'Ban Rusak'}


# load model (download dari Google Drive saat pertama kali dijalankan)
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        gdown.download(MODEL_URL, MODEL_PATH, quiet=False)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


# fungsi prediksi (pengolahan foto sama seperti saat training)
def predict_image(image, model):
    image = ImageOps.pad(image, (224, 224), color=(0, 0, 0))
    x = np.asarray(image, dtype='float32')
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = np.expand_dims(x, axis=0)
    proba = float(model.predict(x, verbose=0)[0][0])
    label = class_names[int(proba > 0.5)]
    confidence = proba if label == 'defective' else 1 - proba
    return label, confidence


# fungsi inputan user
def run():
    # heading
    st.write('# ***Klasifikasi Kondisi Ban***')
    st.write('Unggah foto ban (sebaiknya dari dekat) untuk mengetahui apakah ban tersebut `defective` (rusak) atau `good` (bagus).')

    # pembuatan form
    with st.form('klasifikasi-ban-hck-046'):
        uploaded = st.file_uploader('Foto ban', type=['jpg', 'jpeg', 'png', 'webp'])
        submitted = st.form_submit_button('Prediksi')

    if submitted:
        if uploaded is None:
            st.warning('Silakan unggah foto ban terlebih dahulu.')
        else:
            image = Image.open(uploaded)
            image.draft('RGB', (448, 448))
            image = image.convert('RGB')

            with st.spinner('Memuat model dan memprediksi...'):
                model = load_model()
                label, confidence = predict_image(image, model)

            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption='Foto yang diunggah', width=400)
            with col2:
                st.write('# Prediksi:', label)
                if label == 'defective':
                    st.error(f'{label_id[label]}, keyakinan model sekitar {confidence * 100:.0f}%')
                else:
                    st.success(f'{label_id[label]}, keyakinan model sekitar {confidence * 100:.0f}%')

            st.caption('Model: transfer learning MobileNetV2 (akurasi test sekitar 93%). '
                       'Hasil ini hanya alat bantu, bukan pengganti pemeriksaan manual. '
                       'Foto yang sangat gelap atau diambil dari jauh bisa salah diprediksi.')


if __name__ == '__main__':
    run()