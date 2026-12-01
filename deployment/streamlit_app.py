import streamlit as st
import eda
import prediction

st.set_page_config(
    layout='wide',
    initial_sidebar_state='expanded',
    page_title='Klasifikasi Kondisi Ban'
)

page = st.sidebar.selectbox('Pilih Halaman', ('EDA', 'Prediction'))
if page == 'EDA':
    eda.run()
else:
    prediction.run()    