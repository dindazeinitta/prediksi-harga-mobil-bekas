import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

KURS_USD_IDR = 16000  # update sesuai kurs terkini saat penelitian dilakukan

st.set_page_config(
    page_title="Prediksi Harga Mobil Bekas",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Prediksi Harga Mobil Bekas")
st.caption("Berbasis Linear Regression dengan Kerangka CRISP-DM")

@st.cache_resource
def load_artifacts():
    model = joblib.load('model_lr.pkl')
    encoders = joblib.load('encoders.pkl')
    std_devs = joblib.load('std_devs.pkl')
    return model, encoders, std_devs

@st.cache_resource
def compute_metrics():
    # Metrik evaluasi dihitung sekali dari dataset test sesuai notebook
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    df = pd.read_csv('used_car_price_dataset_extended.csv')
    df_model = df.drop(columns=['brand', 'color'])
    df_model['service_history'] = df_model['service_history'].fillna('Unknown')

    model, encoders, _ = load_artifacts()

    cat_features = ['fuel_type', 'transmission', 'service_history', 'insurance_valid']
    for col in cat_features:
        df_model[col] = encoders[col].transform(df_model[col])

    X = df_model.drop(columns=['price_usd'])
    y = df_model['price_usd']

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    return {
        'MAE': mean_absolute_error(y_test, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'R2': r2_score(y_test, y_pred)
    }

try:
    model, encoders, std_devs = load_artifacts()
    metrics = compute_metrics()
    model_ready = True
except FileNotFoundError:
    model_ready = False

tab1, tab2 = st.tabs(["🔮 Prediksi Harga", "📊 Performa Model"])

with tab1:
    st.subheader("Masukkan Karakteristik Kendaraan")

    if not model_ready:
        st.error("⚠️ File model (`model_lr.pkl`, `encoders.pkl`, `std_devs.pkl`) atau dataset tidak ditemukan. Pastikan semua file ada di folder yang sama dengan `app.py`.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            make_year = st.slider("Tahun Pembuatan", min_value=1995, max_value=2023, value=2015)
            engine_cc = st.slider("Kapasitas Mesin (cc)", min_value=800, max_value=5000, value=1500, step=100)
            owner_count = st.selectbox("Jumlah Pemilik Sebelumnya", options=[1, 2, 3, 4, 5], index=0)

        with col2:
            mileage_kmpl = st.slider("Konsumsi BBM (km/liter)", min_value=5.0, max_value=35.0, value=15.0, step=0.5)
            accidents_reported = st.selectbox("Jumlah Kecelakaan Dilaporkan", options=[0, 1, 2, 3, 4, 5], index=0)
            fuel_type = st.selectbox("Tipe Bahan Bakar", options=["Petrol", "Diesel", "Electric"])

        with col3:
            transmission = st.selectbox("Transmisi", options=["Manual", "Automatic"])
            service_history = st.selectbox("Riwayat Servis", options=["Full", "Partial", "Unknown"])
            insurance_valid = st.selectbox("Asuransi Aktif", options=["Yes", "No"])

        st.divider()

        if st.button("🔮 Prediksi Harga", use_container_width=True, type="primary"):
            input_data = {
                'make_year': make_year,
                'mileage_kmpl': mileage_kmpl,
                'engine_cc': engine_cc,
                'fuel_type': fuel_type,
                'owner_count': owner_count,
                'transmission': transmission,
                'service_history': service_history,
                'accidents_reported': accidents_reported,
                'insurance_valid': insurance_valid
            }

            input_df = pd.DataFrame([input_data])

            cat_features = ['fuel_type', 'transmission', 'service_history', 'insurance_valid']
            for col in cat_features:
                le = encoders[col]
                try:
                    input_df[col] = le.transform(input_df[col])
                except ValueError:
                    input_df[col] = 0

            prediction = model.predict(input_df)[0]
            prediction = max(0, prediction)
            prediction_idr = prediction * KURS_USD_IDR

            st.success(f"### 💰 Estimasi Harga: **${prediction:,.2f} USD** (≈ Rp {prediction_idr:,.0f})")

            margin = metrics['MAE']
            margin_idr = margin * KURS_USD_IDR
            st.info(
                f"Rentang perkiraan: **${max(0, prediction - margin):,.0f} – ${prediction + margin:,.0f}** USD "
                f"(≈ Rp {max(0, prediction_idr - margin_idr):,.0f} – Rp {prediction_idr + margin_idr:,.0f})  \n"
                f"_(berdasarkan MAE model ±${margin:,.0f} / ±Rp {margin_idr:,.0f})_  \n"
                f"_Kurs acuan: 1 USD = Rp {KURS_USD_IDR:,}_"
            )

            with st.expander("Lihat detail input"):
                st.json(input_data)

with tab2:
    st.subheader("Performa Model Linear Regression")

    if not model_ready:
        st.warning("Model belum dimuat. Pastikan file .pkl dan dataset tersedia.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "MAE",
            f"${metrics['MAE']:,.2f}",
            help="Mean Absolute Error — rata-rata selisih absolut prediksi vs aktual"
        )
        col1.caption(f"≈ Rp {metrics['MAE']*KURS_USD_IDR:,.0f}")

        col2.metric(
            "RMSE",
            f"${metrics['RMSE']:,.2f}",
            help="Root Mean Squared Error — sensitif terhadap outlier"
        )
        col2.caption(f"≈ Rp {metrics['RMSE']*KURS_USD_IDR:,.0f}")

        col3.metric("R² Score", f"{metrics['R2']:.4f}", help=f"Model menjelaskan {metrics['R2']*100:.2f}% variansi harga")

        st.caption(f"💱 Konversi Rupiah menggunakan kurs acuan 1 USD = Rp {KURS_USD_IDR:,}")

        st.divider()
        st.subheader("Fitur Paling Berpengaruh (Koefisien Terstandardisasi)")

        feature_names = ['make_year', 'mileage_kmpl', 'engine_cc', 'fuel_type',
                         'owner_count', 'transmission', 'service_history',
                         'accidents_reported', 'insurance_valid']

        coef_df = pd.DataFrame({
            'Fitur': feature_names,
            'Koefisien (raw)': model.coef_
        })
        coef_df['Koef × Std (|b×std|)'] = abs(coef_df['Koefisien (raw)'] * std_devs[feature_names].values)
        coef_df = coef_df.sort_values('Koef × Std (|b×std|)', ascending=False)
        coef_df['Arah'] = coef_df['Koefisien (raw)'].apply(lambda x: '🟢 Positif' if x > 0 else '🔴 Negatif')

        st.dataframe(
            coef_df[['Fitur', 'Koef × Std (|b×std|)', 'Arah']].reset_index(drop=True),
            use_container_width=True
        )

        st.caption("💡 Koefisien terstandardisasi = koefisien mentah × std deviasi fitur. Semakin besar nilainya, semakin besar pengaruh fitur terhadap harga.")
