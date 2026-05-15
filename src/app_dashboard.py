import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Sistema Detección de Fraude",
    page_icon="🔒",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = joblib.load('../models/fraud_detector.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    label_encoders = joblib.load('../models/label_encoders.pkl')
    metadata = pd.read_json('../models/metadata.json')
    return model, scaler, label_encoders, metadata

@st.cache_data
def load_data():
    return pd.read_csv('../data/transacciones.csv')

def main():
    st.title("🔒 Sistema de Detección de Fraude en Tiempo Real")
    st.markdown("### Monitoreo y Alertas de Transacciones")

    model, scaler, label_encoders, metadata = load_model()
    df = load_data()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    st.sidebar.title("Navegación")
    page = st.sidebar.radio(
        "Seleccione página:",
        ["📊 Dashboard Principal", "🔍 Análisis de Transacción", "📈 Estadísticas", "⚠️ Alertas"]
    )

    if page == "📊 Dashboard Principal":
        show_dashboard(df, metadata)
    elif page == "🔍 Análisis de Transacción":
        show_transaction_analysis(model, scaler, label_encoders, df)
    elif page == "📈 Estadísticas":
        show_statistics(df)
    elif page == "⚠️ Alertas":
        show_alerts(df)

def show_dashboard(df, metadata):
    st.header("📊 Dashboard Principal")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Transacciones", f"{len(df):,}")

    with col2:
        fraud_count = df['is_fraud'].sum()
        st.metric("Fraudes Detectados", f"{fraud_count:,}", delta=f"{fraud_count/len(df)*100:.3f}%")

    with col3:
        total_amount = df['monto'].sum()
        st.metric("Volumen Total", f"${total_amount/1e6:.1f}M")

    with col4:
        fraud_amount = df[df['is_fraud']==1]['monto'].sum()
        st.metric("Monto en Fraude", f"${fraud_amount/1e3:.1f}K")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Transacciones en el Tiempo")
        df_time = df.set_index('timestamp').resample('D')['is_fraud'].agg(['count', 'sum']).reset_index()
        df_time.columns = ['Fecha', 'Total', 'Fraudes']

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_time['Fecha'], y=df_time['Total'], name='Total', fill='tozeroy'))
        fig.add_trace(go.Scatter(x=df_time['Fecha'], y=df_time['Fraudes'], name='Fraudes', fill='tozeroy'))
        fig.update_layout(height=400, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Distribución por Canal")
        canal_stats = df.groupby(['canal', 'is_fraud']).size().unstack(fill_value=0)
        fig = px.bar(
            canal_stats,
            barmode='stack',
            color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
            title="Transacciones Legítimas vs Fraudulentas"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top 10 Países con Fraude")
        fraud_by_country = df[df['is_fraud']==1].groupby('pais').size().sort_values(ascending=False).head(10)
        fig = px.bar(fraud_by_country, orientation='h', title="Fraudes por País")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Fraude por Hora del Día")
        fraud_by_hour = df.groupby('hora')['is_fraud'].agg(['mean', 'count']).reset_index()
        fraud_by_hour['mean'] = fraud_by_hour['mean'] * 100
        fig = px.bar(fraud_by_hour, x='hora', y='mean', title="Tasa de Fraude (%)")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

def show_transaction_analysis(model, scaler, label_encoders, df):
    st.header("🔍 Análisis de Transacción Individual")

    col1, col2, col3 = st.columns(3)

    with col1:
        monto = st.number_input("Monto ($)", min_value=0.0, max_value=10000.0, value=1500.0)
        tipo = st.selectbox("Tipo", ['compra', 'retiro', 'transferencia', 'pago_servicios'])
        canal = st.selectbox("Canal", ['online', 'atm', 'pos', 'app_mobile'])

    with col2:
        categoria = st.selectbox("Categoría Merchant",
            ['retail', 'supermercado', 'restaurante', 'gasolinera',
             'farmacia', 'entretenimiento', 'viajes', 'servicios'])
        ciudad = st.selectbox("Ciudad", df['ciudad'].unique().tolist())
        pais = st.selectbox("País", df['pais'].unique().tolist())

    with col3:
        distancia = st.number_input("Distancia última trans (km)", 0.0, 5000.0, 50.0)
        tiempo = st.number_input("Tiempo desde última (h)", 0.1, 720.0, 12.0)
        num_24h = st.number_input("Trans en 24h", 0, 50, 3)
        num_7d = st.number_input("Trans en 7d", 0, 200, 15)
        monto_prom = st.number_input("Monto promedio usuario ($)", 50.0, 5000.0, 200.0)

    if st.button("🔍 Analizar Transacción", type="primary"):
        ratio_vs_prom = monto / monto_prom
        hora_actual = datetime.now().hour
        dia_semana = datetime.now().weekday()

        features = [[
            monto, distancia, tiempo, num_24h, num_7d, monto_prom, ratio_vs_prom,
            hora_actual, dia_semana, datetime.now().day, datetime.now().month,
            1 if dia_semana >= 5 else 0,
            1 if 0 <= hora_actual <= 6 else 0,
            label_encoders['tipo_transaccion'].transform([tipo])[0],
            label_encoders['canal'].transform([canal])[0],
            label_encoders['categoria_merchant'].transform([categoria])[0],
            label_encoders['ciudad'].transform([ciudad])[0],
            label_encoders['pais'].transform([pais])[0]
        ]]

        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0, 1]

        st.markdown("---")
        st.markdown("## 🎯 Resultado del Análisis")

        col1, col2, col3 = st.columns(3)

        with col1:
            if pred == 1:
                st.error("⚠️ **FRAUDE DETECTADO**")
            else:
                st.success("✅ **TRANSACCIÓN LEGÍTIMA**")

        with col2:
            st.metric("Probabilidad de Fraude", f"{prob*100:.2f}%")

        with col3:
            if prob < 0.3:
                risk = "BAJO"
                color = "green"
            elif prob < 0.7:
                risk = "MEDIO"
                color = "orange"
            else:
                risk = "ALTO"
                color = "red"
            st.markdown(f"### Riesgo: :{color}[{risk}]")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Nivel de Riesgo (%)"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkred" if prob > 0.5 else "darkgreen"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 50}
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

        if pred == 1:
            st.error("### ⚠️ Indicadores de Fraude")
            if monto > monto_prom * 5:
                st.markdown("- Monto significativamente mayor al promedio del usuario")
            if tiempo < 1:
                st.markdown("- Transacción muy rápida desde la última")
            if num_24h > 10:
                st.markdown("- Número inusual de transacciones en 24h")
            if distancia > 100:
                st.markdown(f"- Distancia grande desde última transacción ({distancia:.0f} km)")
            if pais != 'Local':
                st.markdown(f"- Transacción internacional ({pais})")

def show_statistics(df):
    st.header("📈 Estadísticas y Métricas")

    st.subheader("Comparación: Transacciones Legítimas vs Fraudulentas")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Legítimas**")
        legit = df[df['is_fraud']==0]
        st.metric("Monto Promedio", f"${legit['monto'].mean():.2f}")
        st.metric("Mediana", f"${legit['monto'].median():.2f}")
        st.metric("Trans/día promedio", f"{legit['num_trans_24h'].mean():.1f}")

    with col2:
        st.markdown("**Fraudulentas**")
        fraud = df[df['is_fraud']==1]
        st.metric("Monto Promedio", f"${fraud['monto'].mean():.2f}")
        st.metric("Mediana", f"${fraud['monto'].median():.2f}")
        st.metric("Trans/día promedio", f"{fraud['num_trans_24h'].mean():.1f}")

    st.markdown("---")

    fig = px.box(df, x='is_fraud', y='monto', color='is_fraud',
                 color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                 title="Distribución de Montos")
    st.plotly_chart(fig, use_container_width=True)

def show_alerts(df):
    st.header("⚠️ Sistema de Alertas")

    fraud_df = df[df['is_fraud']==1].copy()
    fraud_df = fraud_df.sort_values('timestamp', ascending=False).head(50)

    st.subheader(f"Últimas {len(fraud_df)} Transacciones Fraudulentas")

    for idx, row in fraud_df.iterrows():
        with st.expander(f"🚨 {row['timestamp']} - ${row['monto']:.2f} - {row['pais']}"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"**ID:** {row['transaction_id']}")
                st.markdown(f"**Usuario:** {row['user_id']}")
                st.markdown(f"**Monto:** ${row['monto']:.2f}")
            with col2:
                st.markdown(f"**Tipo:** {row['tipo_transaccion']}")
                st.markdown(f"**Canal:** {row['canal']}")
                st.markdown(f"**Categoría:** {row['categoria_merchant']}")
            with col3:
                st.markdown(f"**País:** {row['pais']}")
                st.markdown(f"**Ciudad:** {row['ciudad']}")
                st.markdown(f"**Hora:** {row['hora']}:00")

if __name__ == "__main__":
    main()
