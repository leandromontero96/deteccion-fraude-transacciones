import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

def generar_transacciones_fraudulentas(n_samples=100000, fraud_ratio=0.001):
    """
    Genera dataset de transacciones con fraude (0.1% fraude)
    """

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    print(f"Generando {n_legit:,} transacciones legitimas...")
    print(f"Generando {n_fraud:,} transacciones fraudulentas...")

    # Fecha y hora
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2024, 12, 31)

    # TRANSACCIONES LEGÍTIMAS
    legitimas = []

    for i in range(n_legit):
        # Fecha/hora con patrón normal (más actividad en horas de día)
        random_seconds = random.randint(0, int((end_date - start_date).total_seconds()))
        timestamp = start_date + timedelta(seconds=random_seconds)

        # Ajustar hora para hacer más probable durante el día
        if random.random() > 0.3:  # 70% durante el día
            timestamp = timestamp.replace(hour=random.randint(8, 22))

        # Monto (distribución log-normal para transacciones normales)
        monto = np.random.lognormal(4.5, 1.2)  # Media ~$90
        monto = np.clip(monto, 1, 5000)

        # Tipo de transacción
        tipo = np.random.choice(
            ['compra', 'retiro', 'transferencia', 'pago_servicios'],
            p=[0.60, 0.15, 0.15, 0.10]
        )

        # Canal
        canal = np.random.choice(
            ['online', 'atm', 'pos', 'app_mobile'],
            p=[0.35, 0.15, 0.35, 0.15]
        )

        # Merchant category
        categoria_merchant = np.random.choice(
            ['retail', 'supermercado', 'restaurante', 'gasolinera',
             'farmacia', 'entretenimiento', 'viajes', 'servicios'],
            p=[0.20, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10]
        )

        # Ubicación (ciudad)
        ciudad = np.random.choice(
            ['Ciudad_A', 'Ciudad_B', 'Ciudad_C', 'Ciudad_D', 'Ciudad_E'],
            p=[0.40, 0.25, 0.20, 0.10, 0.05]
        )

        # País (mayoría local)
        pais = np.random.choice(
            ['Local', 'USA', 'Mexico', 'España', 'Colombia'],
            p=[0.90, 0.04, 0.03, 0.02, 0.01]
        )

        # ID de usuario (simular usuarios recurrentes)
        user_id = f"USER_{random.randint(1, 20000):05d}"

        # Card ID
        card_id = f"CARD_{random.randint(1, 25000):05d}"

        # Device ID (80% tienen device fijo)
        if random.random() < 0.8:
            device_id = f"DEVICE_{random.randint(1, 15000):05d}"
        else:
            device_id = f"DEVICE_{random.randint(15000, 30000):05d}"

        # IP Address
        ip_address = f"{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}"

        # Features adicionales
        distancia_ult_trans = np.clip(np.random.exponential(5), 0, 500)  # km
        tiempo_desde_ult_trans = np.clip(np.random.exponential(24), 0.1, 720)  # horas
        num_trans_24h = np.clip(np.random.poisson(2), 0, 20)
        num_trans_7d = np.clip(np.random.poisson(10), 0, 100)

        # Monto promedio histórico
        monto_promedio_usuario = monto * np.random.uniform(0.8, 1.2)

        # Ratio vs promedio
        ratio_vs_promedio = monto / monto_promedio_usuario

        legitimas.append({
            'transaction_id': f"TXN_{i:08d}",
            'timestamp': timestamp,
            'user_id': user_id,
            'card_id': card_id,
            'monto': round(monto, 2),
            'tipo_transaccion': tipo,
            'canal': canal,
            'categoria_merchant': categoria_merchant,
            'ciudad': ciudad,
            'pais': pais,
            'device_id': device_id,
            'ip_address': ip_address,
            'distancia_ult_trans_km': round(distancia_ult_trans, 2),
            'tiempo_desde_ult_trans_h': round(tiempo_desde_ult_trans, 2),
            'num_trans_24h': num_trans_24h,
            'num_trans_7d': num_trans_7d,
            'monto_promedio_usuario': round(monto_promedio_usuario, 2),
            'ratio_vs_promedio': round(ratio_vs_promedio, 3),
            'is_fraud': 0
        })

    # TRANSACCIONES FRAUDULENTAS
    fraudulentas = []

    for i in range(n_fraud):
        # Fecha/hora (más probable en horas no convencionales)
        random_seconds = random.randint(0, int((end_date - start_date).total_seconds()))
        timestamp = start_date + timedelta(seconds=random_seconds)

        # 60% en horas extrañas (madrugada)
        if random.random() < 0.6:
            timestamp = timestamp.replace(hour=random.randint(0, 5))

        # Monto (fraudes tienden a ser montos altos o muy pequeños para testear)
        if random.random() < 0.7:  # 70% montos altos
            monto = np.random.uniform(500, 5000)
        else:  # 30% montos pequeños (testing)
            monto = np.random.uniform(1, 10)

        # Tipo de transacción (fraudes prefieren ciertos tipos)
        tipo = np.random.choice(
            ['compra', 'retiro', 'transferencia', 'pago_servicios'],
            p=[0.50, 0.30, 0.15, 0.05]
        )

        # Canal (fraudes más en online)
        canal = np.random.choice(
            ['online', 'atm', 'pos', 'app_mobile'],
            p=[0.60, 0.20, 0.15, 0.05]
        )

        # Categoría (fraudes en categorías específicas)
        categoria_merchant = np.random.choice(
            ['retail', 'supermercado', 'restaurante', 'gasolinera',
             'farmacia', 'entretenimiento', 'viajes', 'servicios'],
            p=[0.30, 0.05, 0.05, 0.10, 0.05, 0.15, 0.20, 0.10]
        )

        # Ubicación (fraudes más dispersos)
        ciudad = np.random.choice(
            ['Ciudad_A', 'Ciudad_B', 'Ciudad_C', 'Ciudad_D', 'Ciudad_E', 'Ciudad_F', 'Ciudad_G'],
            p=[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.10]
        )

        # País (más internacional)
        pais = np.random.choice(
            ['Local', 'USA', 'Mexico', 'España', 'Colombia', 'China', 'Rusia'],
            p=[0.40, 0.15, 0.10, 0.10, 0.10, 0.10, 0.05]
        )

        # IDs (fraudes usan tarjetas robadas pero de usuarios reales)
        user_id = f"USER_{random.randint(1, 20000):05d}"
        card_id = f"CARD_{random.randint(1, 25000):05d}"

        # Device ID (fraudes usan devices nuevos/diferentes)
        device_id = f"DEVICE_{random.randint(25000, 50000):05d}"

        # IP Address (más variado)
        ip_address = f"{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}.{random.randint(1,255)}"

        # Features sospechosas
        distancia_ult_trans = np.random.uniform(100, 5000)  # Distancias grandes
        tiempo_desde_ult_trans = np.clip(np.random.exponential(1), 0.01, 5)  # Muy rápido
        num_trans_24h = np.clip(np.random.poisson(8), 5, 50)  # Muchas transacciones
        num_trans_7d = np.clip(np.random.poisson(30), 10, 200)

        # Monto muy diferente al promedio
        monto_promedio_usuario = np.random.uniform(50, 200)
        ratio_vs_promedio = monto / monto_promedio_usuario

        fraudulentas.append({
            'transaction_id': f"TXN_F_{i:08d}",
            'timestamp': timestamp,
            'user_id': user_id,
            'card_id': card_id,
            'monto': round(monto, 2),
            'tipo_transaccion': tipo,
            'canal': canal,
            'categoria_merchant': categoria_merchant,
            'ciudad': ciudad,
            'pais': pais,
            'device_id': device_id,
            'ip_address': ip_address,
            'distancia_ult_trans_km': round(distancia_ult_trans, 2),
            'tiempo_desde_ult_trans_h': round(tiempo_desde_ult_trans, 2),
            'num_trans_24h': num_trans_24h,
            'num_trans_7d': num_trans_7d,
            'monto_promedio_usuario': round(monto_promedio_usuario, 2),
            'ratio_vs_promedio': round(ratio_vs_promedio, 3),
            'is_fraud': 1
        })

    # Combinar y mezclar
    df = pd.DataFrame(legitimas + fraudulentas)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Agregar features adicionales
    df['hora'] = df['timestamp'].dt.hour
    df['dia_semana'] = df['timestamp'].dt.dayofweek
    df['dia_mes'] = df['timestamp'].dt.day
    df['mes'] = df['timestamp'].dt.month
    df['es_fin_semana'] = (df['dia_semana'] >= 5).astype(int)
    df['es_horario_nocturno'] = ((df['hora'] >= 0) & (df['hora'] <= 6)).astype(int)

    return df

if __name__ == "__main__":
    print("="*60)
    print("GENERADOR DE DATOS DE FRAUDE")
    print("="*60)

    # Generar dataset
    df = generar_transacciones_fraudulentas(n_samples=100000, fraud_ratio=0.001)

    # Guardar
    df.to_csv('../data/transacciones.csv', index=False)

    print(f"\n[OK] Dataset generado: {len(df):,} transacciones")
    print(f"\nDistribucion de fraude:")
    print(df['is_fraud'].value_counts())
    print(f"\nTasa de fraude: {df['is_fraud'].mean()*100:.3f}%")

    print(f"\nEstadisticas de montos:")
    print(f"Legitimas - Media: ${df[df['is_fraud']==0]['monto'].mean():.2f}, Mediana: ${df[df['is_fraud']==0]['monto'].median():.2f}")
    print(f"Fraudulentas - Media: ${df[df['is_fraud']==1]['monto'].mean():.2f}, Mediana: ${df[df['is_fraud']==1]['monto'].median():.2f}")

    print(f"\nArchivo guardado en: data/transacciones.csv")
    print("="*60)
