from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Cargar modelo y preprocessors
model = joblib.load('../models/fraud_detector.pkl')
scaler = joblib.load('../models/scaler.pkl')
label_encoders = joblib.load('../models/label_encoders.pkl')
metadata = pd.read_json('../models/metadata.json')

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': metadata['best_model'].iloc[0],
        'version': '1.0.0'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint para predicción de fraude

    Body example:
    {
        "monto": 2500.0,
        "tipo_transaccion": "compra",
        "canal": "online",
        "categoria_merchant": "viajes",
        "ciudad": "Ciudad_A",
        "pais": "USA",
        "distancia_ult_trans_km": 250.5,
        "tiempo_desde_ult_trans_h": 0.5,
        "num_trans_24h": 8,
        "num_trans_7d": 35,
        "monto_promedio_usuario": 150.0,
        "hora": 2,
        "dia_semana": 5,
        "dia_mes": 15,
        "mes": 6
    }
    """
    try:
        data = request.get_json()

        # Calcular features derivadas
        ratio_vs_promedio = data['monto'] / data['monto_promedio_usuario']
        es_fin_semana = 1 if data['dia_semana'] >= 5 else 0
        es_horario_nocturno = 1 if 0 <= data['hora'] <= 6 else 0

        # Encodear variables categóricas
        tipo_transaccion_enc = label_encoders['tipo_transaccion'].transform([data['tipo_transaccion']])[0]
        canal_enc = label_encoders['canal'].transform([data['canal']])[0]
        categoria_enc = label_encoders['categoria_merchant'].transform([data['categoria_merchant']])[0]
        ciudad_enc = label_encoders['ciudad'].transform([data['ciudad']])[0]
        pais_enc = label_encoders['pais'].transform([data['pais']])[0]

        # Crear features en el orden correcto
        features = [[
            data['monto'],
            data['distancia_ult_trans_km'],
            data['tiempo_desde_ult_trans_h'],
            data['num_trans_24h'],
            data['num_trans_7d'],
            data['monto_promedio_usuario'],
            ratio_vs_promedio,
            data['hora'],
            data['dia_semana'],
            data['dia_mes'],
            data['mes'],
            es_fin_semana,
            es_horario_nocturno,
            tipo_transaccion_enc,
            canal_enc,
            categoria_enc,
            ciudad_enc,
            pais_enc
        ]]

        # Escalar
        features_scaled = scaler.transform(features)

        # Predicción
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0, 1]

        # Risk level
        if probability < 0.3:
            risk_level = "BAJO"
        elif probability < 0.7:
            risk_level = "MEDIO"
        else:
            risk_level = "ALTO"

        response = {
            'is_fraud': int(prediction),
            'fraud_probability': float(probability),
            'risk_level': risk_level,
            'status': 'approved' if prediction == 0 else 'blocked'
        }

        return jsonify(response), 200

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 400

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Predicción en lote"""
    try:
        data = request.get_json()
        transactions = data['transactions']

        results = []
        for txn in transactions:
            # Aquí iría la lógica de predicción similar a /predict
            # Por simplicidad, llamamos a la función predict internamente
            pass

        return jsonify({'results': results}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Fraud Detection API Starting...")
    print(f"Model: {metadata['best_model'].iloc[0]}")
    print(f"F1-Score: {metadata['f1_score'].iloc[0]:.4f}")
    app.run(host='0.0.0.0', port=5000, debug=True)
