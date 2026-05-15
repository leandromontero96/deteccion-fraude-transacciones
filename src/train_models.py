import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, f1_score, accuracy_score,
    precision_score, recall_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionModel:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def load_data(self):
        """Cargar datos"""
        print("Cargando datos...")
        self.df = pd.read_csv(self.data_path)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        print(f"Dataset cargado: {self.df.shape}")
        print(f"Tasa de fraude: {self.df['is_fraud'].mean()*100:.3f}%")
        return self

    def preprocess_data(self):
        """Preprocesar datos"""
        print("\nPreprocesando datos...")

        # Codificar variables categóricas
        categorical_cols = ['tipo_transaccion', 'canal', 'categoria_merchant', 'ciudad', 'pais']

        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col + '_encoded'] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le

        # Features para el modelo
        feature_cols = [
            'monto', 'distancia_ult_trans_km', 'tiempo_desde_ult_trans_h',
            'num_trans_24h', 'num_trans_7d', 'monto_promedio_usuario',
            'ratio_vs_promedio', 'hora', 'dia_semana', 'dia_mes', 'mes',
            'es_fin_semana', 'es_horario_nocturno',
            'tipo_transaccion_encoded', 'canal_encoded',
            'categoria_merchant_encoded', 'ciudad_encoded', 'pais_encoded'
        ]

        X = self.df[feature_cols]
        y = self.df['is_fraud']

        # Split train/test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Escalar features
        self.X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(self.X_train),
            columns=feature_cols,
            index=self.X_train.index
        )

        self.X_test_scaled = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=feature_cols,
            index=self.X_test.index
        )

        print(f"Train set: {self.X_train.shape}, Test set: {self.X_test.shape}")
        print(f"Fraude - Train: {self.y_train.mean()*100:.3f}%, Test: {self.y_test.mean()*100:.3f}%")

        return self

    def train_models_with_imbalance_handling(self):
        """Entrenar modelos con técnicas para datos desbalanceados"""
        print("\n" + "="*60)
        print("ENTRENANDO MODELOS (con manejo de desbalance)")
        print("="*60)

        # 1. Baseline - Random Forest sin balanceo
        print("\n[1/5] Random Forest (Baseline - sin balanceo)...")
        rf_baseline = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        rf_baseline.fit(self.X_train_scaled, self.y_train)
        self.evaluate_model(rf_baseline, "RF_Baseline")

        # 2. Random Forest con class_weight
        print("\n[2/5] Random Forest (class_weight='balanced')...")
        rf_balanced = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        rf_balanced.fit(self.X_train_scaled, self.y_train)
        self.evaluate_model(rf_balanced, "RF_Balanced")

        # 3. XGBoost con scale_pos_weight
        print("\n[3/5] XGBoost (scale_pos_weight)...")
        scale_pos_weight = (self.y_train == 0).sum() / (self.y_train == 1).sum()
        xgb_model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric='logloss'
        )
        xgb_model.fit(self.X_train_scaled, self.y_train)
        self.evaluate_model(xgb_model, "XGBoost")

        # 4. Random Forest con SMOTE
        print("\n[4/5] Random Forest + SMOTE...")
        smote_pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42, k_neighbors=5)),
            ('classifier', RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ))
        ])
        smote_pipeline.fit(self.X_train_scaled, self.y_train)
        self.evaluate_model(smote_pipeline, "RF_SMOTE")

        # 5. Isolation Forest (unsupervised anomaly detection)
        print("\n[5/5] Isolation Forest (Anomaly Detection)...")
        iso_forest = IsolationForest(
            contamination=0.001,  # Aproximadamente 0.1% esperado de fraude
            random_state=42,
            n_jobs=-1
        )
        iso_forest.fit(self.X_train_scaled)

        # Isolation Forest predice -1 para anomalías, 1 para normal
        y_pred_iso = iso_forest.predict(self.X_test_scaled)
        y_pred_iso = np.where(y_pred_iso == -1, 1, 0)  # Convertir a 0/1

        # Evaluación manual para Isolation Forest
        self.results["IsolationForest"] = {
            'model': iso_forest,
            'y_pred': y_pred_iso,
            'y_pred_proba': None,  # No tiene predict_proba
            'precision': precision_score(self.y_test, y_pred_iso),
            'recall': recall_score(self.y_test, y_pred_iso),
            'f1_score': f1_score(self.y_test, y_pred_iso),
            'accuracy': accuracy_score(self.y_test, y_pred_iso)
        }

        print(f"\nIsolationForest Results:")
        print(f"  Precision: {self.results['IsolationForest']['precision']:.4f}")
        print(f"  Recall: {self.results['IsolationForest']['recall']:.4f}")
        print(f"  F1-Score: {self.results['IsolationForest']['f1_score']:.4f}")

        return self

    def evaluate_model(self, model, model_name):
        """Evaluar un modelo"""
        # Predicciones
        y_pred = model.predict(self.X_test_scaled)

        # Métricas
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        accuracy = accuracy_score(self.y_test, y_pred)

        # ROC-AUC (solo si tiene predict_proba)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(self.X_test_scaled)[:, 1]
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        else:
            y_pred_proba = None
            roc_auc = None

        self.results[model_name] = {
            'model': model,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': accuracy,
            'roc_auc': roc_auc
        }

        print(f"\n{model_name} Results:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        if roc_auc:
            print(f"  ROC-AUC: {roc_auc:.4f}")

    def analyze_best_model(self):
        """Análisis detallado del mejor modelo"""
        print("\n" + "="*60)
        print("ANALISIS DEL MEJOR MODELO")
        print("="*60)

        # Mejor modelo por F1-Score (balance entre precision y recall)
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        best_result = self.results[best_model_name]

        print(f"\nMejor modelo: {best_model_name}")
        print(f"F1-Score: {best_result['f1_score']:.4f}")
        print(f"Precision: {best_result['precision']:.4f}")
        print(f"Recall: {best_result['recall']:.4f}")

        # Confusion matrix
        cm = confusion_matrix(self.y_test, best_result['y_pred'])
        print("\nConfusion Matrix:")
        print(cm)

        # Calcular impacto de negocio
        self.calculate_business_impact(cm, best_model_name)

        return self

    def calculate_business_impact(self, cm, model_name):
        """Calcular impacto de negocio"""
        print("\n" + "="*60)
        print("IMPACTO DE NEGOCIO")
        print("="*60)

        TN, FP, FN, TP = cm.ravel()

        # Supuestos de negocio
        monto_promedio_fraude = self.df[self.df['is_fraud'] == 1]['monto'].mean()
        monto_promedio_legitimo = self.df[self.df['is_fraud'] == 0]['monto'].mean()

        # Costos
        costo_FP = FP * 5  # Costo de investigar falso positivo
        costo_FN = FN * monto_promedio_fraude  # Pérdida por fraude no detectado

        # Ahorros
        ahorro_TP = TP * monto_promedio_fraude  # Fraudes detectados y evitados

        # Transacciones legítimas procesadas
        ingreso_TN = TN * (monto_promedio_legitimo * 0.03)  # 3% comisión

        beneficio_neto = ahorro_TP + ingreso_TN - costo_FP - costo_FN

        print(f"\nMonto promedio fraude: ${monto_promedio_fraude:,.2f}")
        print(f"Monto promedio legitimo: ${monto_promedio_legitimo:,.2f}")

        print(f"\nAhorros por deteccion (TP): ${ahorro_TP:,.2f}")
        print(f"Ingresos por transacciones legitimas (TN): ${ingreso_TN:,.2f}")
        print(f"Costo de falsos positivos (FP): ${costo_FP:,.2f}")
        print(f"Perdidas por fraudes no detectados (FN): ${costo_FN:,.2f}")

        print(f"\nBENEFICIO NETO: ${beneficio_neto:,.2f}")

        # Tasa de detección
        detection_rate = TP / (TP + FN) * 100
        false_positive_rate = FP / (FP + TN) * 100

        print(f"\nTasa de deteccion de fraude: {detection_rate:.2f}%")
        print(f"Tasa de falsos positivos: {false_positive_rate:.3f}%")

    def plot_results(self):
        """Generar gráficos"""
        print("\nGenerando graficos...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Comparación de métricas
        ax = axes[0, 0]
        model_names = list(self.results.keys())
        metrics = {
            'Precision': [self.results[m]['precision'] for m in model_names],
            'Recall': [self.results[m]['recall'] for m in model_names],
            'F1-Score': [self.results[m]['f1_score'] for m in model_names]
        }

        x = np.arange(len(model_names))
        width = 0.25

        for i, (metric, values) in enumerate(metrics.items()):
            ax.bar(x + i*width, values, width, label=metric)

        ax.set_xlabel('Modelos')
        ax.set_ylabel('Score')
        ax.set_title('Comparacion de Metricas')
        ax.set_xticks(x + width)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. ROC Curves (solo modelos con predict_proba)
        ax = axes[0, 1]
        for name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, result['y_pred_proba'])
                ax.plot(fpr, tpr, label=f"{name} (AUC={result['roc_auc']:.3f})")

        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Precision-Recall Curves
        ax = axes[1, 0]
        for name, result in self.results.items():
            if result['y_pred_proba'] is not None:
                precision, recall, _ = precision_recall_curve(self.y_test, result['y_pred_proba'])
                ax.plot(recall, precision, label=name)

        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Feature Importance (mejor modelo con atributo)
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        best_model = self.results[best_model_name]['model']

        # Obtener modelo base si es pipeline
        if hasattr(best_model, 'named_steps'):
            model_for_importance = best_model.named_steps['classifier']
        else:
            model_for_importance = best_model

        if hasattr(model_for_importance, 'feature_importances_'):
            ax = axes[1, 1]
            importances = model_for_importance.feature_importances_
            indices = np.argsort(importances)[-15:]

            ax.barh(range(len(indices)), importances[indices])
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels(self.X_train_scaled.columns[indices])
            ax.set_xlabel('Importance')
            ax.set_title(f'Top 15 Features - {best_model_name}')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('../models/fraud_model_evaluation.png', dpi=300, bbox_inches='tight')
        print("Graficos guardados en: models/fraud_model_evaluation.png")

        return self

    def save_models(self):
        """Guardar modelos"""
        print("\nGuardando modelos...")

        # Guardar mejor modelo
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        best_model = self.results[best_model_name]['model']

        joblib.dump(best_model, '../models/fraud_detector.pkl')
        joblib.dump(self.scaler, '../models/scaler.pkl')
        joblib.dump(self.label_encoders, '../models/label_encoders.pkl')

        # Metadata
        metadata = {
            'best_model': best_model_name,
            'f1_score': self.results[best_model_name]['f1_score'],
            'precision': self.results[best_model_name]['precision'],
            'recall': self.results[best_model_name]['recall'],
            'features': list(self.X_train_scaled.columns)
        }

        pd.DataFrame([metadata]).to_json('../models/metadata.json', orient='records')

        print(f"Mejor modelo ({best_model_name}) guardado")

        return self


def main():
    model = FraudDetectionModel('../data/transacciones.csv')

    model.load_data() \
         .preprocess_data() \
         .train_models_with_imbalance_handling() \
         .analyze_best_model() \
         .plot_results() \
         .save_models()

    print("\n" + "="*60)
    print("PROCESO COMPLETADO")
    print("="*60)


if __name__ == "__main__":
    main()
