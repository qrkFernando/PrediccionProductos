"""Datos sintéticos, entrenamiento y artefactos para MASS SmartStock."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_PATH = DATA_DIR / "ventas_simuladas.csv"
MODEL_PATH = ARTIFACTS_DIR / "modelo_arbol.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metricas.json"
FEATURES = ["categoria", "precio_soles", "dia_semana", "mes", "promocion_activa",
            "stock_disponible", "ventas_dia_1", "ventas_dia_2", "ventas_dia_3",
            "promedio_ventas_7d"]
TARGET = "nivel_demanda"
CLASSES = ["Baja", "Media", "Alta"]


def generate_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Genera una muestra reproducible con una señal temporal simplificada."""
    rng = np.random.default_rng(seed)
    categories = np.array(["Abarrotes", "Bebidas", "Lácteos", "Limpieza", "Snacks", "Cuidado personal"])
    category_base = {"Abarrotes": 20, "Bebidas": 22, "Lácteos": 18,
                     "Limpieza": 12, "Snacks": 24, "Cuidado personal": 9}
    rows = []
    start = pd.Timestamp("2025-01-01")
    for i in range(n):
        category = str(rng.choice(categories))
        date = start + pd.Timedelta(days=int(rng.integers(0, 365)))
        price = round(float(rng.uniform(1.5, 45)), 2)
        promo = int(rng.random() < 0.22)
        stock = int(rng.integers(0, 101))
        # Señales conocidas antes del periodo objetivo.
        price_factor = (10.0 / max(price, 5.0)) ** 0.10
        weekly_mean = max(1.0, category_base[category] * price_factor * (1.0 + (date.weekday() in (4, 5)) * 0.12)
                          * (1.0 + promo * 0.18) * (1.0 + rng.normal(0, 0.22)))
        recent = np.maximum(0, rng.poisson(weekly_mean, size=7))
        avg7 = round(float(recent.mean()), 2)
        # La demanda futura depende de contexto y ventas previas, con ruido.
        units = int(max(0, round(weekly_mean * (1.0 + promo * 0.22)
                                * (1.12 if date.weekday() in (4, 5) else 1.0)
                                * (0.75 + 0.5 * min(stock, 60) / 60)
                                + rng.normal(0, 4))))
        level = "Baja" if units < 15 else ("Media" if units < 27 else "Alta")
        rows.append({
            "codigo_producto": f"SKU-{i+1:04d}", "categoria": category,
            "precio_soles": price, "dia_semana": int(date.weekday()), "mes": int(date.month),
            "promocion_activa": promo, "stock_disponible": stock,
            "ventas_dia_1": int(recent[0]), "ventas_dia_2": int(recent[1]),
            "ventas_dia_3": int(recent[2]), "promedio_ventas_7d": avg7,
            "unidades_periodo_objetivo": units, "nivel_demanda": level,
            "fecha_referencia": date.date().isoformat(), "origen_datos": "SIMULADO"
        })
    return pd.DataFrame(rows)


def build_artifacts() -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    df = generate_data()
    df.to_csv(DATA_PATH, index=False)
    X = df[FEATURES].copy()
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    prep = ColumnTransformer([("categoria", OneHotEncoder(handle_unknown="ignore"), ["categoria"])],
                             remainder="passthrough", verbose_feature_names_out=False)
    model = Pipeline([("preparacion", prep), ("arbol", DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=12, class_weight="balanced", random_state=42))])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    labels = [c for c in CLASSES if c in y.unique()]
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision_macro": precision_score(y_test, predicted, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, predicted, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, predicted, average="macro", zero_division=0),
        "classification_report": classification_report(y_test, predicted, labels=labels,
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=labels).tolist(),
        "labels": labels, "n_records": len(df), "n_train": len(X_train),
        "n_test": len(X_test), "seed": 42, "max_depth": 5,
        "feature_names": FEATURES, "classes": list(model.classes_),
        "thresholds_units": {"Baja": "<15", "Media": "15–26", "Alta": "≥27"},
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    joblib.dump({"model": model, "features": FEATURES, "classes": list(model.classes_)}, MODEL_PATH)
    clf = model.named_steps["arbol"]
    names = model.named_steps["preparacion"].get_feature_names_out()
    pd.DataFrame({"variable": names, "importancia": clf.feature_importances_}) \
        .sort_values("importancia", ascending=False).to_csv(ARTIFACTS_DIR / "importancia_variables.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    matrix = np.asarray(metrics["confusion_matrix"])
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Cantidad")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")
    ax.set(xlabel="Predicción", ylabel="Valor real", title="Matriz de confusión (prueba)")
    fig.tight_layout(); fig.savefig(ARTIFACTS_DIR / "matriz_confusion.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(23, 12))
    plot_tree(clf, feature_names=names, class_names=clf.classes_, filled=True,
              rounded=True, proportion=False, fontsize=8, ax=ax)
    fig.tight_layout(); fig.savefig(ARTIFACTS_DIR / "arbol_decision.png", dpi=160); plt.close(fig)
    return metrics


if __name__ == "__main__":
    result = build_artifacts()
    print(json.dumps({k: result[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "n_records", "n_train", "n_test", "confusion_matrix", "labels")}, ensure_ascii=False, indent=2))
