# MASS SmartStock

Prototipo académico en español para clasificar demanda de productos en tres niveles mediante un árbol de decisión. **Todos los datos incluidos son simulados** y no provienen de MASS ni de InRetail.

## Ejecutar en local

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python smartstock.py
streamlit run app.py
```

`python smartstock.py` genera los 1,000 registros en `data/ventas_simuladas.csv`, entrena y evalúa el modelo, y guarda métricas, matriz de confusión, árbol, modelo e importancia de variables en `artifacts/`. La semilla fija es 42. El dashboard puede generar estos archivos al iniciar si aún no existen.

## Datos y prevención de fuga

La etiqueta `nivel_demanda` se deriva de `unidades_periodo_objetivo`: Baja <15, Media 15–26, Alta ≥27. Esa columna y las unidades objetivo se excluyen de `FEATURES`. Los predictores son señales disponibles antes del periodo objetivo: categoría, precio, día, mes, promoción, stock, ventas de tres días anteriores y promedio de siete días. `codigo_producto`, `fecha_referencia` y `origen_datos` son identificadores/metadatos, no predictores.

La generación es sintética y simplificada para fines educativos. No representa la operación, surtido, ventas, precios ni resultados reales de MASS. Los resultados dependen de las reglas de simulación y no prueban utilidad comercial.

## Uso en Google Colab

1. Sube este proyecto a Google Drive o clona/carga el repositorio en Colab.
2. Instala dependencias con `!pip install -r requirements.txt`.
3. Ejecuta `!python smartstock.py`.
4. Revisa `data/ventas_simuladas.csv`, `artifacts/metricas.json`, las imágenes y el código fuente.

El dashboard Streamlit está pensado para ejecutarse localmente; en Colab se puede entrenar y analizar el modelo sin publicar el dashboard.

## Archivos clave

- `smartstock.py`: simulación, división estratificada, pipeline de codificación y árbol, métricas y visualizaciones.
- `app.py`: dashboard interactivo y formulario de predicción.
- `informe_academico.md`: informe con resultados calculados del experimento reproducible.
- `guion_exposicion.md`: explicación breve y preguntas frecuentes para la presentación.
- `MASS_SmartStock_Colab.ipynb`: cuaderno para entrenar y revisar el mismo proyecto en Google Colab.
- `data/ventas_simuladas.csv`: conjunto de datos generado.
- `artifacts/`: modelo, métricas y visualizaciones generadas.
