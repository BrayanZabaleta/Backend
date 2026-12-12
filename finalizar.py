import json
from pathlib import Path

fe = Path(r"C:\Users\natal\Downloads\Frontend-main\src\pages")
be = Path(r"C:\Users\natal\Downloads\Backend-IA")

# 1. Resultados.jsx
p = fe / "Resultados.jsx"
t = p.read_text(encoding="utf-8")
t = t.replace("bg-amber-50 border border-amber-200", "bg-emerald-50 border border-emerald-200")
t = t.replace("text-amber-600", "text-emerald-600").replace("text-amber-900", "text-emerald-900").replace("text-amber-800", "text-emerald-800")
t = t.replace("Resultado de simulación académica", 'Estimación generada por Inteligencia Artificial ({inmueble.modelo || "KNN Regressor"})')
t = t.replace(
    "Este valor se calcula mediante una fórmula ilustrativa\n            implementada en el frontend. No corresponde todavía\n            a una predicción de un modelo de Inteligencia Artificial\n            entrenado con datos reales.",
    "Valor calculado por un modelo de regresión entrenado con 15.684 registros reales de arrendamiento en Colombia. Es una referencia orientativa y no constituye una tasación oficial."
).replace(
    "Este valor se calcula mediante una fórmula ilustrativa\r\n            implementada en el frontend. No corresponde todavía\r\n            a una predicción de un modelo de Inteligencia Artificial\r\n            entrenado con datos reales.",
    "Valor calculado por un modelo de regresión entrenado con 15.684 registros reales de arrendamiento en Colombia. Es una referencia orientativa y no constituye una tasación oficial."
)
p.write_text(t, encoding="utf-8")

# 2. Historial.jsx
p = fe / "Historial.jsx"
t = p.read_text(encoding="utf-8")
t = t.replace("Valor simulado", "Estimado por IA").replace("Historial de datos simulados", "Historial de estimaciones con IA")
p.write_text(t, encoding="utf-8")

# 3. CompararPrecios.jsx
p = fe / "CompararPrecios.jsx"
t = p.read_text(encoding="utf-8")
t = t.replace(
    "las estimaciones simuladas guardadas en el historial.\n          No representan precios reales del mercado inmobiliario.",
    "las estimaciones generadas por el modelo de IA guardadas en el historial."
).replace(
    "las estimaciones simuladas guardadas en el historial.\r\n          No representan precios reales del mercado inmobiliario.",
    "las estimaciones generadas por el modelo de IA guardadas en el historial."
)
t = t.replace("Comparación basada en estimaciones simuladas", "Comparación basada en estimaciones del modelo de IA")
p.write_text(t, encoding="utf-8")

# 4. Dashboard.jsx
p = fe / "Dashboard.jsx"
t = p.read_text(encoding="utf-8")
t = t.replace('"1.250"', '"15.684"').replace('"Registros de ejemplo"', '"Arriendos reales en Colombia"')
t = t.replace('"$950.000"', '"KNN Regressor"').replace('"Valor mensual simulado"', '"Modelo predictivo ganador"')
t = t.replace('"86"', '"5 Modelos"').replace('"Consultas de ejemplo"', '"KNN, Ridge, Lasso, Tree, MLP"')
t = t.replace('"12"', '"Nacional"').replace('"Zonas de ejemplo"', '"Cobertura datos Colombia"')
t = t.replace("Prototipo académico con datos simulados", "Prototipo académico conectado a modelo IA real")
p.write_text(t, encoding="utf-8")

# 5. Proyecto.jsx
p = fe / "Proyecto.jsx"
t = p.read_text(encoding="utf-8")
t = t.replace(
    '{ nombre: "Machine Learning", descripcion: "Modelos de regresión para estimar precios." }',
    '{ nombre: "FastAPI y Scikit-learn", descripcion: "API REST y entrenamiento de modelos (KNN, Ridge, Lasso, Decision Tree y MLP)." }'
)
p.write_text(t, encoding="utf-8")

# 6. Notebook .ipynb y README.md
code = (be / "entrenar_modelos.py").read_text(encoding="utf-8").splitlines(keepends=True)
nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# SmartRent AI - Exploración y Entrenamiento de Modelos\n", "Dataset: Colombia Housing Properties (15,684 registros de arriendo en COP)."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code}
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5
}
(be / "exploracion_modelado.ipynb").write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

readme = """# SmartRent AI - Estimación de Arrendamientos en Colombia

Proyecto de curso - Sistemas Inteligentes (Universidad de Pamplona).
Integrantes: Daniel Felipe Luna, Natalia Sofia Niño, Brayan Gabriel Zabaleta.

## Estructura
- `Backend-IA/`: limpieza de datos (`entrenar_modelos.py`, `exploracion_modelado.ipynb`), modelo entrenado (`models/modelo_arrendamiento.joblib`), gráficas (`evidencias/`) y API REST (`api.py` con FastAPI).
- `Frontend-main/`: interfaz web en React + Vite + Tailwind CSS.

## Ejecución local
1. Backend: `pip install -r requirements.txt` y luego `python -m uvicorn api:app --reload --port 8000`
2. Frontend: `npm install` y luego `npm run dev`
"""
(be / "README.md").write_text(readme, encoding="utf-8")

print("TODO LISTO: Frontend actualizado, Notebook .ipynb y README.md creados!")