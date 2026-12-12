# SmartRent AI - Estimación de Arrendamientos en Colombia

Proyecto de curso - Sistemas Inteligentes (Universidad de Pamplona).
Integrantes: Daniel Felipe Luna, Natalia Sofia Niño, Brayan Gabriel Zabaleta.

## Estructura
- `Backend-IA/`: limpieza de datos (`entrenar_modelos.py`, `exploracion_modelado.ipynb`), modelo entrenado (`models/modelo_arrendamiento.joblib`), gráficas (`evidencias/`) y API REST (`api.py` con FastAPI).
- `Frontend-main/`: interfaz web en React + Vite + Tailwind CSS.

## Ejecución local
1. Backend: `pip install -r requirements.txt` y luego `python -m uvicorn api:app --reload --port 8000`
2. Frontend: `npm install` y luego `npm run dev`
