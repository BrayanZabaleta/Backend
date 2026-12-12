import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

os.makedirs("models", exist_ok=True)
os.makedirs("evidencias", exist_ok=True)

print("1. Leyendo registros de arriendo en Colombia...")
cols_usar = [
    "l3", "l4", "l5", "rooms", "bedrooms", "bathrooms",
    "surface_total", "surface_covered", "price", "currency",
    "price_period", "title", "description", "property_type", "operation_type"
]

df = pd.read_csv("data/co_properties.csv", usecols=cols_usar, low_memory=False)

# Filtrar únicamente Arriendos residenciales en COP
df = df[df["operation_type"] == "Arriendo"].copy()
df = df[df["currency"].isin(["COP", np.nan])].copy()
df = df[df["property_type"].isin(["Apartamento", "Casa"])].copy()
df = df.dropna(subset=["l3", "price"])

# Área y precio reales (eliminar errores de digitación o valores extremos)
df["area_m2"] = df["surface_total"].fillna(df["surface_covered"])
df = df.dropna(subset=["area_m2"])
df = df[(df["area_m2"] >= 15) & (df["area_m2"] <= 500)]
df = df[(df["price"] >= 350000) & (df["price"] <= 12000000)]

# Habitaciones y baños
df["habitaciones"] = df["bedrooms"].fillna(df["rooms"]).fillna(2).clip(0, 10)
df["banos"] = df["bathrooms"].fillna(1).clip(1, 8)

# Detectar Apartaestudio y comodidades desde título/descripción
texto = (df["title"].fillna("") + " " + df["description"].fillna("")).str.lower()

df["tipo_vivienda"] = np.where(
    texto.str.contains("apartaestudio|aparta estudio", regex=True),
    "Apartaestudio",
    df["property_type"]
)
df["parqueadero"] = texto.str.contains("parqueadero|garaje", regex=True).astype(int)
df["amoblado"] = texto.str.contains("amoblado|amoblada", regex=True).astype(int)
df["balcon"] = texto.str.contains(r"balc[oó]n", regex=True).astype(int)
df["terraza"] = texto.str.contains("terraza", regex=True).astype(int)
df["zonas_comunes"] = texto.str.contains(
    "zonas comunes|zona social|piscina|gimnasio|salon social|salón social|conjunto",
    regex=True
).astype(int)

# Antigüedad estimada desde descripción (estrenar = 0, usado estándar = 5)
df["antiguedad"] = np.where(texto.str.contains("estrenar|nuevo|nueva", regex=True), 0, 5)

df["ciudad"] = df["l3"].astype(str).str.strip()
df["barrio"] = df["l5"].fillna(df["l4"]).fillna("General").astype(str).str.strip()
df["precio_alquiler"] = df["price"].astype(float)

cols_finales = [
    "ciudad", "barrio", "tipo_vivienda", "area_m2", "habitaciones", "banos",
    "antiguedad", "parqueadero", "amoblado", "balcon", "terraza", "zonas_comunes",
    "precio_alquiler"
]
df_limpio = df[cols_finales].drop_duplicates()

print(f"Total registros limpios de arriendo en Colombia: {len(df_limpio):,}")

# Guardar muestra representativa (priorizando Santander + muestra nacional) para entrenamiento rápido
santander = df_limpio[df_limpio["ciudad"].isin(["Bucaramanga", "Floridablanca", "Girón", "Piedecuesta", "Cúcuta"])]
resto = df_limpio[~df_limpio.index.isin(santander.index)]
if len(resto) > 25000:
    resto = resto.sample(n=25000, random_state=42)

df_train_set = pd.concat([santander, resto]).sample(frac=1, random_state=42).reset_index(drop=True)
df_train_set.to_csv("data/arriendos_colombia_limpio.csv", index=False)
print(f"Dataset preparado para entrenamiento: {len(df_train_set):,} registros guardados en data/arriendos_colombia_limpio.csv")

# Gráficos exploratorios para el Anexo C del informe
plt.figure(figsize=(8, 4))
(df_train_set["precio_alquiler"] / 1_000_000).hist(bins=40, color="#059669", edgecolor="white")
plt.title("Distribución del Canon de Arrendamiento en Colombia")
plt.xlabel("Precio mensual (Millones COP)")
plt.ylabel("Cantidad de inmuebles")
plt.tight_layout()
plt.savefig("evidencias/distribucion_precios.png", dpi=150)
plt.close()

top_ciudades = df_train_set["ciudad"].value_counts().head(8).index
plt.figure(figsize=(9, 4))
(df_train_set[df_train_set["ciudad"].isin(top_ciudades)]
 .groupby("ciudad")["precio_alquiler"].mean().sort_values() / 1_000_000).plot(kind="barh", color="#102B46")
plt.title("Precio Promedio de Arrendamiento por Ciudad (Top 8)")
plt.xlabel("Precio promedio (Millones COP)")
plt.tight_layout()
plt.savefig("evidencias/precios_por_ciudad.png", dpi=150)
plt.close()

# 2. Preparar X e y
features_num = ["area_m2", "habitaciones", "banos", "antiguedad"]
features_bin = ["parqueadero", "amoblado", "balcon", "terraza", "zonas_comunes"]
features_cat = ["ciudad", "barrio", "tipo_vivienda"]

X = df_train_set[features_num + features_bin + features_cat]
y = df_train_set["precio_alquiler"]

# División 80% entrenamiento / 20% prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

preprocesador = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), features_num),
        ("bin", SimpleImputer(strategy="most_frequent"), features_bin),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="General")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=60, sparse_output=False))
        ]), features_cat),
    ]
)

# 3. Entrenar y comparar los 5 modelos del informe
modelos = {
    "KNN Regressor": KNeighborsRegressor(n_neighbors=7, n_jobs=-1),
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(alpha=500.0, max_iter=3000, tol=1e-2),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=42),
    "MLP Regressor": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=80, early_stopping=True, random_state=42)
}

resultados = []
mejor_modelo = None
mejor_rmse = float("inf")
nombre_mejor = ""

print("\n2. Entrenando los 5 modelos de regresión...")
for nombre, estimador in modelos.items():
    print(f"   -> Entrenando {nombre}...")
    pipe = Pipeline([
        ("prep", preprocesador),
        ("modelo", estimador)
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)

    resultados.append({
        "Modelo": nombre,
        "MAE (COP)": f"${mae:,.0f}",
        "RMSE (COP)": f"${rmse:,.0f}",
        "_rmse": rmse
    })

    if rmse < mejor_rmse:
        mejor_rmse = rmse
        mejor_modelo = pipe
        nombre_mejor = nombre

tabla = pd.DataFrame(resultados).sort_values(by="_rmse")
print("\n=== TABLA DE RESULTADOS PARA EL INFORME (SECCIÓN 4.1) ===")
print(tabla[["Modelo", "MAE (COP)", "RMSE (COP)"]].to_string(index=False))
print(f"\n>>> MEJOR MODELO SELECCIONADO: {nombre_mejor} <<<")

# Gráfico comparativo de RMSE
plt.figure(figsize=(8, 4))
plt.barh(tabla["Modelo"], tabla["_rmse"] / 1_000_000, color="#059669")
plt.title("Comparación de Error (RMSE) entre Modelos")
plt.xlabel("RMSE en Millones COP (menor es mejor)")
plt.tight_layout()
plt.savefig("evidencias/comparacion_modelos.png", dpi=150)
plt.close()

# Guardar modelo entrenado
joblib.dump({"pipeline": mejor_modelo, "nombre": nombre_mejor}, "models/modelo_arrendamiento.joblib")
print("\n¡Listo! Modelo guardado en models/modelo_arrendamiento.joblib y gráficos en evidencias/")