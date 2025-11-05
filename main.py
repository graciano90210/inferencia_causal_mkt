import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from econml.dml import CausalForestDML

print("¡Bibliotecas de Inferencia Causal cargadas!")

# --- SIMULACIÓN DE DATOS ---
# Vamos a crear un escenario empresarial

np.random.seed(42)
n_samples = 10000  # 10,000 clientes

# 1. Variables de Confusión (Confounders) - Cosas que afectan TODO
# W1: Historial de compras (un número de 0 a 10)
W_historial_compras = np.random.uniform(0, 10, n_samples)
# W2: Antigüedad del cliente (días)
W_antiguedad = np.random.randint(30, 3650, n_samples)
# W3: Edad
W_edad = np.random.randint(18, 70, n_samples)

# 2. El Tratamiento (T) - El Cupón de 20%
# IMPORTANTE: Hacemos que la asignación del cupón NO sea aleatoria.
# La gente con 'más historial' y 'más edad' tiene MÁS probabilidad de recibirlo.
# ¡Esto crea nuestro SESGO DE SELECCIÓN!
prob_cupon = 1 / (1 + np.exp(-(
    -2.0 + (W_historial_compras * 0.3) + (W_edad * 0.05)
)))
T_cupon = (np.random.rand(n_samples) < prob_cupon).astype(int) # 1 si recibe, 0 si no

# 3. El Resultado (Y) - Gasto del cliente en el mes
# El "Efecto Causal Verdadero" que queremos encontrar será de $15
# Es decir, el cupón CAUSA que la gente gaste $15 más, en promedio.
TRUE_TREATMENT_EFFECT = 15

# El gasto base depende de las variables de confusión
gasto_base = 50 + (W_historial_compras * 5) + (W_antiguedad * 0.1) + np.random.normal(0, 5, n_samples)

# El gasto final (Y) es el gasto base + el efecto del cupón (si lo recibió)
Y_gasto_final = gasto_base + (T_cupon * TRUE_TREATMENT_EFFECT) + np.random.normal(0, 2, n_samples) # Añadimos ruido

# --- Creación de nuestro DataFrame ---
data = pd.DataFrame({
    'Gasto_Final_Y': Y_gasto_final,
    'Recibio_Cupon_T': T_cupon,
    'Historial_Compras_W1': W_historial_compras,
    'Antiguedad_W2': W_antiguedad,
    'Edad_W3': W_edad
})

print("\n--- Datos Simulados (Head) ---")
print(data.head())
print(f"\nTotal de clientes que recibieron cupón: {data['Recibio_Cupon_T'].sum()}")

# --- LECCIÓN 1.5: EL ANÁLISIS SIMPLE (Y ERRÓNEO) ---

# 1. Calcular el gasto promedio del grupo "Tratado" (recibió cupón)
gasto_con_cupon = data[data['Recibio_Cupon_T'] == 1]['Gasto_Final_Y'].mean()

# 2. Calcular el gasto promedio del grupo "Control" (NO recibió cupón)
gasto_sin_cupon = data[data['Recibio_Cupon_T'] == 0]['Gasto_Final_Y'].mean()

# 3. Restar para ver el "efecto"
efecto_simple = gasto_con_cupon - gasto_sin_cupon

print("\n--- Análisis Simple (El Error) ---")
print(f"Gasto promedio CON cupón: ${gasto_con_cupon:.2f}")
print(f"Gasto promedio SIN cupón: ${gasto_sin_cupon:.2f}")
print(f"Efecto simple (erróneo): ${efecto_simple:.2f}")

# --- LECCIÓN 2: LA SOLUCIÓN CON DOBLE MACHINE LEARNING (DML) ---
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
print("\n--- Iniciando Lección 2: Doble Machine Learning ---")

# 1. Definir nuestras variables (W, T, Y)
# W = Confounders (las variables de confusión)
W = data[['Historial_Compras_W1', 'Antiguedad_W2', 'Edad_W3']]
# T = Treatment (el tratamiento - cupón)
T = data['Recibio_Cupon_T']
# Y = Outcome (el resultado - gasto)
Y = data['Gasto_Final_Y']

# 2. Inicializar el estimador CausalForestDML
# Le pasamos los modelos que usará "por dentro"
# model_y: El que predice el gasto (un Regresor)
# model_t: El que predice el cupón (un Clasificador)
est = CausalForestDML(
    model_y=RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42),
    model_t=RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42),
    discrete_treatment=True,  # <--- ¡LA LÍNEA CLAVE!
    random_state=42
)

# 3. Entrenar el modelo causal
# .fit() le enseña al modelo a "separar" el sesgo del efecto real
print("Entrenando el modelo DML... (Esto puede tardar unos segundos)")
est.fit(Y, T, X=W, W=W)
print("¡Modelo DML entrenado!")

# 4. Obtener el efecto causal promedio (ATE - Average Treatment Effect)
# Esta es la pregunta: En promedio, ¿cuál fue el efecto del cupón?
efecto_causal_promedio = est.ate(W)

print("\n--- Resultados de Inferencia Causal (DML) ---")
print(f"VERDADERO EFECTO (que escondimos): $15.00")
print(f"EFECTO SIMPLE (erróneo):         ${efecto_simple:.2f}")
print(f"EFECTO CAUSAL (DML):             ${efecto_causal_promedio:.2f}")

import matplotlib.pyplot as plt
import seaborn as sns

print("\n--- Iniciando Lección 3: Efectos Heterogéneos (CATE) ---")

# 1. Pedirle al modelo el efecto INDIVIDUAL (CATE) para cada cliente
# Usamos el mismo .effect() pero pasándole las features (X) de todos
cate_effects = est.effect(W)
data['Efecto_Causal_Individual'] = cate_effects

print("Efectos individuales calculados. Veamos los 5 primeros:")
print(data[['Historial_Compras_W1', 'Edad_W3', 'Efecto_Causal_Individual']].head())

# 2. Análisis: ¿En quién funciona mejor?
# Vamos a ver si el efecto es mayor para clientes con MÁS historial de compras
# (Esto es una hipótesis de negocio)
print("\n--- Análisis de CATE ---")
print("Efecto promedio (general):")
print(f"  ${data['Efecto_Causal_Individual'].mean():.2f} (Coincide con nuestro ATE de $14.61)")

print("\nEfecto promedio por 'tipo' de cliente (Segmentación):")
# Segmentamos a los clientes en "Bajo Historial" vs "Alto Historial"
# (Usamos la mediana como punto de corte)
mediana_historial = data['Historial_Compras_W1'].median()
efecto_bajo_historial = data[data['Historial_Compras_W1'] < mediana_historial]['Efecto_Causal_Individual'].mean()
efecto_alto_historial = data[data['Historial_Compras_W1'] >= mediana_historial]['Efecto_Causal_Individual'].mean()

print(f"  Efecto en clientes con BAJO historial (< {mediana_historial:.1f}): ${efecto_bajo_historial:.2f}")
print(f"  Efecto en clientes con ALTO historial (>= {mediana_historial:.1f}): ${efecto_alto_historial:.2f}")


# 3. Visualización (¡La parte favorita de la dirección!)
# Un histograma de todos los efectos individuales
plt.figure(figsize=(10, 6))
sns.histplot(data['Efecto_Causal_Individual'], kde=True, bins=30)
plt.title('Distribución de los Efectos Causales del Cupón (CATE)')
plt.xlabel('Efecto Causal Estimado (en $)')
plt.ylabel('Cantidad de Clientes')
plt.axvline(data['Efecto_Causal_Individual'].mean(), color='red', linestyle='--', label=f'Efecto Promedio (${data["Efecto_Causal_Individual"].mean():.2f})')
plt.legend()
plt.grid(True)
plt.show()

print("\n¡Análisis CATE completo! Revisa el gráfico que se generará.")