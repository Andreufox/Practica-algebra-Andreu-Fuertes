import matplotlib.pyplot as plt
import pandas as pd
from ucimlrepo import fetch_ucirepo 

# 1. Cargar el dataset (Esto es lo que necesita 'ucimlrepo')
print("Descargando datos del servidor UCI...")
auto_mpg = fetch_ucirepo(id=9) 

# Extraemos las tablas de datos
X = auto_mpg.data.features 
y = auto_mpg.data.targets

# 2. Tu función visualiza
def visualiza(df, y_data, nombre_columna):
    plt.figure(figsize=(8, 5))
    
    # Limpieza rápida: convertir a número por si hay texto
    x_values = pd.to_numeric(df[nombre_columna], errors='coerce')
    
    plt.scatter(x_values, y_data, color='blue', alpha=0.5)
    plt.title(f'Consumo (mpg) vs {nombre_columna}')
    plt.xlabel(nombre_columna)
    plt.ylabel('Millas por galón (mpg)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

# 3. LLAMADA CORRECTA (Usando las variables X e y que acabamos de cargar)
visualiza(X, y, 'horsepower')


import numpy as np

def pesos_ols(X_data, y_data):
    # Convertimos los datos de la columna 'weight' a una matriz de números
    X_mat = X_data[['weight']].to_numpy()
    y_mat = y_data.to_numpy()
    
    # Añadimos una columna de "unos" para que la recta no tenga que salir obligatoriamente del punto (0,0)
    X_bias = np.c_[np.ones(X_mat.shape[0]), X_mat]
    
    # Aplicamos la fórmula: w = (X^T * X)^-1 * X^T * y
    w = np.linalg.inv(X_bias.T @ X_bias) @ X_bias.T @ y_mat
    return w

# Calculamos y mostramos la recta
w = pesos_ols(X, y)
print(f"La ecuación es: MPG = {w[0][0]:.2f} + ({w[1][0]:.4f} * Peso)")