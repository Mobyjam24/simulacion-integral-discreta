import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Integral Estocástica Discreta")
st.write("Demostración empírica de la Transformada de Martingala.")

# 1. Controles de la interfaz web
st.sidebar.header("Parámetros")
n_pasos = st.sidebar.slider("Pasos de tiempo", 100, 1000, 500)
n_simulaciones = st.sidebar.slider("Número de trayectorias", 100, 2000, 1000)
tipo_estrategia = st.sidebar.selectbox("Estrategia de Inversión", ["Seguir tendencia", "Ir en contra"])
capital_inicial = 1000

# 2. El Mercado (Integrador / Martingala M)
np.random.seed(42)
saltos_mercado = np.random.normal(0, 1, size=(n_simulaciones, n_pasos))
precio_mercado = 100 + np.cumsum(saltos_mercado, axis=1)

# 3. La Estrategia (Integrando / Proceso Predecible C)
estrategia = np.zeros((n_simulaciones, n_pasos))
for j in range(1, n_pasos):
    # ¡LA CLAVE MATEMÁTICA! La decisión en el tiempo 'j' SOLO usa la información de 'j-1'
    if tipo_estrategia == "Seguir tendencia":
        estrategia[:, j] = np.where(precio_mercado[:, j-1] > 100, 5, -5)
    else:
        estrategia[:, j] = np.where(precio_mercado[:, j-1] > 100, -5, 5)

# 4. La Integral Estocástica (Nuestra riqueza acumulada)
# Multiplicamos nuestra apuesta por el salto real del mercado
ganancias = estrategia * saltos_mercado
riqueza_acumulada = capital_inicial + np.cumsum(ganancias, axis=1)

# Juntamos el capital inicial (día 0) con el resto de los días para la gráfica
riqueza_total = np.column_stack((np.full(n_simulaciones, capital_inicial), riqueza_acumulada))
esperanza = np.mean(riqueza_total, axis=0)

# 5. Gráfica de resultados
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(riqueza_total[:50, :].T, color='gray', alpha=0.3) # Mostramos solo 50 líneas de fondo
ax.plot(esperanza, color='red', linewidth=3, label='Esperanza Matemática')
ax.axhline(capital_inicial, color='blue', linestyle='--', label='Capital Inicial')

ax.set_title("Evolución de la Riqueza del Portafolio")
ax.legend()
st.pyplot(fig)