import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# 1. Configuración de la página web
st.set_page_config(page_title="Simulación Integral Estocástica", page_icon="📈")
st.title("Integral Estocástica Discreta 📈")
st.markdown("""
Esta aplicación demuestra empíricamente que la transformada de martingala de un proceso 
predecible respecto a una martingala da como resultado una martingala.
""")

# 2. Barra lateral interactiva
st.sidebar.header("Parámetros de la Simulación")
n_pasos = st.sidebar.slider("Pasos de tiempo (n)", min_value=100, max_value=1000, value=500, step=100)
n_simulaciones = st.sidebar.slider("Número de Trayectorias", min_value=100, max_value=2000, value=1000, step=100)
capital_inicial = st.sidebar.number_input("Capital Inicial", min_value=100, value=1000)

# 3. Lógica matemática
np.random.seed(42)

# El Integrador (Mercado)
cambios_precio = np.random.normal(loc=0, scale=1, size=(n_simulaciones, n_pasos))
precio_mercado = 100 + np.cumsum(cambios_precio, axis=1)
precio_mercado = np.hstack([np.full((n_simulaciones, 1), 100), precio_mercado])

# El Integrando (Estrategia Predecible)
estrategia = np.zeros((n_simulaciones, n_pasos))
for j in range(1, n_pasos):
    estrategia[:, j] = np.where(precio_mercado[:, j-1] < precio_mercado[:, j-2], 5, -5)

# La Integral Estocástica (Riqueza)
riqueza = np.zeros((n_simulaciones, n_pasos + 1))
riqueza[:, 0] = capital_inicial

for j in range(n_pasos):
    ganancia_paso = estrategia[:, j] * (precio_mercado[:, j+1] - precio_mercado[:, j])
    riqueza[:, j+1] = riqueza[:, j] + ganancia_paso

esperanza_riqueza = np.mean(riqueza, axis=0)

# 4. Generación de la gráfica
fig, ax = plt.subplots(figsize=(10, 6))

# Dibujar trayectorias grises (solo mostramos 50 para no saturar la web)
for i in range(min(50, n_simulaciones)):
    ax.plot(riqueza[i, :], color='gray', alpha=0.2)
    
# Dibujar la esperanza
ax.plot(esperanza_riqueza, color='red', linewidth=3, label='Esperanza Matemática')
ax.axhline(y=capital_inicial, color='blue', linestyle='--', label='Capital Inicial')

ax.set_title('Simulación de la Integral Estocástica Discreta', fontsize=14)
ax.set_xlabel('Pasos de Tiempo', fontsize=12)
ax.set_ylabel('Riqueza del Portafolio', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.4)

# 5. Mostrar la gráfica en Streamlit
st.pyplot(fig)

st.success("Nota como la esperanza matemática (línea roja) se mantiene sobre el capital inicial, comprobando el teorema.")