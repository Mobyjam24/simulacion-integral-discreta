import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.title("Integral de Itô (Continua)")
st.write("Demostración empírica mediante el Método de Euler-Maruyama.")

# 1. Controles de la interfaz web
st.sidebar.header("Parámetros")
tiempo_total = st.sidebar.slider("Tiempo Total (T)", 1, 10, 1)
n_pasos = st.sidebar.slider("Subdivisiones de tiempo (N)", 100, 2000, 500)
n_simulaciones = st.sidebar.slider("Número de trayectorias", 100, 2000, 1000)
tipo_estrategia = st.sidebar.selectbox("Estrategia (Proceso Adaptado)", ["Seguir tendencia", "Ir en contra"])
capital_inicial = 1000

# 2. El Integrador: Movimiento Browniano (W_t)
np.random.seed(42)
dt = tiempo_total / n_pasos  # Diferencial de tiempo continuo
# Los incrementos del Browniano escalan con la raíz del tiempo (sqrt(dt))
dW = np.random.normal(0, np.sqrt(dt), size=(n_simulaciones, n_pasos))

# Construimos las trayectorias continuas del Movimiento Browniano (iniciando en 0)
W_t = np.column_stack((np.zeros(n_simulaciones), np.cumsum(dW, axis=1)))

# 3. El Integrando: La Estrategia Continua (H_t)
# ¡LA CLAVE MATEMÁTICA! Evaluación por la IZQUIERDA. 
# La decisión en el intervalo [t, t+dt] SOLO usa la información de W_t (el inicio del intervalo)
estrategia_H = np.zeros((n_simulaciones, n_pasos))

if tipo_estrategia == "Seguir tendencia":
    estrategia_H = np.where(W_t[:, :-1] > 0, 5, -5)
else:
    estrategia_H = np.where(W_t[:, :-1] > 0, -5, 5)

# 4. Aproximación de Euler-Maruyama para la Integral de Itô
# I_t = \int H_s dW_s  --->  Suma de H_{t_i} * (W_{t_{i+1}} - W_{t_i})
ganancias = estrategia_H * dW
riqueza_acumulada = capital_inicial + np.cumsum(ganancias, axis=1)

# Juntamos el capital inicial con el resto de la trayectoria
riqueza_total = np.column_stack((np.full(n_simulaciones, capital_inicial), riqueza_acumulada))
esperanza = np.mean(riqueza_total, axis=0)

# Eje de tiempo real continuo
tiempo = np.linspace(0, tiempo_total, n_pasos + 1)

# 5. Gráfica de resultados
fig, ax = plt.subplots(figsize=(10, 5))
# Mostramos solo 50 líneas de fondo para no saturar la vista
ax.plot(tiempo, riqueza_total[:50, :].T, color='gray', alpha=0.3) 
ax.plot(tiempo, esperanza, color='red', linewidth=3, label='Esperanza $\mathbb{E}[I_t]$')
ax.axhline(capital_inicial, color='blue', linestyle='--', label='Capital Inicial $I_0$')

ax.set_title("Evolución de la Riqueza (Integral de Itô)")
ax.set_xlabel("Tiempo (t)")
ax.set_ylabel("Riqueza de la Cartera ($)")
ax.legend()
st.pyplot(fig)