import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Integral Estocástica Discreta",
    page_icon="📈",
    layout="wide",
)

st.title("Integral Estocástica Discreta 📈")
st.markdown(
    """
    Demostración empírica de que la **transformada de martingala** de un proceso
    predecible respecto a una martingala produce otra martingala: $\\;E[W_n] = W_0$.
    """
)

# ── Barra lateral ────────────────────────────────────────────────────────────
st.sidebar.header("Parámetros")

n_pasos = st.sidebar.slider("Pasos de tiempo (n)", 100, 1000, 500, 100)
n_simulaciones = st.sidebar.slider("Trayectorias", 200, 3000, 1000, 100)
capital_inicial = st.sidebar.number_input("Capital inicial (W₀)", 100, 10000, 1000, 100)
n_visibles = st.sidebar.slider("Trayectorias visibles", 10, 200, 60, 10)

st.sidebar.markdown("---")
st.sidebar.subheader("Estrategia predecible (Hₙ)")
estrategia_nombre = st.sidebar.radio(
    "Tipo de integrando",
    ["Momentum", "Contrarian", "Aleatorio", "Constante"],
    help=(
        "**Momentum**: apuesta a que el precio sigue la tendencia.\n\n"
        "**Contrarian**: apuesta a reversión a la media.\n\n"
        "**Aleatorio**: signo aleatorio, ±5.\n\n"
        "**Constante**: siempre +5 (estrategia buy-and-hold)."
    ),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Visualización")
show_precio = st.sidebar.checkbox("Mostrar gráfico de precio", value=True)
color_tray = st.sidebar.color_picker("Color trayectorias", "#9E9E9E")
seed = st.sidebar.number_input("Semilla aleatoria", 0, 9999, 42)

# ── Simulación ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Simulando…")
def simular(n, n_sim, capital, estrategia, semilla):
    rng = np.random.default_rng(semilla)

    # Integrador: incrementos del mercado (diferencias de una martingala)
    dM = rng.standard_normal((n_sim, n))
    precio = np.hstack([
        np.full((n_sim, 1), 100.0),
        100.0 + np.cumsum(dM, axis=1),
    ])  # shape (n_sim, n+1)

    # Integrando: estrategia PREDECIBLE (usa solo info hasta t-1)
    H = np.zeros((n_sim, n))
    if estrategia == "Momentum":
        # H_j = signo del último incremento conocido
        for j in range(1, n):
            H[:, j] = np.where(precio[:, j] > precio[:, j - 1], 5.0, -5.0)
    elif estrategia == "Contrarian":
        for j in range(1, n):
            H[:, j] = np.where(precio[:, j] < precio[:, j - 1], 5.0, -5.0)
    elif estrategia == "Aleatorio":
        signos = rng.choice([-5.0, 5.0], size=(n_sim, n))
        H[:, 1:] = signos[:, 1:]   # H_0 = 0 para garantizar predictibilidad
    else:  # Constante
        H[:, :] = 5.0

    # Integral estocástica discreta: W_n = W_0 + Σ H_j · ΔM_j
    ganancia = H * dM                        # elemento a elemento
    W = np.hstack([
        np.full((n_sim, 1), float(capital)),
        float(capital) + np.cumsum(ganancia, axis=1),
    ])  # shape (n_sim, n+1)

    esperanza   = W.mean(axis=0)
    varianza    = W.var(axis=0)
    std         = np.sqrt(varianza)
    riqueza_fin = W[:, -1]

    return precio, W, esperanza, std, riqueza_fin

precio, W, esperanza, std, riqueza_fin = simular(
    n_pasos, n_simulaciones, capital_inicial, estrategia_nombre, int(seed)
)

# ── Métricas ─────────────────────────────────────────────────────────────────
E_final  = esperanza[-1]
std_final = std[-1]
sesgo_pct = (E_final - capital_inicial) / capital_inicial * 100
p_ganancia = (riqueza_fin > capital_inicial).mean() * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("E[Wₙ]",       f"${E_final:,.0f}",    help="Esperanza de la riqueza final")
col2.metric("σ(Wₙ)",       f"${std_final:,.0f}",  help="Desviación estándar final")
col3.metric("Sesgo vs W₀", f"{sesgo_pct:+.3f}%",  help="(E[Wₙ]−W₀)/W₀ × 100")
col4.metric("P(ganancia)", f"{p_ganancia:.1f}%",  help="Fracción de trayectorias con Wₙ > W₀")

st.markdown("---")

# ── Pestañas de gráficos ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Trayectorias",
    "📊 Distribución final",
    "📉 Varianza en tiempo",
    "🔬 Precio del mercado",
])

tiempo = np.arange(n_pasos + 1)

# Estilo global de matplotlib
plt.rcParams.update({
    "figure.facecolor":  "none",
    "axes.facecolor":    "none",
    "axes.edgecolor":    "#555",
    "axes.labelcolor":   "#DDD",
    "xtick.color":       "#AAA",
    "ytick.color":       "#AAA",
    "text.color":        "#EEE",
    "grid.color":        "#333",
    "grid.linewidth":    0.5,
    "font.size":         11,
})

# ── Tab 1: Trayectorias ───────────────────────────────────────────────────────
with tab1:
    fig, ax = plt.subplots(figsize=(11, 5))

    idx_vis = np.random.default_rng(0).choice(n_simulaciones, size=min(n_visibles, n_simulaciones), replace=False)
    for i in idx_vis:
        ax.plot(tiempo, W[i], color=color_tray, alpha=0.25, linewidth=0.7)

    ax.plot(tiempo, esperanza, color="#1DB954", linewidth=2.5, label="E[Wₙ] (esperanza)")
    ax.fill_between(tiempo, esperanza - std, esperanza + std,
                    color="#1DB954", alpha=0.12, label="±1σ")
    ax.axhline(capital_inicial, color="#4FC3F7", linewidth=1.4,
               linestyle="--", label=f"W₀ = ${capital_inicial:,}")

    ax.set_xlabel("Pasos de tiempo")
    ax.set_ylabel("Riqueza Wₙ ($)")
    ax.set_title(f"Integral estocástica — estrategia {estrategia_nombre}")
    ax.legend(loc="upper left", framealpha=0.15)
    ax.grid(True)
    st.pyplot(fig)

    st.info(
        f"La banda verde (±1σ) crece como **√n** — evidencia de la isometría de Itô discreta. "
        f"La línea de esperanza permanece en ≈ ${capital_inicial:,}, confirmando la propiedad de martingala."
    )

# ── Tab 2: Histograma distribución final ─────────────────────────────────────
with tab2:
    fig, ax = plt.subplots(figsize=(11, 5))

    lim = np.percentile(np.abs(riqueza_fin - capital_inicial), 99) * 1.2
    bins = np.linspace(capital_inicial - lim, capital_inicial + lim, 60)

    ganancias = riqueza_fin[riqueza_fin >= capital_inicial]
    perdidas  = riqueza_fin[riqueza_fin <  capital_inicial]

    ax.hist(ganancias, bins=bins, color="#1DB954", alpha=0.75, label="Ganancia")
    ax.hist(perdidas,  bins=bins, color="#E53935", alpha=0.75, label="Pérdida")
    ax.axvline(E_final,          color="#FFD54F", linewidth=2,   linestyle="-",  label=f"E[Wₙ] = ${E_final:,.0f}")
    ax.axvline(capital_inicial,  color="#4FC3F7", linewidth=1.5, linestyle="--", label=f"W₀ = ${capital_inicial:,}")

    ax.set_xlabel("Riqueza final Wₙ ($)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de la riqueza final")
    ax.legend(framealpha=0.15)
    ax.grid(True, axis="x")
    st.pyplot(fig)

    skewness = float(((riqueza_fin - riqueza_fin.mean())**3).mean() / riqueza_fin.std()**3)
    kurt     = float(((riqueza_fin - riqueza_fin.mean())**4).mean() / riqueza_fin.std()**4 - 3)
    c1, c2 = st.columns(2)
    c1.metric("Sesgo (skewness)", f"{skewness:.4f}", help="≈ 0 indica simetría")
    c2.metric("Curtosis (exceso)",  f"{kurt:.4f}",    help="> 0 indica colas pesadas")

# ── Tab 3: Varianza en tiempo ─────────────────────────────────────────────────
with tab3:
    varianza_t = W.var(axis=0)
    std_t      = np.sqrt(varianza_t)
    raiz_n     = np.sqrt(tiempo) * (std_t[min(25, n_pasos)] / np.sqrt(25) if n_pasos >= 25 else 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(tiempo, std_t, color="#FF7043", linewidth=2, label="σ(Wₙ) empírica")
    axes[0].plot(tiempo, raiz_n, color="#FFD54F", linewidth=1.5,
                 linestyle="--", label="Ajuste ∝ √n")
    axes[0].set_xlabel("Pasos de tiempo")
    axes[0].set_ylabel("Desviación estándar σ(Wₙ)")
    axes[0].set_title("Crecimiento de la dispersión")
    axes[0].legend(framealpha=0.15)
    axes[0].grid(True)

    axes[1].plot(tiempo[1:], varianza_t[1:] / tiempo[1:], color="#AB47BC", linewidth=1.8)
    axes[1].axhline(np.mean(varianza_t[max(1, n_pasos//2):] / tiempo[max(1, n_pasos//2):]),
                    color="#FFD54F", linestyle="--", linewidth=1.2, label="Media (t>n/2)")
    axes[1].set_xlabel("Pasos de tiempo")
    axes[1].set_ylabel("Var(Wₙ) / n")
    axes[1].set_title("Varianza por paso (debe ser constante)")
    axes[1].legend(framealpha=0.15)
    axes[1].grid(True)

    st.pyplot(fig)
    st.info(
        "El gráfico derecho muestra Var(Wₙ)/n ≈ constante, "
        "resultado directo de la **isometría de Itô discreta**: "
        r"$\mathrm{Var}(W_n) = \sum_{j=0}^{n-1} E[H_j^2] \cdot \mathrm{Var}(\Delta M_j)$."
    )

# ── Tab 4: Precio del mercado ─────────────────────────────────────────────────
with tab4:
    if show_precio:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        idx_p = np.random.default_rng(1).choice(n_simulaciones, size=min(30, n_simulaciones), replace=False)
        for i in idx_p:
            axes[0].plot(precio[i], color=color_tray, alpha=0.3, linewidth=0.7)
        axes[0].plot(precio.mean(axis=0), color="#FFD54F", linewidth=2, label="E[Mₙ]")
        axes[0].set_xlabel("Pasos de tiempo")
        axes[0].set_ylabel("Precio Mₙ")
        axes[0].set_title("Martingala subyacente (mercado)")
        axes[0].legend(framealpha=0.15)
        axes[0].grid(True)

        incrementos = np.diff(precio, axis=1).ravel()
        axes[1].hist(incrementos, bins=60, color="#4FC3F7", alpha=0.8, density=True)

        mu_inc  = incrementos.mean()
        sig_inc = incrementos.std()
        x_grid  = np.linspace(mu_inc - 4*sig_inc, mu_inc + 4*sig_inc, 300)
        pdf_norm = np.exp(-0.5*((x_grid - mu_inc)/sig_inc)**2) / (sig_inc * np.sqrt(2*np.pi))
        axes[1].plot(x_grid, pdf_norm, color="#FFD54F", linewidth=2, label="N(0,1) ajustada")
        axes[1].set_xlabel("Incremento ΔMₙ")
        axes[1].set_ylabel("Densidad")
        axes[1].set_title("Distribución de incrementos del mercado")
        axes[1].legend(framealpha=0.15)
        axes[1].grid(True)

        st.pyplot(fig)
        st.info("El mercado Mₙ es una martingala con incrementos i.i.d. N(0,1): E[Mₙ | ℱₙ₋₁] = Mₙ₋₁.")
    else:
        st.warning("Activa 'Mostrar gráfico de precio' en la barra lateral.")

# ── Pie de página con resultado teórico ──────────────────────────────────────
st.markdown("---")
st.success(
    f"✅ **Resultado:** con {n_simulaciones:,} trayectorias y estrategia *{estrategia_nombre}*, "
    f"la esperanza final es **${E_final:,.1f}** (sesgo {sesgo_pct:+.3f}% respecto a W₀ = ${capital_inicial:,}). "
    "Independientemente de la estrategia predecible elegida, **H·M es siempre una martingala**."
)

with st.expander("📚 Marco teórico"):
    st.markdown(r"""
**Definiciones formales**

Sea $(\Omega, \mathcal{F}, \{\mathcal{F}_n\}, P)$ un espacio de probabilidad filtrado.

- **Integrador** $M = (M_n)$: martingala discreta (el precio del mercado).
- **Integrando** $H = (H_n)$: proceso **predecible**, es decir $H_n \in \mathcal{F}_{n-1}$ (la estrategia solo usa info pasada).
- **Integral estocástica discreta**:

$$W_n = W_0 + \sum_{j=0}^{n-1} H_j \,(M_{j+1} - M_j)$$

**Teorema (transformada de martingala)**  
Si $M$ es martingala y $H$ predecible acotado, entonces $W$ es martingala:

$$E[W_n \mid \mathcal{F}_{n-1}] = W_{n-1}$$

**Consecuencia financiera**  
Ninguna estrategia de trading predecible puede generar ganancias esperadas positivas en un mercado justo — fundamento del teorema de no-arbitraje.

**Isometría de Itô discreta**

$$\mathrm{Var}(W_n) = \sum_{j=0}^{n-1} E[H_j^2]\,\mathrm{Var}(\Delta M_j)$$

La varianza crece **linealmente** en $n$, por lo que la desviación estándar escala como $\sqrt{n}$.
    """)