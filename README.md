# Simulación de la Integral Estocástica Discreta 📈

Este proyecto demuestra empíricamente el **Teorema Fundamental** de la valoración de activos libres de arbitraje mediante la simulación de la Transformada de Martingala. 

Es una implementación práctica que conecta la teoría de procesos estocásticos con la simulación algorítmica.

## 🧮 Contexto Matemático

El código simula un mercado eficiente (una **martingala** $M$) y una estrategia de trading algorítmico que no ve el futuro (un **proceso predecible** $C$). 

La evolución de la riqueza del portafolio se calcula mediante la integral estocástica discreta:

$$ I_n = I_0 + \sum_{j=1}^{n} C_j (M_j - M_{j-1}) $$

El teorema establece que el capital resultante hereda las propiedades del mercado. Por lo tanto, el valor esperado de esta integral es igual al capital inicial, probando que no existe un "almuerzo gratis" en un juego justo: 

$$ \mathbb{E}[I_n \mid \mathcal{F}_{n-1}] = I_{n-1} $$

## 🛠️ Tecnologías Utilizadas
* **Python 3**
* **NumPy:** Para la vectorización y simulación ultrarrápida de miles de trayectorias simultáneas.
* **Matplotlib:** Para la visualización gráfica de la esperanza matemática y la volatilidad del portafolio.