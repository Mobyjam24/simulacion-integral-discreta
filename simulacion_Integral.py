import numpy as np
import matplotlib.pyplot as plt

def simular_integral_estocastica(n_pasos=500, n_simulaciones=1000, capital_inicial=1000):
    """
    Demuestra empíricamente que la integral estocástica discreta de un proceso 
    predecible respecto a una martingala da como resultado una martingala.
    """
    np.random.seed(42)

    # 1. El Integrador: Simulación del Mercado (Martingala M)
    # Los incrementos son aleatorios con media 0 (juego justo)
    cambios_precio = np.random.normal(loc=0, scale=1, size=(n_simulaciones, n_pasos))
    
    # El precio es el valor acumulado de los cambios
    precio_mercado = 100 + np.cumsum(cambios_precio, axis=1)
    # Añadimos el precio inicial en t=0
    precio_mercado = np.hstack([np.full((n_simulaciones, 1), 100), precio_mercado])

    # 2. El Integrando: La Estrategia (Proceso Predecible C)
    # Regla: Comprar 5 acciones si el precio ayer bajó, vender 5 si ayer subió.
    # CRÍTICO: C_j solo usa información hasta j-1 (No ve el futuro)
    estrategia = np.zeros((n_simulaciones, n_pasos))
    for j in range(1, n_pasos):
        estrategia[:, j] = np.where(precio_mercado[:, j-1] < precio_mercado[:, j-2], 5, -5)

    # 3. La Integral Estocástica Discreta (Riqueza I)
    # I_n = suma( C_j * (M_j - M_{j-1}) )
    riqueza = np.zeros((n_simulaciones, n_pasos + 1))
    riqueza[:, 0] = capital_inicial
    
    for j in range(n_pasos):
        # Ganancia en el paso j = estrategia en j * salto del mercado en j+1
        ganancia_paso = estrategia[:, j] * (precio_mercado[:, j+1] - precio_mercado[:, j])
        riqueza[:, j+1] = riqueza[:, j] + ganancia_paso

    # 4. Comprobación del Teorema
    esperanza_riqueza = np.mean(riqueza, axis=0)

    # Graficar resultados
    plt.figure(figsize=(10, 6))
    
    # Graficar las primeras 50 simulaciones para ver la volatilidad
    for i in range(50):
        plt.plot(riqueza[i, :], color='gray', alpha=0.2)
        
    # Graficar la esperanza matemática (el promedio de todas las simulaciones)
    plt.plot(esperanza_riqueza, color='red', linewidth=3, label='Esperanza Matemática $\mathbb{E}[I_n]$')
    plt.axhline(y=capital_inicial, color='blue', linestyle='--', label='Capital Inicial $I_0$')
    
    plt.title('Simulación de la Integral Estocástica Discreta', fontsize=14)
    plt.xlabel('Pasos de Tiempo ($n$)', fontsize=12)
    plt.ylabel('Riqueza del Portafolio ($I_n$)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.show()

if __name__ == "__main__":
    simular_integral_estocastica()