import numpy as np
import matplotlib.pyplot as plt

# Definición de la Matriz de Transición P (Cadenas de Markov de Primer Orden)
# Estados: [0] Bodega, [1] En Ruta, [2] Entregado, [3] Devuelto
P = np.array([
    [0.3, 0.7, 0.0, 0.0],  # Probabilidades desde Bodega
    [0.1, 0.2, 0.6, 0.1],  # Probabilidades desde En Ruta
    [0.0, 0.0, 1.0, 0.0],  # Probabilidades desde Entregado (Absorbente)
    [0.0, 0.0, 0.0, 1.0]   # Probabilidades desde Devuelto (Absorbente)
])

# Vector de estado inicial (100 paquetes en Bodega en el día 0)
estado_actual = np.array([100.0, 0.0, 0.0, 0.0])

# Variables para visualización de eventos
dias = 10
historial_estados = [estado_actual.copy()]

print("=== INICIANDO SIMULACIÓN DE DISTRIBUCIÓN (CADENAS DE MARKOV) ===")
print(f"Día 0: Bodega={estado_actual[0]:.1f}, Ruta={estado_actual[1]:.1f}, "
      f"Entregado={estado_actual[2]:.1f}, Devuelto={estado_actual[3]:.1f}")

# Simulación iterativa de los días
for dia in range(1, dias + 1):
    # Ecuación fundamental: \pi^(n) = \pi^(n-1) * P
    estado_siguiente = np.dot(estado_actual, P)
    historial_estados.append(estado_siguiente.copy())
    estado_actual = estado_siguiente
    
    print(f"Día {dia}: Bodega={estado_actual[0]:.1f}, Ruta={estado_actual[1]:.1f}, "
          f"Entregado={estado_actual[2]:.1f}, Devuelto={estado_actual[3]:.1f}")

# Preparación de datos para gráfico
historial_estados = np.array(historial_estados)
dias_x = np.arange(dias + 1)

# Generación del gráfico de líneas para visualización
plt.figure(figsize=(10, 6))
plt.plot(dias_x, historial_estados[:, 0], marker='o', label='En Bodega', color='red')
plt.plot(dias_x, historial_estados[:, 1], marker='o', label='En Ruta', color='orange')
plt.plot(dias_x, historial_estados[:, 2], marker='o', label='Entregado (Éxito)', color='green')
plt.plot(dias_x, historial_estados[:, 3], marker='o', label='Devuelto (Fallo)', color='purple')

plt.title('Evolución Estocástica de Paquetes en el Sistema de Distribución')
plt.xlabel('Días Operativos')
plt.ylabel('Cantidad de Paquetes Proyectados')
plt.xticks(dias_x)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

# Guardar la imagen para usar en el informe LaTeX
plt.savefig('grafico_markov.png', bbox_inches='tight')
print("\n¡Simulación completada! Gráfico exportado como 'grafico_markov.png'.")

# =========================================================================
# ANÁLISIS ANALÍTICO: CADENAS DE MARKOV ABSORBENTES
# =========================================================================
# Partición de la matriz P para estados transitorios {Bodega (0), En Ruta (1)}
# y estados absorbentes {Entregado (2), Devuelto (3)}
Q = P[0:2, 0:2]  # Transición entre estados transitorios
R = P[0:2, 2:4]  # Transición de transitorios a absorbentes

# Matriz Identidad de 2x2 para el cálculo
I = np.eye(2)

# Matriz Fundamental N = (I - Q)^-1
# N_ij representa el número esperado de días en el estado transitorio j
# comenzando en el estado transitorio i antes de la absorción.
N = np.linalg.inv(I - Q)

# Tiempo medio total hasta la absorción (suma de las filas de N)
tiempos_absorcion = np.sum(N, axis=1)

# Matriz de Probabilidades de Absorción B = N * R
# B_ij representa la probabilidad de ser absorbido en el estado j
# comenzando en el estado transitorio i.
B = np.dot(N, R)

print("\n" + "="*70)
print("=== ANÁLISIS MATEMÁTICO ADICIONAL (CADENAS ABSORBENTES) ===")
print("="*70)
print(f"Matriz Q (Tránsito interno):\n{Q}")
print(f"\nMatriz R (Tránsito a absorción):\n{R}")
print(f"\nMatriz Fundamental N = (I - Q)^-1:\n{N}")
print(f"\nDistribución del tiempo medio esperado antes de la resolución:")
print(f"  - Empezando en Bodega: {N[0,0]:.4f} días en clasificación y {N[0,1]:.4f} días en ruta.")
print(f"  - Empezando En Ruta: {N[1,0]:.4f} días en clasificación y {N[1,1]:.4f} días en ruta.")
print(f"Tiempo total promedio hasta resolución:")
print(f"  - Empezando en Bodega (S1): {tiempos_absorcion[0]:.4f} días.")
print(f"  - Empezando En Ruta (S2): {tiempos_absorcion[1]:.4f} días.")
print(f"\nMatriz de Probabilidades de Absorción B = N * R (Éxito vs. Devolución):")
print(f"  - Empezando en Bodega (S1) -> Entregado (S3): {B[0,0]*100:.2f}%, Devuelto (S4): {B[0,1]*100:.2f}%")
print(f"  - Empezando En Ruta (S2)  -> Entregado (S3): {B[1,0]*100:.2f}%, Devuelto (S4): {B[1,1]*100:.2f}%")
print("="*70)