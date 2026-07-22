import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. MÉTODOS NUMÉRICOS
# ---------------------------------------------------------

def rectangulos_derecha(funcion, a, b, n):
    """
    Aproxima una integral definida mediante rectángulos
    por la derecha.

    Parámetros:
        funcion: función que se desea integrar
        a: límite inferior
        b: límite superior
        n: número de particiones

    Retorna:
        aproximacion, x_derecha, valores_funcion, delta
    """

    # Ancho de cada subintervalo
    delta = (b - a) / n

    # Extremos derechos: a + Δx, a + 2Δx, ..., b
    x_derecha = np.linspace(a + delta, b, n)

    # Altura de cada rectángulo
    valores_funcion = funcion(x_derecha)

    # Suma de áreas de rectángulos
    aproximacion = np.sum(valores_funcion * delta)

    return aproximacion, x_derecha, valores_funcion, delta


def metodo_trapecio(funcion, a, b, n):
    """
    Aproxima una integral definida mediante el método
    compuesto del trapecio.

    Retorna:
        aproximacion, x, valores_funcion, delta
    """

    # Ancho de cada subintervalo
    delta = (b - a) / n

    # Incluye ambos extremos: a, ..., b
    x = np.linspace(a, b, n + 1)

    # Valores de la función
    valores_funcion = funcion(x)

    # Pesos del método del trapecio
    pesos = np.ones(n + 1)
    pesos[1:-1] = 2

    # Fórmula del trapecio compuesto
    aproximacion = (delta / 2) * np.sum(pesos * valores_funcion)

    return aproximacion, x, valores_funcion, delta


# ---------------------------------------------------------
# 2. ERRORES
# ---------------------------------------------------------

def calcular_errores(valor_exacto, aproximacion):
    """
    Calcula error absoluto y error porcentual.
    """

    error_absoluto = abs(valor_exacto - aproximacion)
    error_porcentual = (error_absoluto / abs(valor_exacto)) * 100

    return error_absoluto, error_porcentual


# ---------------------------------------------------------
# 3. TABLA DE RESULTADOS
# ---------------------------------------------------------

def comparar_metodos(funcion, solucion_analitica, a, b, valores_n):
    """
    Aplica ambos métodos para diferentes números de
    particiones y devuelve los resultados.
    """

    resultados = []

    for n in valores_n:
        rectangulos, _, _, _ = rectangulos_derecha(funcion, a, b, n)
        trapecios, _, _, _ = metodo_trapecio(funcion, a, b, n)

        error_rect, porcentaje_rect = calcular_errores(
            solucion_analitica, rectangulos
        )

        error_trap, porcentaje_trap = calcular_errores(
            solucion_analitica, trapecios
        )

        resultados.append(
            {
                "n": n,
                "rectangulos": rectangulos,
                "error_rect": error_rect,
                "porcentaje_rect": porcentaje_rect,
                "trapecios": trapecios,
                "error_trap": error_trap,
                "porcentaje_trap": porcentaje_trap,
            }
        )

    return resultados


def imprimir_resultados(titulo, resultados, unidad=""):
    """
    Muestra una tabla ordenada en pantalla.
    """

    print("\n" + "=" * 105)
    print(titulo)
    print("=" * 105)

    encabezado = (
        f"{'n':>6}"
        f"{'Rectángulos':>18}"
        f"{'Error abs.':>16}"
        f"{'Error %':>14}"
        f"{'Trapecios':>18}"
        f"{'Error abs.':>16}"
        f"{'Error %':>14}"
    )

    print(encabezado)
    print("-" * 105)

    for fila in resultados:
        print(
            f"{fila['n']:>6}"
            f"{fila['rectangulos']:>18.6f}"
            f"{fila['error_rect']:>16.6f}"
            f"{fila['porcentaje_rect']:>13.6f}%"
            f"{fila['trapecios']:>18.6f}"
            f"{fila['error_trap']:>16.6f}"
            f"{fila['porcentaje_trap']:>13.6f}%"
        )

    print(f"\nUnidad del resultado: {unidad}")


# ---------------------------------------------------------
# 4. GRÁFICAS
# ---------------------------------------------------------

def graficar_rectangulos(funcion, a, b, n, titulo, eje_y):
    """
    Dibuja la función y los rectángulos por la derecha.
    """

    aproximacion, x_derecha, alturas, delta = rectangulos_derecha(
        funcion, a, b, n
    )

    # Puntos para dibujar la curva suave
    x_curva = np.linspace(a, b, 500)
    y_curva = funcion(x_curva)

    # Los rectángulos empiezan un Δ antes del extremo derecho
    x_izquierda = x_derecha - delta

    plt.figure(figsize=(10, 6))
    plt.plot(x_curva, y_curva, color="blue", linewidth=2, label="Función")

    plt.bar(
        x_izquierda,
        alturas,
        width=delta,
        align="edge",
        color="orange",
        edgecolor="black",
        alpha=0.6,
        label="Rectángulos por la derecha",
    )

    plt.title(titulo)
    plt.xlabel("Tiempo t (h)" if eje_y == "Potencia P(t) (kW)" else "x")
    plt.ylabel(eje_y)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    return aproximacion


def graficar_trapecios(funcion, a, b, n, titulo, eje_y):
    """
    Dibuja la función y los trapecios.
    """

    aproximacion, x, y, _ = metodo_trapecio(funcion, a, b, n)

    x_curva = np.linspace(a, b, 500)
    y_curva = funcion(x_curva)

    plt.figure(figsize=(10, 6))
    plt.plot(x_curva, y_curva, color="blue", linewidth=2, label="Función")

    for i in range(n):
        x_trapecio = [x[i], x[i + 1]]
        y_trapecio = [y[i], y[i + 1]]

        plt.fill_between(
            x_trapecio,
            y_trapecio,
            0,
            color="green",
            edgecolor="black",
            alpha=0.35,
        )

    plt.title(titulo)
    plt.xlabel("Tiempo t (h)" if eje_y == "Potencia P(t) (kW)" else "x")
    plt.ylabel(eje_y)
    plt.grid(True, alpha=0.3)
    plt.legend(["Función", "Trapecios"])
    plt.show()

    return aproximacion


def graficar_convergencia(resultados, valor_exacto, titulo, unidad=""):
    """
    Muestra cómo las aproximaciones se acercan al valor exacto
    cuando aumenta n.
    """

    n = [fila["n"] for fila in resultados]
    rectangulos = [fila["rectangulos"] for fila in resultados]
    trapecios = [fila["trapecios"] for fila in resultados]

    plt.figure(figsize=(10, 6))

    plt.plot(
        n,
        rectangulos,
        marker="o",
        color="orange",
        label="Rectángulos por la derecha",
    )

    plt.plot(
        n,
        trapecios,
        marker="s",
        color="green",
        label="Método del trapecio",
    )

    plt.axhline(
        valor_exacto,
        color="red",
        linestyle="--",
        label="Solución analítica",
    )

    plt.xscale("log")
    plt.title(titulo)
    plt.xlabel("Número de particiones n")
    plt.ylabel(f"Aproximación ({unidad})" if unidad else "Aproximación")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()


# ---------------------------------------------------------
# 5. EJERCICIO 1
# ---------------------------------------------------------

def f_ejercicio_1(x):
    return x**2 + 2*x + 4


def solucion_analitica_ejercicio_1(a, b):
    """
    F(x) = x³/3 + x² + 4x
    """

    def F(x):
        return (x**3)/3 + x**2 + 4*x

    return F(b) - F(a)


a1 = 0
b1 = 3
n_grafica_1 = 4
valores_n = [4, 10, 100, 500]

exacta_1 = solucion_analitica_ejercicio_1(a1, b1)

resultados_1 = comparar_metodos(
    f_ejercicio_1,
    exacta_1,
    a1,
    b1,
    valores_n,
)

print(f"\nSolución analítica del Ejercicio 1: {exacta_1:.6f}")

imprimir_resultados(
    "EJERCICIO 1: INTEGRAL DE f(x) = x² + 2x + 4",
    resultados_1,
    "unidades cuadradas",
)

graficar_rectangulos(
    f_ejercicio_1,
    a1,
    b1,
    n_grafica_1,
    "Ejercicio 1: Rectángulos por la derecha con n = 4",
    "f(x)",
)

graficar_trapecios(
    f_ejercicio_1,
    a1,
    b1,
    n_grafica_1,
    "Ejercicio 1: Método del trapecio con n = 4",
    "f(x)",
)

graficar_convergencia(
    resultados_1,
    exacta_1,
    "Ejercicio 1: Convergencia de los métodos",
)


# ---------------------------------------------------------
# 6. EJERCICIO 2: ENERGÍA ELÉCTRICA
# ---------------------------------------------------------

def potencia(t):
    """
    P(t) = 0.15t² + 0.60t + 1.20

    P(t): potencia en kW
    t: tiempo en horas
    """

    return 0.15*t**2 + 0.60*t + 1.20


def solucion_analitica_energia(a, b):
    """
    F(t) = 0.05t³ + 0.30t² + 1.20t
    """

    def F(t):
        return 0.05*t**3 + 0.30*t**2 + 1.20*t

    return F(b) - F(a)


a2 = 0
b2 = 4
n_grafica_2 = 4

exacta_2 = solucion_analitica_energia(a2, b2)

resultados_2 = comparar_metodos(
    potencia,
    exacta_2,
    a2,
    b2,
    valores_n,
)

print(f"\nSolución analítica del Ejercicio 2: {exacta_2:.6f} kWh")

imprimir_resultados(
    "EJERCICIO 2: ENERGÍA ELÉCTRICA CON POTENCIA VARIABLE",
    resultados_2,
    "kWh",
)

graficar_rectangulos(
    potencia,
    a2,
    b2,
    n_grafica_2,
    "Ejercicio 2: Rectángulos por la derecha con n = 4",
    "Potencia P(t) (kW)",
)

graficar_trapecios(
    potencia,
    a2,
    b2,
    n_grafica_2,
    "Ejercicio 2: Método del trapecio con n = 4",
    "Potencia P(t) (kW)",
)

graficar_convergencia(
    resultados_2,
    exacta_2,
    "Ejercicio 2: Convergencia de la energía estimada",
    "kWh",
)
