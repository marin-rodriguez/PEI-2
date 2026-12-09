from numpy import array, zeros, concatenate, cumsum, shape, ndarray
from numpy import sum, max, min, abs, sqrt, argmax, inf
from numpy.linalg import norm                # solo para medir: errores y criterio de parada

# 0. Algebra: vectores y matrices

def my_dot(A: ndarray, B: ndarray) -> float:
    return sum([A[i] * B[i] for i in range(len(A))])

def my_matmul(A: ndarray, B: ndarray) -> ndarray:
    if B.ndim == 1:                                      # un vector es una matriz de una columna
        return my_matmul(A, B[:, None])[:, 0]
    N, P1 = shape(A)
    P2, M = shape(B)
    return array([[my_dot(A[i, :], B[:, j]) for j in range(M)] for i in range(N)]).reshape(N, M)


def my_transpose(A: ndarray) -> ndarray:
    filas, columnas = shape(A)
    return array([[A[j, i] for j in range(filas)] for i in range(columnas)])   # A^T[i, j] = A[j, i]


def my_identity(N):
    I = array([[1. if i == j else 0. for j in range(N)] for i in range(N)])
    return I


def my_matpower(A: ndarray, k: int) -> ndarray:
    N, M = shape(A)
    if N != M:
        raise ValueError("La matriz debe ser cuadrada")
    if k < 0:
        raise ValueError("k debe ser un entero >= 0")

    P = my_identity(N)                                   # A^0 = I
    # P := ... guarda cada potencia para la siguiente: A^i = A^(i-1) A
    return array([P] + [P := my_matmul(P, A) for i in range(1, k)])[:k]


def my_norm(V):
    return sqrt(my_dot(V, V))


def my_inverse(A):
    N = len(A)
    I = my_identity(N)
    columnas_de_la_inversa = array([Gauss(A, I[:, j]) for j in range(N)])   # una por fila
    return my_transpose(columnas_de_la_inversa)                            # ahora son columnas


# 1. Sistemas lineales (physics.py usa Gauss)

def Gauss(A, b):
    A, b = array(A, dtype=float), array(b, dtype=float)
    N = len(b)
    x = zeros(N)

    for i in range(0, N):
        pivoting_row_swapping(A, b, i, N)

        factores = A[i+1:, i] / A[i, i]
        A[i+1:, :] = A[i+1:, :] - factores[:, None] * A[i, :]
        b[i+1:] = b[i+1:] - factores * b[i]

    for i in range(N-1, -1, -1):
        suma_ya_conocida = my_dot(A[i, i+1:N], x[i+1:N])
        x[i] = (b[i] - suma_ya_conocida) / A[i, i]

    return x


def pivoting_row_swapping(A, b, k, N):
    mayor_de_cada_fila = max(abs(A[k:N, k:N]), axis=1)
    if min(mayor_de_cada_fila) == 0.0:
        raise ValueError("La matriz es singular (tiene una fila de ceros)")

    pivote_escalado = abs(A[k:N, k]) / mayor_de_cada_fila
    fila_pivote = k + argmax(pivote_escalado)
    if pivote_escalado[fila_pivote - k] == 0.0:
        raise ValueError("La matriz es singular")

    if fila_pivote != k:
        A[[k, fila_pivote], k:N] = A[[fila_pivote, k], k:N]
        (b[k], b[fila_pivote]) = (b[fila_pivote], b[k])


def LU_factorization(A):
    A = array(A, dtype=float)
    N = len(A)
    L, U = my_identity(N), zeros((N, N))

    for i in range(N):
        U[i, i:] = A[i, i:] - my_matmul(my_transpose(U[:i, i:]), L[i, :i])
        L[i+1:, i] = (A[i+1:, i] - my_matmul(L[i+1:, :i], U[:i, i])) / U[i, i]

    return L, U


def LU_solve(L, U, b):
    N = len(b)
    y, x = zeros(N), zeros(N)

    for i in range(N):
        y[i] = b[i] - my_dot(L[i, :i], y[:i])

    for i in range(N-1, -1, -1):
        x[i] = (y[i] - my_dot(U[i, i+1:], x[i+1:])) / U[i, i]

    return x


def diagonally_dominant(A):
    N = len(A)
    diagonal = abs(array([A[i, i] for i in range(N)]))
    resto_de_la_fila = sum(abs(A), axis=1) - diagonal

    return bool(min(diagonal - resto_de_la_fila) > 0)


def Jacobi(A, b, tolerance=1e-10, max_iter=500):
    A, b = array(A, dtype=float), array(b, dtype=float)
    N = len(b)
    diagonal = array([A[i, i] for i in range(N)])
    resto = array([[0. if i == j else A[i, j] for j in range(N)] for i in range(N)])   # A sin la diagonal

    x, errores = zeros(N), []
    while len(errores) < max_iter:
        x_nueva = (b - my_matmul(resto, x)) / diagonal      # toda la x nueva de una vez
        errores.append(norm(x_nueva - x, inf))
        x = x_nueva
        if errores[-1] < tolerance:                         # ya no cambia: convergido
            break

    return x, array(errores)


def Gauss_Seidel(A, b, tolerance=1e-10, max_iter=500):
    A, b = array(A, dtype=float), array(b, dtype=float)
    N = len(b)
    x_vieja, x_nueva = zeros(N), zeros(N)
    encima_de_la_diagonal = array([[j > i for j in range(N)] for i in range(N)])   # mascara de la parte U

    errores = []
    while len(errores) < max_iter:

        x_vieja[:] = x_nueva[:]                  # copia (x_vieja = x_nueva compartiria memoria)
        b_modificado = b - my_matmul(A * encima_de_la_diagonal, x_vieja)    # b - U x(n)

        for i in range(N):                       # fila a fila: usa los x_nueva[:i] recien calculados
            x_nueva[i] = (b_modificado[i] - my_dot(A[i, :i], x_nueva[:i])) / A[i, i]

        errores.append(norm(x_nueva - x_vieja, inf))
        if errores[-1] < tolerance:
            break

    return x_nueva, array(errores)


# 2. Regresion: minimos cuadrados (physics.py usa least_squares)

def least_squares(A, y):
    A_traspuesta = my_transpose(A)
    return Gauss(my_matmul(A_traspuesta, A), my_matmul(A_traspuesta, y))


def regression_vandermonde(x, y, N):
    return least_squares(Vandermonde(x, N), y)


def R2(y, y_ajuste):
    residuos = y - y_ajuste
    desviaciones_de_la_media = y - sum(y) / len(y)
    return 1 - my_dot(residuos, residuos) / my_dot(desviaciones_de_la_media, desviaciones_de_la_media)


# 3. Interpolacion (physics.py usa Lagrange_interpolation)

def Vandermonde(x, N=None):
    x = array(x, dtype=float)
    if N is None:
        N = len(x)

    return array([[x_i**k for k in range(N)] for x_i in x])      # fila i: 1, x_i, x_i^2, ...


def polynomial(x, c):
    terminos = array([c[k] * x**k for k in range(len(c))])
    return sum(terminos, axis=0)


def Lagrange_polynomials(x, xp):

    # primer indice: derivada, segundo: polinomio j, tercero: orden
    N = len(x) - 1
    Lagrange = zeros((N+1, N+1, N+1))

    for j in range(N+1):

        # el polinomio j de orden 0 vale 1
        Lagrange[0, j, 0] = 1

        n = 1
        for i in range(N+1):

            if i != j:
                # el orden del polinomio solo crece al incluir el nodo x[i] (i != j)
                for k in range(N, -1, -1):   # k es el orden de derivada
                    Lagrange[k, j, n] = (Lagrange[k, j, n-1] * (xp - x[i]) + k * Lagrange[k-1, j, n-1]) / (x[j] - x[i])
                n = n + 1

    return Lagrange[:, :, n-1]


def Lagrange_interpolation(x, y, xp):
    xp = array(xp, dtype=float)
    if xp.ndim == 0:                                        # un solo punto
        valores_l_j = Lagrange_polynomials(x, xp)[0, :]
        return my_dot(valores_l_j, y)

    return array([my_dot(Lagrange_polynomials(x, punto)[0, :], y) for punto in xp])


# 4. Derivacion (physics.py usa FD_derivative)

def derivative(f, x, h=1e-3):
    """Derivada de una funcion f en x por diferencias centradas."""
    return (f(x+h) - f(x-h)) / (2*h)


def FD_formulas(x):
    # la lista queda D[i, k, j] (punto, derivada, polinomio); transpose la pasa a D[k, j, i]
    return array([Lagrange_polynomials(x, x_i) for x_i in x]).transpose(1, 2, 0)


def FD_derivative(t, y):
    y = array(y, dtype=float)
    pesos = FD_formulas(array([0., 1., 2.]))[1]     # pesos[j, i]: peso del nodo j al derivar en el punto i
    dt = t[1] - t[0]

    dy = zeros(len(y))
    dy[0] = my_dot(pesos[:, 0], y[0:3]) / dt                     # primer punto: adelantada
    anterior, actual, siguiente = y[:-2], y[1:-1], y[2:]
    dy[1:-1] = (pesos[0, 1] * anterior + pesos[1, 1] * actual + pesos[2, 1] * siguiente) / dt   # interiores: centrada
    dy[-1] = my_dot(pesos[:, 2], y[-3:]) / dt                    # ultimo punto: retrasada

    return dy


# 5. Integracion (physics.py usa Simpson_rule)

def Trapezoidal_rule(y, x):
    N = len(y) - 1
    dx = (x[N] - x[0]) / N
    return dx/2 * (y[0] + y[N] + 2 * sum(y[1:N]))


def Simpson_rule(y, x):
    N = len(y) - 1
    if N % 2 != 0:
        raise ValueError("Simpson necesita un numero par de intervalos")

    dx = (x[N] - x[0]) / N
    impares = y[1:N:2]                  # y_1, y_3, ..., y_(N-1)
    pares_interiores = y[2:N-1:2]       # y_2, y_4, ..., y_(N-2)
    return dx/3 * (y[0] + y[N] + 4 * sum(impares) + 2 * sum(pares_interiores))


def cumulative_trapezoidal(y, x):
    # integral desde x[0] hasta cada x[i]: solo para dibujar la energia acumulada
    area_de_cada_trapecio = (x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2
    return concatenate(([0.], cumsum(area_de_cada_trapecio)))


# 6. Ceros de funciones (physics.py usa my_newton)

def my_newton(f, x0, df=None, tolerance=1e-12, max_iter=50):
    if df is None:
        df = lambda x: derivative(f, x, h=1e-5)

    x, paso, historial = x0, 1., [x0]

    while abs(paso) > tolerance and len(historial) <= max_iter:
        paso = -f(x) / df(x)           # corte de la recta tangente con el eje
        x = x + paso
        historial.append(x)

    return x, array(historial)


def bisection(f, a, b, tolerance=1e-10, max_iter=200):
    if f(a) * f(b) > 0:
        raise ValueError("No hay cambio de signo en [a, b]")

    izquierda, derecha, anchura, historial = a, b, b - a, []

    while abs(anchura) > tolerance and len(historial) < max_iter:

        punto_medio = (izquierda + derecha) / 2
        if f(izquierda) * f(punto_medio) <= 0:      # la raiz esta en la mitad izquierda
            derecha = punto_medio
        else:                                       # la raiz esta en la mitad derecha
            izquierda = punto_medio
        anchura = derecha - izquierda
        historial.append(punto_medio)

    return punto_medio, array(historial)


#   Tests: "my" frente a numpy / scipy

def Test_algebra():

    from numpy import matmul, transpose, inf
    from numpy.linalg import inv, matrix_power

    A = array([[1., 2., 3.], [4., 5., 6.], [7., 8., 10.]])
    U = array([1., 2., 3.])

    print("\n Test_algebra")
    print(" my_dot  - dot      =", my_dot(U, U) - 14)
    print(" my_matmul(A, vector) - matmul =", norm(my_matmul(A, U) - matmul(A, U), inf))
    print(" my_matmul - matmul =", norm(my_matmul(A, A) - matmul(A, A), inf))
    print(" my_transpose error =", norm(my_transpose(A) - transpose(A), inf))
    potencias = my_matpower(A, 4)                        # A^0, A^1, A^2, A^3
    print(" my_matpower error =", max(array([norm(potencias[i] - matrix_power(A, i), inf) for i in range(4)])))
    print(" my_inverse error   =", norm(my_inverse(A) - inv(A), inf))


def Test_Gauss():

    from scipy.linalg import solve

    print("\n Test_Gauss")
    A = array([[1, 1, 1], [1, -1, -1], [1, -1, 1]])
    b = array([1, 2, 3])
    solucion_exacta = array([1.5, -1., 0.5])
    print(" my Error =", solucion_exacta - Gauss(A, b))
    print(" scipy Error =", solucion_exacta - solve(A, b))

    A_sin_ceros = A + 3 * my_identity(3)
    L, U = LU_factorization(A_sin_ceros)
    print(" my LU: L U - A =", norm(my_matmul(L, U) - A_sin_ceros, inf))
    print(" my LU_solve error =", norm(LU_solve(L, U, b) - solve(A_sin_ceros, b), inf))


def Test_iterative():

    from scipy.linalg import solve

    A = array([[10, -1,  2,  0],
               [-1, 11, -1,  3],
               [ 2, -1, 10, -1],
               [ 0,  3, -1,  8]])
    b = array([6, 25, -11, 15])

    print("\n Test_iterative")
    print(" diagonally dominant:", diagonally_dominant(A))
    print(" my Jacobi solution: x =", Jacobi(A, b)[0])
    print(" my Gauss-Seidel solution: x =", Gauss_Seidel(A, b)[0])
    print(" scipy solution: x =", solve(A, b))


def Test_regression_interpolation():

    from numpy import polyfit
    from numpy.linalg import lstsq
    from scipy.interpolate import BarycentricInterpolator

    x = array([0., 1., 2., 3., 4.])
    y = array([1., 3., 2., 5., 4.])

    print("\n Test_regression_interpolation")
    print(" my least_squares w =", least_squares(Vandermonde(x, 2), y),
          "  numpy lstsq =", lstsq(Vandermonde(x, 2), y, rcond=None)[0])
    print(" my regression_vandermonde w =", regression_vandermonde(x, y, 2), "  numpy polyfit =", polyfit(x, y, 1)[::-1])
    coeficientes = Gauss(Vandermonde(x), y)
    print(" my Vandermonde p(2.5) =", polynomial(2.5, coeficientes),
          "  my Lagrange p(2.5) =", Lagrange_interpolation(x, y, 2.5),
          "  scipy p(2.5) =", BarycentricInterpolator(x, y)(2.5))


def Test_derivation_integration():

    from numpy import linspace

    x = linspace(0, 1, 11)          # 11 nodos = 10 intervalos en [0, 1]
    y = x**4

    print("\n Test_derivation_integration")
    print(" First derivative weights (0, 1, 2) =", FD_formulas(array([0., 1., 2.]))[1, :, 0])
    print(" FD derivative of x^2 at x = 0, 0.5, 1 :", FD_derivative(x, x**2)[[0, 5, 10]], " exact: 0, 1, 2")
    print(" Integral Trapezoidal rule =", Trapezoidal_rule(y, x))
    print(" Integral Simpson rule =", Simpson_rule(y, x))
    print(" Integral exact value =", 1/5)


def Test_roots():

    from scipy.optimize import newton, bisect

    def f(x):
        return x**2 - 1

    print("\n Test_roots")
    print(" sol my newton =", my_newton(f, 0.8)[0], "  sol scipy newton =", newton(f, 0.8))
    print(" sol my bisection =", bisection(f, 0., 2.1)[0], "  sol scipy bisection =", bisect(f, 0., 2.1))


if __name__ == "__main__":

    Test_algebra()
    Test_Gauss()
    Test_iterative()
    Test_regression_interpolation()
    Test_derivation_integration()
    Test_roots()
