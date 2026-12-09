from numpy import array, linspace, sqrt, exp, arctan2, degrees, pi, argmax, max, abs, sum, inf
from numpy.linalg import norm, cond          # para medir: normas y numero de condicion

# nuestros metodos numericos (math.py): uno por apartado
from .math import Gauss, my_matmul, my_norm
from .math import least_squares, R2, Lagrange_interpolation
from .math import Simpson_rule, cumulative_trapezoidal, FD_derivative, my_newton

# librerias para comparar con nuestros resultados
from numpy import interp, polyfit, gradient
from numpy.linalg import solve, lstsq
from scipy.interpolate import CubicSpline, BarycentricInterpolator
from scipy.integrate import simpson
from scipy.optimize import newton


#   Datos de partida

# 1. Matriz de acoplamiento del acelerometro 3D y voltajes medidos (mV)
M_calib = array([[1.05, 0.02, -0.01], [0.01, 0.98, 0.03], [-0.02, 0.01, 1.02]])
V_medido = array([15.2, -4.5, 98.1])

# 2. Ensayos en tunel de viento: Presion dinamica (Pa) y Fuerza Drag (N)
q_tunel = array([500, 1000, 1500, 2000, 2500, 3000])
F_drag_tunel = array([12.1, 25.3, 37.8, 51.0, 62.5, 76.2])

# 3. Atmosfera Estandar (ISA): Altitud (m) y Densidad (kg/m^3)
altitudes_isa = array([0, 500, 1000, 1500, 2000, 2500])
densidades_isa = array([1.225, 1.167, 1.112, 1.058, 1.007, 0.957])

# 4. Telemetria del Radar: Tiempo (s), Posicion X (m) y Posicion Y (m)
t_tel = linspace(0, 8, 17)
x_tel = array([0, 48, 93, 137, 178, 218, 256, 292, 326, 359, 390, 419, 448, 474, 500, 524, 547])
y_tel = array([0, 85, 160, 225, 280, 325, 360, 385, 400, 405, 400, 385, 360, 325, 280, 225, 160])

# Constantes fisicas y del problema
G0 = 9.80665                  # gravedad estandar (m/s^2)
RHO_NIVEL_MAR = 1.225         # densidad del aire a nivel del mar (kg/m^3)
ALTITUD_APOGEO = 405.0        # altura maxima registrada por el radar (m)
INICIO_CAIDA = 5.0            # desde este instante vale el modelo de caida del apartado 6 (s)
V_TERMINAL = 35.0             # velocidad terminal del modelo de caida (m/s)


#   Apartado 1: Calibracion de la plataforma de lanzamiento (sistema lineal)
#   Metodo: Gauss con pivoteo. Sistema 3x3 que se resuelve una sola vez:
#   un metodo directo da la solucion exacta en pocas operaciones.
def apartado1_calibracion(M=M_calib, V=V_medido):
    aceleracion = Gauss(M, V)
    aceleracion_numpy = solve(M, V)                                  # comparacion

    resultados = {"aceleracion": aceleracion,
                  "soluciones": {"my Gauss": aceleracion, "numpy solve": aceleracion_numpy},
                  "diferencia_numpy": norm(aceleracion - aceleracion_numpy, inf),
                  "residuo": norm(my_matmul(M, aceleracion) - V, inf),      # ||M a - V||, debe ser ~0
                  "numero_condicion": cond(M, inf),
                  "modulo": my_norm(aceleracion)}

    a_x, a_y, a_z = aceleracion
    resultados["interpretacion"] = (
        f"La aceleracion real en el lanzamiento es a = ({a_x:.2f}, {a_y:.2f}, {a_z:.2f}) m/s^2, "
        f"|a| = {resultados['modulo']:.2f} m/s^2 (~{resultados['modulo']/G0:.1f} g). La componente dominante es az: el "
        f"empuje actua casi a lo largo del eje longitudinal de la sonda. my Gauss coincide con numpy solve "
        f"(diferencia {resultados['diferencia_numpy']:.1e}) y el residuo ||M a - V|| = {resultados['residuo']:.1e} ~ 0. "
        f"Cond(M) = {resultados['numero_condicion']:.3f} ~ 1: el acoplamiento entre ejes es pequeno y la solucion es "
        f"estable frente al ruido del sensor.")
    return resultados


#   Apartado 2: Caracterizacion aerodinamica (regresion)
#   Metodo: minimos cuadrados con una recta por el origen, F = (CD*A) q,
#   que es el modelo fisico (sin velocidad no hay resistencia).
def fuerza_resistencia(velocidad, CDA, densidad=RHO_NIVEL_MAR):
    presion_dinamica = 0.5 * densidad * velocidad**2
    return CDA * presion_dinamica


def apartado2_aerodinamica(presion_dinamica=q_tunel, fuerza=F_drag_tunel):
    q, F = array(presion_dinamica, dtype=float), array(fuerza, dtype=float)

    matriz_solo_q = q[:, None]                        # una columna: recta por el origen
    CDA = least_squares(matriz_solo_q, F)[0]
    fuerza_ajustada = CDA * q

    # comprobacion del modelo con numpy: una recta con ordenada deberia dar b ~ 0
    pendiente_numpy, ordenada_numpy = polyfit(q, F, 1)

    resultados = {"CDA": CDA,
                  "CDA_numpy": lstsq(matriz_solo_q, F, rcond=None)[0][0],
                  "pendiente_numpy": pendiente_numpy, "ordenada_numpy": ordenada_numpy,
                  "R2": R2(F, fuerza_ajustada)}

    diametro_equivalente = sqrt(4 * CDA / pi)      # si CD ~ 1, el area es CD*A
    resultados["interpretacion"] = (
        f"CD*A = {CDA:.5f} m^2 (my least_squares) = {resultados['CDA_numpy']:.5f} m^2 (numpy), "
        f"R^2 = {resultados['R2']:.4f}. Es el 'area de arrastre' de la sonda: con CD ~ 1 (cuerpo romo con "
        f"freno) equivale a un disco de ~{diametro_equivalente*100:.0f} cm de diametro. Una recta con ordenada "
        f"(numpy polyfit) da b = {ordenada_numpy:.2f} N ~ 0, del orden del error de medida: confirma que F_D es "
        f"proporcional a q y que la recta por el origen es el modelo correcto.")
    return resultados


#   Apartado 3: Modelo atmosferico local (interpolacion)
#   Metodo: polinomio de Lagrange. Se necesita un solo punto y no hay que
#   resolver ningun sistema (no hay problemas de condicionamiento).
def interpolantes_densidad():
    spline_scipy = CubicSpline(altitudes_isa, densidades_isa)           # solo para comparar
    polinomio_scipy = BarycentricInterpolator(altitudes_isa, densidades_isa)   # mismo polinomio que Lagrange

    return {"my Lagrange": lambda h: Lagrange_interpolation(altitudes_isa, densidades_isa, h),
            "scipy Barycentric": polinomio_scipy,
            "numpy interp (lineal)": lambda h: interp(h, altitudes_isa, densidades_isa),
            "scipy CubicSpline": spline_scipy}


def apartado3_atmosfera(altitud=ALTITUD_APOGEO):
    densidad_por_metodo = {nombre: float(densidad_de(altitud))
                           for nombre, densidad_de in interpolantes_densidad().items()}
    densidad = densidad_por_metodo["my Lagrange"]               # la que usa el apartado 5
    densidad_lineal = densidad_por_metodo["numpy interp (lineal)"]

    resultados = {"altitud": altitud, "densidad_por_metodo": densidad_por_metodo, "densidad": densidad}

    perdida_de_densidad = (1 - densidad / RHO_NIVEL_MAR) * 100      # % respecto al nivel del mar
    # ORDEN DE MAGNITUD: rho(405 m) ~ 1.18 kg/m^3, entre 1.225 (nivel del mar) y 1.167
    # (500 m), como debe ser. La densidad cae ~1 % cada 100 m en la baja atmosfera.
    resultados["interpretacion"] = (
        f"rho({altitud:.0f} m) = {densidad:.5f} kg/m^3 con my Lagrange (polinomio de grado 5 por los 6 puntos "
        f"de la tabla). La interpolacion lineal de numpy da {densidad_lineal:.5f} kg/m^3, un "
        f"{abs(densidad_lineal - densidad) / densidad * 100:.3f} % distinto, porque la densidad varia casi "
        f"linealmente en estas cotas. En el apogeo el aire es solo un {perdida_de_densidad:.1f} % menos denso "
        f"que a nivel del mar: usar una rho media en el apartado 5 es buena aproximacion.")
    return resultados


#   Apartado 4: Cinematica a partir de la telemetria (derivacion)
#   Metodo: diferencias finitas de 3 puntos, error O(h^2) tambien en los
#   extremos (el primer punto es la velocidad de lanzamiento).
def apartado4_cinematica(t=t_tel, x=x_tel, y=y_tel):
    vx = FD_derivative(t, x)
    vy = FD_derivative(t, y)
    velocidad = sqrt(vx**2 + vy**2)
    angulo = degrees(arctan2(vy, vx))           # angulo de la trayectoria con la horizontal
    ay = FD_derivative(t, vy)                   # aceleracion vertical
    indice_apogeo = int(argmax(y))              # instante de altura maxima

    # comparacion con numpy (mismo esquema de 3 puntos)
    vx_numpy, vy_numpy = gradient(x, t, edge_order=2), gradient(y, t, edge_order=2)
    diferencia_numpy = max(array([norm(vx - vx_numpy, inf), norm(vy - vy_numpy, inf)]))

    ay_interior = ay[2:-2]                      # sin los extremos, los menos precisos
    resultados = {"vx": vx, "vy": vy, "velocidad": velocidad,
                  "velocidad_numpy": sqrt(vx_numpy**2 + vy_numpy**2),
                  "indice_apogeo": indice_apogeo, "diferencia_numpy": diferencia_numpy,
                  "ay_media": sum(ay_interior) / len(ay_interior)}

    i = indice_apogeo
    resultados["interpretacion"] = (
        f"Lanzamiento: v0 = {velocidad[0]:.1f} m/s con angulo {angulo[0]:.1f} deg (my FD_derivative y "
        f"numpy gradient coinciden, dif. max {diferencia_numpy:.1e}). En el apogeo (t = {t[i]:.1f} s) vy ~ 0 y "
        f"v = {velocidad[i]:.1f} m/s es puramente horizontal. vx cae de {vx[0]:.0f} a {vx[-1]:.0f} m/s: sin "
        f"rozamiento seria constante, asi que esa caida es la huella del drag. La aceleracion vertical "
        f"es ~{resultados['ay_media']:.0f} m/s^2 ({abs(resultados['ay_media'])/G0:.1f} g) y constante: mayor que g, "
        f"porque en la subida el drag se suma al peso (aunque en la bajada deberia restarse; la "
        f"telemetria simulada es una parabola perfecta).")
    return resultados


#   Apartado 5: Energia disipada por la atmosfera (integracion)
#   Metodo: Simpson. Paso uniforme (0.5 s) y 16 intervalos (par): error O(h^4).
def apartado5_energia(velocidad, CDA, densidad, t=t_tel):
    potencia = fuerza_resistencia(velocidad, CDA, densidad) * velocidad     # W, en cada instante

    resultados = {"potencia": potencia,
                  "W_simpson": Simpson_rule(potencia, t),
                  "W_simpson_scipy": simpson(potencia, x=t),           # comparacion
                  "W_acumulado": cumulative_trapezoidal(potencia, t)}  # solo para la curva de la grafica

    energia_cinetica_inicial = 0.5 * velocidad[0]**2        # J por kg de sonda
    resultados["interpretacion"] = (
        f"W_drag = {resultados['W_simpson']/1e3:.1f} kJ (my Simpson_rule, 16 intervalos, error O(h^4)); scipy "
        f"simpson coincide. La potencia disipada es maxima en el lanzamiento ({max(potencia)/1e3:.0f} kW) porque "
        f"P ~ v^3. Para comparar: la energia cinetica inicial es {energia_cinetica_inicial/1e3:.1f} kJ por kg, asi "
        f"que el aire se lleva la Ec de lanzamiento de ~{resultados['W_simpson']/energia_cinetica_inicial:.0f} kg de masa.")
    return resultados


#   Apartado 6: Prediccion del impacto (ceros de funciones)
#   Metodo: Newton. La derivada es analitica, y'(t) < 0 siempre (nunca se
#   anula) y la semilla esta muy cerca de la raiz: converge en pocas iteraciones.
def altura_caida(t, v_terminal=V_TERMINAL):
    tiempo_cayendo = t - INICIO_CAIDA
    return 400 - v_terminal * tiempo_cayendo - 150 * exp(-0.2 * tiempo_cayendo)


def velocidad_caida(t, v_terminal=V_TERMINAL):
    tiempo_cayendo = t - INICIO_CAIDA
    return -v_terminal + 30 * exp(-0.2 * tiempo_cayendo)


def apartado6_impacto(v_terminal=V_TERMINAL):
    def altura(t):                      # solo depende de t, como espera my_newton
        return altura_caida(t, v_terminal)

    def derivada_altura(t):
        return velocidad_caida(t, v_terminal)

    # Bolzano: y(inicio) > 0 e y(fin) < 0, asi que hay una raiz entre medias
    inicio_intervalo = INICIO_CAIDA
    fin_intervalo = INICIO_CAIDA + 600.0 / v_terminal
    semilla = INICIO_CAIDA + 400.0 / v_terminal           # raiz sin el termino exponencial

    t_newton, historial_newton = my_newton(altura, semilla, derivada_altura)

    resultados = {"v_terminal": v_terminal, "fin_intervalo": fin_intervalo,
                  "altura_inicio": altura(inicio_intervalo), "altura_fin": altura(fin_intervalo),
                  "t_newton": t_newton, "iteraciones_newton": len(historial_newton) - 1,
                  "historial_newton": historial_newton,
                  "t_newton_scipy": newton(altura, semilla, fprime=derivada_altura),     # comparacion
                  "v_impacto": abs(derivada_altura(t_newton))}

    resultados["interpretacion"] = (
        f"La sonda toca el suelo en t_impacto = {t_newton:.4f} s (my_newton: {resultados['iteraciones_newton']} iter. "
        f"desde t0 = {semilla:.2f} s; scipy newton coincide). La raiz existe y es unica: y({inicio_intervalo:.0f}) = "
        f"{resultados['altura_inicio']:.0f} m > 0, y({fin_intervalo:.1f}) = {resultados['altura_fin']:.0f} m < 0 (Bolzano) "
        f"e y'(t) < 0 siempre. Velocidad de impacto {resultados['v_impacto']:.1f} m/s "
        f"({resultados['v_impacto']/v_terminal*100:.0f} % de la velocidad terminal {v_terminal:.0f} m/s): el freno "
        f"pasivo limita la velocidad de impacto, que es lo que se buscaba.")
    return resultados


#   Resolucion completa: los 6 apartados en orden
def titulo(texto):
    print("\n" + "*" * 78 + f"\n {texto}\n" + "*" * 78)


def resolver_mision():
    mision = {}

    titulo("APARTADO 1 - Calibracion del acelerometro (sistema lineal M a = V)")
    mision[1] = apartado1_calibracion()
    for metodo, a in mision[1]["soluciones"].items():
        print(f"  {metodo:<12} a = [{a[0]:9.5f} {a[1]:9.5f} {a[2]:9.5f}] m/s^2")
    print("->", mision[1]["interpretacion"])

    titulo("APARTADO 2 - Caracterizacion aerodinamica (regresion F_D = CDA q)")
    mision[2] = apartado2_aerodinamica()
    apartado = mision[2]
    print(f"  my least_squares : CD*A = {apartado['CDA']:.6f} m^2    numpy lstsq : CD*A = {apartado['CDA_numpy']:.6f} m^2")
    print(f"  comprobacion (numpy polyfit, recta con ordenada): m = {apartado['pendiente_numpy']:.6f}, b = {apartado['ordenada_numpy']:.4f} N")
    print("->", apartado["interpretacion"])

    titulo("APARTADO 3 - Densidad en el apogeo (interpolacion)")
    mision[3] = apartado3_atmosfera()
    for metodo, densidad in mision[3]["densidad_por_metodo"].items():
        print(f"  {metodo:<24} rho(405 m) = {densidad:.6f} kg/m^3")
    print("->", mision[3]["interpretacion"])

    titulo("APARTADO 4 - Cinematica a partir de la telemetria (derivacion)")
    mision[4] = apartado4_cinematica()
    apartado = mision[4]
    print(f"  {'t (s)':>6} {'vx (m/s)':>10} {'vy (m/s)':>10} {'v (m/s)':>10}")
    for i in range(len(t_tel)):
        print(f"  {t_tel[i]:6.1f} {apartado['vx'][i]:10.1f} {apartado['vy'][i]:10.1f} {apartado['velocidad'][i]:10.1f}")
    print("->", apartado["interpretacion"])

    titulo("APARTADO 5 - Energia disipada por el drag (integracion)")
    # densidad media = la interpolada en el apogeo (como pide el enunciado)
    mision[5] = apartado5_energia(mision[4]["velocidad"], mision[2]["CDA"], mision[3]["densidad"])
    apartado = mision[5]
    print(f"  my Simpson_rule = {apartado['W_simpson']:.2f} J    scipy simpson = {apartado['W_simpson_scipy']:.2f} J")
    print("->", apartado["interpretacion"])

    titulo("APARTADO 6 - Instante de impacto (ceros de funciones)")
    mision[6] = apartado6_impacto()
    apartado = mision[6]
    print(f"  my_newton = {apartado['t_newton']:.8f} s ({apartado['iteraciones_newton']} iter.)    scipy newton = {apartado['t_newton_scipy']:.8f} s")
    print("->", apartado["interpretacion"])

    return mision


if __name__ == "__main__":

    resolver_mision()
