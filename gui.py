import os
import sys

import matplotlib
if "--sin-gui" in sys.argv:
    matplotlib.use("Agg")          # sin ventana: solo para guardar capturas
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons

from numpy import arange, zeros, abs, linspace

from . import physics


plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.titleweight": "bold",
                     "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "legend.fontsize": 14, "lines.linewidth": 2.5, "lines.markersize": 9})
LETRA_PANEL = 26

# Zona de la figura reservada a las graficas
ZONA_GRAFICAS = (0.29, 0.44, 0.68, 0.48)
COLORES = {"azul": "#1f5fa8", "naranja": "#e07b1a", "verde": "#2a9d55",
           "rojo": "#c0392b", "gris": "#7f8c8d", "morado": "#7d3c98"}


def crear_graficas(fig, cuantas=1, separacion=0.08):
    """Divide la zona de graficas en 'cuantas' graficas puestas una al lado de la otra."""
    izquierda, abajo, ancho_total, alto = ZONA_GRAFICAS
    ancho = (ancho_total - separacion * (cuantas - 1)) / cuantas
    return [fig.add_axes([izquierda + i * (ancho + separacion), abajo, ancho, alto]) for i in range(cuantas)]


def comparacion(nombre_propio, valor_propio, nombre_libreria, valor_libreria, diferencia):
    """Texto del panel: nuestro metodo, el de numpy/scipy y la diferencia entre ambos."""
    return (f"{nombre_propio:<19}{valor_propio}\n"
            f"{nombre_libreria:<19}{valor_libreria}\n"
            f"{'diferencia':<19}{diferencia:.1e}")


#   Vistas: una funcion por apartado

def vista_1(fig, mision):
    """Apartado 1: aceleraciones por eje y matriz de acoplamiento M."""
    apartado = mision[1]
    aceleracion = apartado["aceleracion"]
    grafica_barras, grafica_matriz = crear_graficas(fig, 2, separacion=0.09)

    # barras emparejadas: voltaje medido (gris) y aceleracion real (azul) de cada eje
    ejes = arange(3)
    grafica_barras.bar(ejes - 0.2, physics.V_medido, 0.4, label="V medido (mV)", color=COLORES["gris"])
    grafica_barras.bar(ejes + 0.2, aceleracion, 0.4, label="a real (m/s²)", color=COLORES["azul"])
    for eje in ejes:
        altura_texto = aceleracion[eje] + (3 if aceleracion[eje] >= 0 else -12)
        grafica_barras.text(eje + 0.2, altura_texto, f"{aceleracion[eje]:.1f}",
                            ha="center", fontsize=15, weight="bold", color=COLORES["azul"])
    grafica_barras.axhline(0, color="k", lw=0.8)
    grafica_barras.set_xticks(ejes, ["x", "y", "z"])
    grafica_barras.set_ylim(-20, 120)
    grafica_barras.set_xlabel("Eje del acelerómetro")
    grafica_barras.set_ylabel("V (mV)  /  a (m/s²)")
    grafica_barras.set_title("M·a = V")
    grafica_barras.legend(loc="upper left")
    grafica_barras.grid(axis="y", alpha=0.3)

    # matriz de acoplamiento: casi diagonal (los ejes apenas se mezclan)
    M = physics.M_calib
    grafica_matriz.imshow(abs(M), cmap="Blues", vmin=0, vmax=1.2)
    for fila in range(3):
        for columna in range(3):
            grafica_matriz.text(columna, fila, f"{M[fila, columna]:.2f}", ha="center", va="center",
                                fontsize=18, color="white" if fila == columna else "k")
    grafica_matriz.set_xticks(ejes, ["a_x", "a_y", "a_z"])
    grafica_matriz.set_yticks(ejes, ["V_x", "V_y", "V_z"])
    grafica_matriz.set_xlabel("Aceleración real (m/s²)")
    grafica_matriz.set_ylabel("Voltaje medido (mV)")
    grafica_matriz.set_title(f"Matriz M  (cond = {apartado['numero_condicion']:.2f})")

    def vector(a):
        return f"a = [{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}] m/s²"
    soluciones = apartado["soluciones"]
    texto = comparacion("my Gauss", vector(soluciones["my Gauss"]),
                        "numpy solve", vector(soluciones["numpy solve"]), apartado["diferencia_numpy"])
    return texto, None


def vista_2(fig, mision):
    """Apartado 2: ensayos del tunel, recta de regresion y slider de velocidad."""
    apartado = mision[2]
    CDA = apartado["CDA"]
    grafica, = crear_graficas(fig, 1)

    q = linspace(0, 3500, 101)                                    # presiones para dibujar la recta
    grafica.plot(physics.q_tunel, physics.F_drag_tunel, "o", ms=11, color=COLORES["azul"], label="Ensayos en túnel")
    grafica.plot(q, CDA * q, "-", color=COLORES["naranja"], label="F = (C_D·A)·q")
    estrella, = grafica.plot([], [], "*", ms=24, color=COLORES["rojo"], label="Slider")
    guia, = grafica.plot([], [], ":", color=COLORES["rojo"])
    grafica.set_xlabel("Presión dinámica q (Pa)")
    grafica.set_ylabel("Fuerza de resistencia F_D (N)")
    grafica.set_title("Regresión por mínimos cuadrados")
    grafica.set_xlim(0, 3500)
    grafica.set_ylim(0, 95)
    grafica.grid(alpha=0.3)
    grafica.legend(loc="upper left")

    texto_fijo = comparacion("my least_squares", f"C_D·A = {CDA:.6f} m²",
                             "numpy lstsq", f"C_D·A = {apartado['CDA_numpy']:.6f} m²",
                             abs(CDA - apartado["CDA_numpy"]))

    def update_velocidad(velocidad):
        """Slider: con la velocidad elegida calcula q y F_D y mueve la estrella sobre la recta."""
        q_elegida = 0.5 * physics.RHO_NIVEL_MAR * velocidad**2
        F_elegida = physics.fuerza_resistencia(velocidad, CDA)
        estrella.set_data([q_elegida], [F_elegida])
        guia.set_data([q_elegida, q_elegida, 0], [0, F_elegida, F_elegida])
        return texto_fijo + f"\n► v = {velocidad:.0f} m/s  →  F_D = {F_elegida:.1f} N"

    return texto_fijo, {"etiqueta": "Velocidad v (m/s)", "minimo": 0, "maximo": 75, "inicial": 50,
                        "update": update_velocidad}


def vista_3(fig, mision):
    """Apartado 3: tabla ISA, polinomio de Lagrange y slider de altitud."""
    apartado = mision[3]
    grafica, = crear_graficas(fig, 1)

    densidad_de = physics.interpolantes_densidad()          # metodo -> funcion densidad(h)
    h = linspace(0, 2500, 300)                              # 300 altitudes para la curva
    grafica.plot(physics.densidades_isa, physics.altitudes_isa, "s", ms=11, color=COLORES["azul"], label="Tabla ISA")
    grafica.plot(densidad_de["my Lagrange"](h), h, "-", color=COLORES["morado"], label="my Lagrange")
    grafica.plot(apartado["densidad"], apartado["altitud"], "o", ms=14, color=COLORES["rojo"], label="Apogeo (405 m)")
    grafica.axhline(apartado["altitud"], color=COLORES["rojo"], ls=":", lw=1.5)
    estrella, = grafica.plot([], [], "*", ms=22, color=COLORES["naranja"], label="Slider")
    grafica.set_xlabel("Densidad ρ (kg/m³)")
    grafica.set_ylabel("Altitud h (m)")
    grafica.set_title("Atmósfera ISA: interpolación de Lagrange")
    grafica.grid(alpha=0.3)
    grafica.legend(loc="upper right")

    densidades = apartado["densidad_por_metodo"]
    texto_fijo = comparacion("my Lagrange", f"ρ(405 m) = {densidades['my Lagrange']:.6f} kg/m³",
                             "scipy Barycentric", f"ρ(405 m) = {densidades['scipy Barycentric']:.6f} kg/m³",
                             abs(densidades["my Lagrange"] - densidades["scipy Barycentric"]))

    def update_altitud(altitud):
        """Slider: densidad a la altitud elegida con nuestro Lagrange."""
        densidad = densidad_de["my Lagrange"](altitud)
        estrella.set_data([densidad], [altitud])
        return texto_fijo + f"\n► h = {altitud:.0f} m  →  ρ = {densidad:.4f} kg/m³"

    return texto_fijo, {"etiqueta": "Altitud h (m)", "minimo": 0, "maximo": 2500,
                        "inicial": apartado["altitud"], "update": update_altitud}


def vista_4(fig, mision):
    """Apartado 4: trayectoria del radar y velocidades frente al tiempo."""
    apartado = mision[4]
    t, x, y = physics.t_tel, physics.x_tel, physics.y_tel
    apogeo = apartado["indice_apogeo"]
    grafica_trayectoria, grafica_velocidades = crear_graficas(fig, 2, separacion=0.08)

    grafica_trayectoria.plot(x, y, "o-", color=COLORES["azul"], label="Radar")
    grafica_trayectoria.plot(x[apogeo], y[apogeo], "*", ms=24, color=COLORES["rojo"], label="Apogeo")
    grafica_trayectoria.set_xlabel("x (m)")
    grafica_trayectoria.set_ylabel("y (m)")
    grafica_trayectoria.set_title("Trayectoria")
    grafica_trayectoria.set_ylim(0, 460)
    grafica_trayectoria.grid(alpha=0.3)
    grafica_trayectoria.legend(loc="lower center")

    grafica_velocidades.plot(t, apartado["vx"], "o-", color=COLORES["azul"], label="v_x")
    grafica_velocidades.plot(t, apartado["vy"], "s-", color=COLORES["verde"], label="v_y")
    grafica_velocidades.plot(t, apartado["velocidad"], "^-", color=COLORES["rojo"], label="|v|")
    grafica_velocidades.axhline(0, color="k", lw=0.8)
    grafica_velocidades.set_xlabel("t (s)")
    grafica_velocidades.set_ylabel("Velocidad (m/s)")
    grafica_velocidades.set_title("Diferencias finitas (3 puntos)")
    grafica_velocidades.grid(alpha=0.3)
    grafica_velocidades.legend(loc="lower left")

    texto = comparacion("my FD_derivative", f"v0 = {apartado['velocidad'][0]:.2f} m/s",
                        "numpy gradient", f"v0 = {apartado['velocidad_numpy'][0]:.2f} m/s",
                        apartado["diferencia_numpy"])
    return texto, None


def vista_5(fig, mision):
    """Apartado 5: potencia disipada (area = trabajo) y energia acumulada."""
    apartado = mision[5]
    t = physics.t_tel
    potencia_kW = apartado["potencia"] / 1000
    grafica_potencia, = crear_graficas(fig, 1)
    izquierda, abajo, ancho, alto = ZONA_GRAFICAS
    grafica_potencia.set_position([izquierda, abajo, ancho - 0.05, alto])    # hueco para el eje de la derecha

    grafica_potencia.fill_between(t, potencia_kW, color=COLORES["naranja"], alpha=0.35, label="Área = W_drag")
    grafica_potencia.plot(t, potencia_kW, "o-", color=COLORES["naranja"], label="Potencia P = F_D·v")
    grafica_potencia.set_xlabel("t (s)")
    grafica_potencia.set_ylabel("Potencia (kW)", color=COLORES["naranja"])
    grafica_potencia.grid(alpha=0.3)

    grafica_energia = grafica_potencia.twinx()              # segundo eje y (a la derecha) para la energia
    grafica_energia.plot(t, apartado["W_acumulado"] / 1000, "-", lw=3, color=COLORES["azul"], label="Energía acumulada")
    grafica_energia.set_ylabel("Energía (kJ)", color=COLORES["azul"])
    grafica_potencia.set_title("Energía disipada: integración de Simpson")

    # una sola leyenda con las curvas de los dos ejes
    lineas_1, nombres_1 = grafica_potencia.get_legend_handles_labels()
    lineas_2, nombres_2 = grafica_energia.get_legend_handles_labels()
    grafica_potencia.legend(lineas_1 + lineas_2, nombres_1 + nombres_2, loc="center right")

    texto = comparacion("my Simpson_rule", f"W = {apartado['W_simpson']/1e3:.4f} kJ",
                        "scipy simpson", f"W = {apartado['W_simpson_scipy']/1e3:.4f} kJ",
                        abs(apartado["W_simpson"] - apartado["W_simpson_scipy"]))
    return texto, None


def vista_6(fig, mision):
    """Apartado 6: caida, punto de impacto, convergencia y slider de velocidad terminal."""
    grafica_caida, grafica_convergencia = crear_graficas(fig, 2, separacion=0.09)

    curva_modelo, = grafica_caida.plot([], [], "-", color=COLORES["azul"], label="Modelo y(t)")
    fase_de_caida = physics.t_tel >= physics.INICIO_CAIDA           # mascara: solo t >= 5 s
    grafica_caida.plot(physics.t_tel[fase_de_caida], physics.y_tel[fase_de_caida], "o",
                       color=COLORES["gris"], label="Radar")
    puntos_newton, = grafica_caida.plot([], [], "x", ms=12, mew=3, color=COLORES["morado"], label="Newton")
    estrella_impacto, = grafica_caida.plot([], [], "*", ms=24, color=COLORES["rojo"], label="Impacto")
    grafica_caida.axhline(0, color="k", lw=1)
    grafica_caida.set_xlabel("t (s)")
    grafica_caida.set_ylabel("Altitud y (m)")
    grafica_caida.set_title("Caída: buscamos y(t) = 0")
    grafica_caida.grid(alpha=0.3)
    grafica_caida.legend(loc="upper right")

    grafica_convergencia.set_yscale("log")
    linea_newton, = grafica_convergencia.plot([], [], "s-", ms=10, color=COLORES["morado"], label="my_newton")
    grafica_convergencia.set_xlabel("Iteración k")
    grafica_convergencia.set_ylabel("Error |t_k − t_impacto| (s)")
    grafica_convergencia.set_title("Convergencia de Newton")
    grafica_convergencia.grid(alpha=0.3, which="both")
    grafica_convergencia.legend(loc="upper right")

    def update_v_terminal(v_terminal):
        """Slider: vuelve a buscar la raiz con la nueva velocidad terminal y redibuja todo."""
        impacto = physics.apartado6_impacto(v_terminal)
        t_impacto = impacto["t_newton"]

        t = linspace(physics.INICIO_CAIDA, impacto["fin_intervalo"], 300)
        curva_modelo.set_data(t, physics.altura_caida(t, v_terminal))
        puntos_newton.set_data(impacto["historial_newton"], zeros(len(impacto["historial_newton"])))
        estrella_impacto.set_data([t_impacto], [0])
        grafica_caida.set_xlim(4.5, max(impacto["fin_intervalo"], 8.5))
        grafica_caida.set_ylim(-60, 420)

        # error de cada iteracion (+1e-16 para poder dibujarlo en escala logaritmica)
        error_newton = abs(impacto["historial_newton"] - t_impacto) + 1e-16
        linea_newton.set_data(arange(len(error_newton)), error_newton)
        grafica_convergencia.set_xlim(-0.5, len(error_newton) - 0.5)
        grafica_convergencia.set_ylim(1e-16, 10)

        return (comparacion("my_newton", f"t = {t_impacto:.8f} s  ({impacto['iteraciones_newton']} iter.)",
                            "scipy newton", f"t = {impacto['t_newton_scipy']:.8f} s",
                            abs(t_impacto - impacto["t_newton_scipy"]))
                + f"\n► v_t = {v_terminal:.0f} m/s  →  v_impacto = {impacto['v_impacto']:.1f} m/s")

    v_terminal_inicial = mision[6]["v_terminal"]
    return update_v_terminal(v_terminal_inicial), {"etiqueta": "v terminal (m/s)", "minimo": 31,
                                                   "maximo": 60, "inicial": v_terminal_inicial,
                                                   "update": update_v_terminal}


# Menu: texto del RadioButtons -> funcion que dibuja esa vista
VISTAS = {
    "1. Sistema lineal": vista_1,
    "2. Regresión": vista_2,
    "3. Interpolación": vista_3,
    "4. Derivación": vista_4,
    "5. Integración": vista_5,
    "6. Ceros": vista_6,
}


#   Pantalla completa
def build_screen(mision, capturas=False, mostrar=True):
    """
    Crea la ventana con el menu, los botones, el panel de resultados y la
    primera vista, y conecta cada widget con su funcion de respuesta.
      Inputs:  mision   : resultados de physics.resolver_mision()
               capturas : si True, guarda un PNG de cada vista en ./capturas
               mostrar  : si True, abre la ventana (plt.show)
      return:  diccionario con la figura y los widgets (util para probar la GUI)
    """

    # --- funciones que responden a los widgets ---

    def dibujar_vista(nombre_vista):
        """RadioButtons: borra la vista anterior y dibuja la elegida (con su slider, si tiene)."""
        for grafica in vista_actual["graficas"]:
            grafica.remove()

        texto, slider = VISTAS[nombre_vista](fig, mision)
        panel.set_text(texto)

        vista_actual["slider"] = None
        if slider is not None:
            zona_slider = plt.axes([0.42, 0.315, 0.45, 0.035], facecolor="#eef3f9")
            nuevo_slider = Slider(zona_slider, slider["etiqueta"], slider["minimo"], slider["maximo"],
                                  valinit=slider["inicial"], color=COLORES["naranja"])
            nuevo_slider.label.set_fontsize(16)
            nuevo_slider.valtext.set_fontsize(16)

            def al_mover_slider(valor):
                panel.set_text(slider["update"](float(valor)))
                fig.canvas.draw_idle()

            nuevo_slider.on_changed(al_mover_slider)
            al_mover_slider(slider["inicial"])
            vista_actual["slider"] = nuevo_slider      # se guarda: sin referencia, Python lo borraria

        vista_actual["graficas"] = [grafica for grafica in fig.axes if grafica not in zonas_fijas]
        fig.canvas.draw_idle()

    def mover_vista(paso):
        """Botones: paso = -1 (Anterior) o +1 (Siguiente); circular, de la 6 se vuelve a la 1."""
        nombres = list(VISTAS.keys())
        posicion_actual = nombres.index(menu.value_selected)
        menu.set_active((posicion_actual + paso) % len(nombres))     # esto ya llama a dibujar_vista

    # --- ventana ---
    fig = plt.figure(figsize=(16, 9))
    try:
        fig.canvas.manager.set_window_title("Misión ÍCARO — Dashboard de dinámica de vuelo")
    except AttributeError:          # en modo sin ventana no hay barra de titulo
        pass
    fig.text(0.015, 0.94, "MISIÓN ÍCARO", fontsize=26, weight="bold", color=COLORES["azul"])

    # --- menu de apartados ---
    zona_menu = plt.axes([0.01, 0.45, 0.22, 0.44], facecolor="#eef3f9")
    menu = RadioButtons(zona_menu, list(VISTAS.keys()), active=0)
    for etiqueta in menu.labels:
        etiqueta.set_fontsize(17)
    menu.on_clicked(dibujar_vista)

    # --- botones Anterior / Siguiente ---
    zona_anterior = plt.axes([0.01, 0.37, 0.105, 0.06])
    zona_siguiente = plt.axes([0.125, 0.37, 0.105, 0.06])
    boton_anterior = Button(zona_anterior, "◀ Anterior", color="#eef3f9", hovercolor="#d6e4f5")
    boton_siguiente = Button(zona_siguiente, "Siguiente ▶", color="#eef3f9", hovercolor="#d6e4f5")
    for boton in (boton_anterior, boton_siguiente):
        boton.label.set_fontsize(16)
    boton_anterior.on_clicked(lambda evento: mover_vista(-1))
    boton_siguiente.on_clicked(lambda evento: mover_vista(+1))

    # --- panel de resultados: nuestro metodo frente a numpy / scipy ---
    zona_panel = plt.axes([0.01, 0.015, 0.98, 0.27], facecolor="#fbfbf4")
    zona_panel.set_xticks([])
    zona_panel.set_yticks([])
    panel = zona_panel.text(0.015, 0.90, "", va="top", ha="left", fontsize=LETRA_PANEL,
                            family="monospace", linespacing=1.4, transform=zona_panel.transAxes)

    # zonas que nunca se borran y lo que ha dibujado la vista actual
    zonas_fijas = [zona_menu, zona_anterior, zona_siguiente, zona_panel]
    vista_actual = {"graficas": [], "slider": None}
    dibujar_vista(list(VISTAS.keys())[0])

    if capturas:
        os.makedirs("capturas", exist_ok=True)
        for numero in range(len(VISTAS)):
            menu.set_active(numero)
            fig.savefig(os.path.join("capturas", f"apartado_{numero+1}.png"), dpi=110)
        menu.set_active(0)
        print("\nCapturas guardadas en ./capturas")

    if mostrar:
        plt.show()

    return {"fig": fig, "menu": menu, "panel": panel, "vista_actual": vista_actual,
            "boton_anterior": boton_anterior, "boton_siguiente": boton_siguiente}


#   Lo que llama main.py
def lanzar(mision):
    """
    Abre el dashboard. Opciones al lanzar el programa:
        --capturas  guarda un PNG de cada vista
        --sin-gui   no abre la ventana
    """
    return build_screen(mision, capturas="--capturas" in sys.argv, mostrar="--sin-gui" not in sys.argv)
