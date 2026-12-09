from modulos import physics, gui

if __name__ == "__main__":
    resultados = physics.resolver_mision()   # resuelve e interpreta los 6 apartados
    gui.lanzar(resultados)                   # abre el dashboard interactivo
