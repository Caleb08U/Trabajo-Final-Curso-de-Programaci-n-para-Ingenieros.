"""Simulador de vibraciones mecánicas.

Paquete con tres capas independientes:

* ``modelo``       -> física del problema (clases ``SistemaVibratorio`` y ``SistemaDosGDL``).
* ``solucionador`` -> solución numérica y analítica (clase ``Solucionador``).
* ``interfaz``     -> ventana de Tkinter (clase ``VentanaPrincipal``).

Las dos primeras capas NO dependen de la interfaz: se pueden usar desde un
script o desde la consola sin abrir ninguna ventana.
"""

__version__ = "1.0.0"

INTEGRANTES = ["Caleb_Perez_Avila", "Andrea_Carolina_Trujillo_Mestra", "Ximena_Tordecilla_Peña"]
