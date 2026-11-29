"""Widgets reutilizables de la interfaz (Tkinter / ttk).

* ``PanelDesplazable``  marco con barra de desplazamiento vertical (el panel
                        de parámetros del módulo 2 es más alto que muchas pantallas).
* ``CampoNumerico``     fila "etiqueta | campo de texto | unidad" que sabe leer y
                        validar su valor.
* ``habilitar``         activa o desactiva cualquier widget ttk.
* ``fmt``               formato de números para los textos de resultados.
"""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from ..modelo import validar_numero


def habilitar(widget, activo: bool) -> None:
    """Activa (True) o desactiva (False) un widget ttk."""
    widget.state(["!disabled"] if activo else ["disabled"])


def fmt(valor, cifras: int = 4) -> str:
    """Número con ``cifras`` cifras significativas; usa ∞ para valores infinitos."""
    if valor is None:
        return "—"
    if isinstance(valor, float) and math.isinf(valor):
        return "∞"
    return f"{valor:.{cifras}g}"


class PanelDesplazable(ttk.Frame):
    """Marco desplazable. Los widgets hijos se agregan a ``self.contenido``.

    La rueda del ratón desplaza el panel solo cuando el puntero está encima de él.
    """

    def __init__(self, master, ancho: int = 330):
        super().__init__(master)
        fondo = ttk.Style().lookup("TFrame", "background") or "#f0f0f0"
        self._canvas = tk.Canvas(self, width=ancho, highlightthickness=0,
                                 borderwidth=0, background=fondo)
        barra = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self.contenido = ttk.Frame(self._canvas)
        self._ventana = self._canvas.create_window((0, 0), window=self.contenido, anchor="nw")
        self.contenido.bind("<Configure>", self._al_cambiar_contenido)
        self._canvas.bind("<Configure>", self._al_cambiar_canvas)
        for evento in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self._canvas.bind_all(evento, self._rueda, add="+")

    def _al_cambiar_contenido(self, _evento):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _al_cambiar_canvas(self, evento):
        self._canvas.itemconfigure(self._ventana, width=evento.width)

    def _puntero_sobre_el_panel(self) -> bool:
        try:
            x, y = self.winfo_pointerxy()
            widget = self.winfo_containing(x, y)
        except (tk.TclError, KeyError):
            return False
        while widget is not None:
            if widget is self._canvas or widget is self.contenido:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _rueda(self, evento):
        if not self._puntero_sobre_el_panel():
            return
        if self.contenido.winfo_height() <= self._canvas.winfo_height():
            return                                   # todo cabe: nada que desplazar
        if evento.num == 4:                          # Linux: rueda hacia arriba
            paso = -1
        elif evento.num == 5:                        # Linux: rueda hacia abajo
            paso = 1
        else:                                        # Windows y macOS
            paso = -1 if evento.delta > 0 else 1
        self._canvas.yview_scroll(paso, "units")


class CampoNumerico:
    """Una fila del panel de parámetros: etiqueta, campo de texto y unidad.

    Parámetros
    ----------
    padre : widget con layout ``grid``
    fila : int            fila donde se coloca
    etiqueta : str        símbolo mostrado (p. ej. "m")
    unidad : str          unidad mostrada (p. ej. "kg")
    valor : valor inicial
    nombre : str          nombre completo, solo para los mensajes de error
    al_enter : callable   se llama al presionar Enter dentro del campo
    **restricciones       se pasan a ``validar_numero`` (positivo=True, ...)
    """

    def __init__(self, padre, fila, etiqueta, unidad, valor, nombre,
                 al_enter=None, ancho=11, **restricciones):
        self.nombre = nombre
        self.restricciones = restricciones
        self.var = tk.StringVar(value=str(valor))
        self.etiqueta = ttk.Label(padre, text=etiqueta)
        self.entrada = ttk.Entry(padre, textvariable=self.var, width=ancho, justify="right")
        self.unidad = ttk.Label(padre, text=unidad, foreground="#555555")
        self.etiqueta.grid(row=fila, column=0, sticky="w", padx=(4, 6), pady=2)
        self.entrada.grid(row=fila, column=1, sticky="ew", pady=2)
        self.unidad.grid(row=fila, column=2, sticky="w", padx=(6, 4), pady=2)
        if al_enter is not None:
            self.entrada.bind("<Return>", lambda _evento: al_enter())

    def leer(self, **extra) -> float:
        """Devuelve el valor como ``float``; lanza ``ErrorDeParametros`` si es inválido."""
        restricciones = {**self.restricciones, **extra}
        return validar_numero(self.var.get(), self.nombre, **restricciones)

    def poner(self, valor) -> None:
        self.var.set(str(valor))

    def habilitar(self, activo: bool) -> None:
        for widget in (self.etiqueta, self.entrada, self.unidad):
            habilitar(widget, activo)

    def rotular(self, etiqueta: str, unidad: str, nombre: str) -> None:
        """Cambia el símbolo, la unidad y el nombre (usado al alternar c ↔ ζ)."""
        self.etiqueta.configure(text=etiqueta)
        self.unidad.configure(text=unidad)
        self.nombre = nombre
