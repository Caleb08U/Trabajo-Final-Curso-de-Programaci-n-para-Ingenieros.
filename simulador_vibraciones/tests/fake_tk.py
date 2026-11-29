"""Tkinter "de mentira" para probar la lógica de la interfaz sin abrir ventanas.

No dibuja nada: los widgets aceptan cualquier llamada y registran lo que
importa (variables, texto de los cuadros de resultados, mensajes mostrados).
Sirve para detectar errores de nuestro código (nombres mal escritos,
atributos inexistentes, excepciones al simular, exportar o dibujar), pero NO
reemplaza probar la aplicación real con ``python main.py``.

Uso:
    from tests import fake_tk
    fake_tk.instalar()      # antes de importar vibraciones.interfaz
    ...
    fake_tk.desinstalar()
"""

from __future__ import annotations

import sys
import types

from matplotlib.backends.backend_agg import FigureCanvasAgg

MENSAJES = []          # (tipo, titulo, texto) de los messagebox mostrados
RESPUESTAS = {"guardar": "", "abrir": ""}   # rutas que "elige" el usuario


class TclError(Exception):
    pass


class Variable:
    def __init__(self, master=None, value=None, name=None):
        self._valor = value
        self._trazas = []

    def get(self):
        return self._valor

    def set(self, valor):
        self._valor = valor
        for funcion in list(self._trazas):
            funcion("var", "", "write")

    def trace_add(self, modo, funcion):
        self._trazas.append(funcion)


class StringVar(Variable):
    def __init__(self, master=None, value="", name=None):
        super().__init__(master, str(value))

    def set(self, valor):
        super().set(str(valor))


class DoubleVar(Variable):
    def __init__(self, master=None, value=0.0, name=None):
        super().__init__(master, float(value))


class BooleanVar(Variable):
    def __init__(self, master=None, value=False, name=None):
        super().__init__(master, bool(value))


class Widget:
    """Acepta cualquier método (grid, pack, bind, state, ...) sin hacer nada."""

    def __init__(self, *args, **kwargs):
        self.master = args[0] if args else kwargs.get("master")
        self.opciones = dict(kwargs)
        self._estado = []

    def __getattr__(self, nombre):
        if nombre.startswith("__"):
            raise AttributeError(nombre)
        return lambda *a, **k: None

    def configure(self, **kwargs):
        self.opciones.update(kwargs)

    config = configure

    def cget(self, clave):
        return self.opciones.get(clave)

    def state(self, estados=None):
        if estados is not None:
            self._estado = list(estados)
        return self._estado

    # Valores razonables para los métodos que devuelven algo
    def winfo_height(self):
        return 100

    def winfo_pointerxy(self):
        return (0, 0)

    def winfo_containing(self, x, y):
        return None

    def bbox(self, *a):
        return (0, 0, 10, 10)

    def create_window(self, *a, **k):
        return 1

    def after(self, ms, funcion=None, *args):
        return "after#1"

    def mainloop(self):
        pass


class Tk(Widget):
    pass


class Text(Widget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contenido = ""
        self.insertados = []

    def delete(self, *a):
        self.contenido = ""
        self.insertados = []

    def insert(self, indice, texto, *etiquetas):
        self.contenido += texto
        self.insertados.append((texto, etiquetas))


class Notebook(Widget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hijos = []
        self.actual = 0

    def add(self, hijo, **kwargs):
        self.hijos.append((hijo, kwargs))

    def index(self, que):
        return self.actual


class Style:
    def __init__(self, master=None):
        pass

    def theme_names(self):
        return ["clam", "default"]

    def theme_use(self, nombre=None):
        pass

    def lookup(self, *args):
        return "#f0f0f0"


class FigureCanvasTkAgg(FigureCanvasAgg):
    def __init__(self, figure, master=None):
        super().__init__(figure)
        self._widget = Widget(master)

    def get_tk_widget(self):
        return self._widget

    def draw_idle(self, *args, **kwargs):
        self.draw()          # renderiza de verdad para detectar errores de dibujo


class NavigationToolbar2Tk:
    def __init__(self, canvas, window, *, pack_toolbar=True):
        pass

    def update(self):
        pass


def _mensaje(tipo):
    def funcion(titulo=None, mensaje=None, **kwargs):
        MENSAJES.append((tipo, titulo, mensaje))
    return funcion


def _crear_modulos():
    tk = types.ModuleType("tkinter")
    ttk = types.ModuleType("tkinter.ttk")
    messagebox = types.ModuleType("tkinter.messagebox")
    filedialog = types.ModuleType("tkinter.filedialog")
    backend = types.ModuleType("matplotlib.backends.backend_tkagg")

    for nombre in ("Frame", "Canvas", "Toplevel", "Menu", "Label"):
        setattr(tk, nombre, type(nombre, (Widget,), {}))
    tk.Tk, tk.Text = Tk, Text
    tk.StringVar, tk.DoubleVar, tk.BooleanVar = StringVar, DoubleVar, BooleanVar
    tk.TclError = TclError

    for nombre in ("Frame", "LabelFrame", "Label", "Entry", "Button", "Combobox",
                   "Checkbutton", "Radiobutton", "Scale", "Scrollbar"):
        setattr(ttk, nombre, type(nombre, (Widget,), {}))
    ttk.Notebook, ttk.Style = Notebook, Style

    messagebox.showerror = _mensaje("error")
    messagebox.showinfo = _mensaje("info")
    messagebox.showwarning = _mensaje("aviso")
    filedialog.asksaveasfilename = lambda **k: RESPUESTAS["guardar"]
    filedialog.askopenfilename = lambda **k: RESPUESTAS["abrir"]

    backend.FigureCanvasTkAgg = FigureCanvasTkAgg
    backend.NavigationToolbar2Tk = NavigationToolbar2Tk

    tk.ttk, tk.messagebox, tk.filedialog = ttk, messagebox, filedialog
    return {"tkinter": tk, "tkinter.ttk": ttk, "tkinter.messagebox": messagebox,
            "tkinter.filedialog": filedialog,
            "matplotlib.backends.backend_tkagg": backend}


_GUARDADOS = {}


def instalar():
    """Reemplaza tkinter por la versión simulada (y descarta módulos ya importados)."""
    MENSAJES.clear()
    for nombre, modulo in _crear_modulos().items():
        _GUARDADOS[nombre] = sys.modules.get(nombre)
        sys.modules[nombre] = modulo
    for nombre in [n for n in sys.modules if n.startswith("vibraciones.interfaz")]:
        del sys.modules[nombre]


def desinstalar():
    """Restaura los módulos originales."""
    for nombre, original in _GUARDADOS.items():
        if original is None:
            sys.modules.pop(nombre, None)
        else:
            sys.modules[nombre] = original
    _GUARDADOS.clear()
    for nombre in [n for n in sys.modules if n.startswith("vibraciones.interfaz")]:
        del sys.modules[nombre]
