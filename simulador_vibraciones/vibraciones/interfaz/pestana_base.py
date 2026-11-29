"""Clase base de las tres pestañas (módulos) del simulador.

Cada módulo hereda de ``PestanaBase`` y solo implementa lo que cambia:

    _crear_panel(padre)        crea los campos de entrada
    _calcular(numero)          lee los campos, valida y devuelve una simulación
    _dibujar(sims, analitica)  dibuja en ``self.fig`` (llama a ``graficas.py``)
    _texto(sim)                texto de resultados (+ aviso opcional)
    _escribir_csv(ruta, sim)   exporta una simulación a CSV

Todo lo común (botones Simular / Limpiar / Exportar, gráficas incrustadas,
superposición de simulaciones, manejo de errores) vive aquí.
"""

from __future__ import annotations

import math
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .. import exportacion, graficas
from ..modelo import ErrorDeParametros, SistemaVibratorio
from ..solucionador import Solucionador
from .widgets import CampoNumerico, PanelDesplazable


class BloqueSistema1GDL:
    """Grupo de campos del sistema masa-resorte-amortiguador (módulos 1 y 2).

    Contiene m, k, el amortiguamiento (un botón de opción elige si se da como
    c o como ζ), x₀, v₀ y el tiempo de simulación.
    """

    def __init__(self, padre, al_enter, valores):
        marco = ttk.LabelFrame(padre, text="Sistema (1 GDL)", padding=6)
        marco.pack(fill="x", padx=6, pady=(6, 3))
        marco.columnconfigure(1, weight=1)

        self.m = CampoNumerico(marco, 0, "m", "kg", valores["m"], "m (masa)",
                               al_enter, positivo=True)
        self.k = CampoNumerico(marco, 1, "k", "N/m", valores["k"], "k (rigidez)",
                               al_enter, positivo=True)

        self.modo = tk.StringVar(value="c")
        fila = ttk.Frame(marco)
        fila.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(fila, text="Amortiguamiento dado por:").pack(side="left")
        for texto, valor in (("c", "c"), ("ζ", "zeta")):
            ttk.Radiobutton(fila, text=texto, value=valor, variable=self.modo,
                            command=self._cambiar_modo).pack(side="left", padx=(8, 0))
        self.amort = CampoNumerico(marco, 3, "c", "N·s/m", valores["c"], "c (amortiguamiento)",
                                   al_enter, no_negativo=True)

        self.x0 = CampoNumerico(marco, 4, "x₀", "m", valores["x0"],
                                "x₀ (desplazamiento inicial)", al_enter)
        self.v0 = CampoNumerico(marco, 5, "v₀", "m/s", valores["v0"],
                                "v₀ (velocidad inicial)", al_enter)
        self.t_final = CampoNumerico(marco, 6, "t final", "s", valores["t_final"],
                                     "Tiempo de simulación", al_enter,
                                     positivo=True, maximo=3600)

    def _cambiar_modo(self):
        """Al alternar c ↔ ζ convierte el valor escrito para que el sistema no cambie."""
        modo = self.modo.get()
        try:
            cc = 2.0 * math.sqrt(self.m.leer() * self.k.leer())
            actual = self.amort.leer()
            valor = actual / cc if modo == "zeta" else actual * cc
            texto = f"{valor:.6g}"
        except ErrorDeParametros:
            texto = "0.1" if modo == "zeta" else "20"
        if modo == "zeta":
            self.amort.rotular("ζ", "—", "ζ (razón de amortiguamiento)")
        else:
            self.amort.rotular("c", "N·s/m", "c (amortiguamiento)")
        self.amort.poner(texto)

    def leer(self):
        """Valida todos los campos y devuelve (SistemaVibratorio, t_final).

        Lanza ``ErrorDeParametros`` si algún dato es inválido.
        """
        m, k = self.m.leer(), self.k.leer()
        amortiguamiento = self.amort.leer()
        x0, v0 = self.x0.leer(), self.v0.leer()
        t_final = self.t_final.leer()
        if self.modo.get() == "zeta":
            sistema = SistemaVibratorio(m, k, zeta=amortiguamiento, x0=x0, v0=v0)
        else:
            sistema = SistemaVibratorio(m, k, c=amortiguamiento, x0=x0, v0=v0)
        return sistema, t_final


class PestanaBase(ttk.Frame):
    """Plantilla común de una pestaña: panel de parámetros + gráficas + resultados."""

    titulo = "Módulo"                    # texto de la pestaña
    nombre_archivo = "resultados"        # nombre sugerido al exportar

    def __init__(self, master, ventana):
        super().__init__(master)
        self.ventana = ventana
        self.solucionador = Solucionador()
        self.historial = []              # simulaciones mostradas (para superponer)
        self.var_superponer = tk.BooleanVar(value=False)
        self.var_analitica = tk.BooleanVar(value=True)

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ---- columna izquierda: parámetros + botones --------------------
        izquierda = ttk.Frame(self)
        izquierda.grid(row=0, column=0, sticky="ns")
        izquierda.rowconfigure(0, weight=1)
        self.panel = PanelDesplazable(izquierda)
        self.panel.grid(row=0, column=0, sticky="ns")
        self._crear_panel(self.panel.contenido)
        self._crear_opciones(self.panel.contenido)
        self._crear_botones(izquierda)

        # ---- columna derecha: aviso + gráficas + resultados -------------
        derecha = ttk.Frame(self)
        derecha.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        derecha.columnconfigure(0, weight=1)
        derecha.rowconfigure(1, weight=1)

        self.aviso = ttk.Label(derecha, text="", foreground="#b00020", anchor="w",
                               wraplength=900)
        self.aviso.grid(row=0, column=0, sticky="ew")

        self.fig = graficas.crear_figura()
        self.lienzo = FigureCanvasTkAgg(self.fig, master=derecha)
        self.lienzo.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        barra = ttk.Frame(derecha)
        barra.grid(row=2, column=0, sticky="ew")
        self.barra_navegacion = NavigationToolbar2Tk(self.lienzo, barra)
        self.barra_navegacion.update()

        marco = ttk.LabelFrame(derecha, text="Resultados", padding=4)
        marco.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.texto = tk.Text(marco, height=11, wrap="word", font="TkFixedFont",
                             relief="flat", state="disabled")
        barra_texto = ttk.Scrollbar(marco, orient="vertical", command=self.texto.yview)
        self.texto.configure(yscrollcommand=barra_texto.set)
        barra_texto.pack(side="right", fill="y")
        self.texto.pack(side="left", fill="both", expand=True)
        self.texto.tag_configure("titulo", foreground="#1f4e79", underline=True)
        self.texto.tag_configure("alerta", foreground="#b00020")
        self.texto.tag_configure("ok", foreground="#1b7a2b")

    # ------------------------------------------------------------------
    # Construcción de la interfaz
    # ------------------------------------------------------------------
    def _crear_opciones(self, padre):
        marco = ttk.LabelFrame(padre, text="Opciones de gráfica", padding=6)
        marco.pack(fill="x", padx=6, pady=3)
        ttk.Checkbutton(marco, text="Superponer con simulaciones anteriores",
                        variable=self.var_superponer).pack(anchor="w")
        ttk.Checkbutton(marco, text="Mostrar solución analítica",
                        variable=self.var_analitica,
                        command=self._redibujar).pack(anchor="w")

    def _crear_botones(self, padre):
        marco = ttk.Frame(padre, padding=6)
        marco.grid(row=1, column=0, sticky="ew")
        for columna, (texto, orden) in enumerate((("Simular", self.simular),
                                                  ("Limpiar", self.limpiar),
                                                  ("Exportar", self.exportar))):
            ttk.Button(marco, text=texto, command=orden).grid(row=0, column=columna,
                                                              sticky="ew", padx=2)
            marco.columnconfigure(columna, weight=1)

    # ------------------------------------------------------------------
    # Métodos que cada módulo debe implementar
    # ------------------------------------------------------------------
    def _crear_panel(self, padre):
        raise NotImplementedError

    def _calcular(self, numero):
        raise NotImplementedError

    def _dibujar(self, simulaciones, mostrar_analitica):
        raise NotImplementedError

    def _texto(self, sim):
        """Devuelve (lista de (texto, etiqueta), aviso)."""
        raise NotImplementedError

    def _escribir_csv(self, ruta, sim):
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Acciones de los botones
    # ------------------------------------------------------------------
    def simular(self, mostrar_errores=True):
        """Lee los datos, resuelve y actualiza gráficas y resultados.

        Cualquier error se muestra en una ventana de mensaje: la aplicación
        nunca se cierra por un dato inválido.
        """
        numero = len(self.historial) + 1 if self.var_superponer.get() else 1
        try:
            sim = self._calcular(numero)
        except ErrorDeParametros as error:
            if mostrar_errores:
                messagebox.showerror("Dato no válido", str(error), parent=self)
            self.ventana.estado(f"Error: {error}")
            return
        except Exception as error:                      # noqa: BLE001
            traceback.print_exc()
            if mostrar_errores:
                messagebox.showerror(
                    "Error en el cálculo",
                    f"Ocurrió un error inesperado:\n\n{error}\n\n"
                    "Revise los parámetros e intente de nuevo.", parent=self)
            self.ventana.estado("Error inesperado en el cálculo.")
            return

        if not self.var_superponer.get():
            self.historial.clear()
        self.historial.append(sim)
        self._redibujar()
        bloques, aviso = self._texto(sim)
        for advertencia in getattr(sim, "advertencias", []):
            bloques.append((f"\n⚠ {advertencia}\n", "alerta"))
        self._escribir_resultados(bloques)
        self.aviso.configure(text=aviso)
        self.ventana.estado(f"{self.titulo}: simulación {len(self.historial)} calculada.")

    def limpiar(self):
        """Borra gráficas, resultados y el historial de simulaciones."""
        self.historial.clear()
        self.fig.clear()
        self.lienzo.draw_idle()
        self._escribir_resultados([])
        self.aviso.configure(text="")
        self.ventana.estado(f"{self.titulo}: gráficas limpiadas.")

    def _redibujar(self):
        if not self.historial:
            return
        self._dibujar(self.historial, self.var_analitica.get())
        self.lienzo.draw_idle()

    def _escribir_resultados(self, bloques):
        self.texto.configure(state="normal")
        self.texto.delete("1.0", "end")
        for contenido, etiqueta in bloques:
            if etiqueta:
                self.texto.insert("end", contenido, etiqueta)
            else:
                self.texto.insert("end", contenido)
        self.texto.configure(state="disabled")

    # ------------------------------------------------------------------
    # Exportación
    # ------------------------------------------------------------------
    def _hay_resultados(self) -> bool:
        if self.historial:
            return True
        messagebox.showinfo("Exportar", "Primero ejecute una simulación.", parent=self)
        return False

    def _pedir_ruta(self, titulo, extension, tipo):
        return filedialog.asksaveasfilename(
            parent=self, title=titulo, defaultextension=extension,
            filetypes=[(tipo, f"*{extension}")],
            initialfile=f"{self.nombre_archivo}{extension}")

    def _guardar_csv(self, ruta):
        rutas = exportacion.rutas_para_simulaciones(ruta, len(self.historial))
        for destino, sim in zip(rutas, self.historial):
            self._escribir_csv(destino, sim)
        return rutas

    def _guardar_png(self, ruta):
        ruta = Path(ruta)
        if ruta.suffix.lower() != ".png":
            ruta = Path(f"{ruta}.png")
        self.fig.savefig(ruta, dpi=200)
        return ruta

    def guardar_csv(self):
        """Archivo > Guardar resultados (CSV)."""
        if not self._hay_resultados():
            return
        ruta = self._pedir_ruta("Guardar resultados (CSV)", ".csv", "Archivo CSV")
        if not ruta:
            return
        try:
            rutas = self._guardar_csv(ruta)
        except OSError as error:
            messagebox.showerror("No se pudo guardar", str(error), parent=self)
            return
        messagebox.showinfo("Resultados guardados",
                            "Se guardó:\n" + "\n".join(str(r) for r in rutas), parent=self)

    def guardar_png(self):
        """Archivo > Guardar gráficas (PNG)."""
        if not self._hay_resultados():
            return
        ruta = self._pedir_ruta("Guardar gráficas (PNG)", ".png", "Imagen PNG")
        if not ruta:
            return
        try:
            destino = self._guardar_png(ruta)
        except OSError as error:
            messagebox.showerror("No se pudo guardar", str(error), parent=self)
            return
        messagebox.showinfo("Gráfica guardada", f"Se guardó:\n{destino}", parent=self)

    def exportar(self):
        """Botón Exportar: guarda el CSV y la imagen PNG con el mismo nombre base."""
        if not self._hay_resultados():
            return
        ruta = self._pedir_ruta("Exportar resultados (CSV + PNG)", ".csv", "Archivo CSV")
        if not ruta:
            return
        try:
            archivos = self._guardar_csv(ruta)
            base = Path(ruta)
            if base.suffix.lower() == ".csv":
                base = base.with_suffix("")
            archivos.append(self._guardar_png(Path(f"{base}.png")))
        except OSError as error:
            messagebox.showerror("No se pudo exportar", str(error), parent=self)
            return
        messagebox.showinfo("Exportación completa",
                            "Se guardó:\n" + "\n".join(str(a) for a in archivos), parent=self)
