"""Ventana principal: menú, pestañas (módulos 1 a 3) y barra de estado."""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .. import INTEGRANTES, __version__
from ..analisis import estimar_zeta_desde_csv
from ..modelo import ErrorDeParametros
from .pestana_2gdl import PestanaDosGDL
from .pestana_forzada import PestanaForzada
from .pestana_libre import PestanaLibre

INSTRUCCIONES = """\
SIMULADOR DE VIBRACIONES MECÁNICAS — INSTRUCCIONES DE USO

1. Elija la pestaña del módulo:
   · 1 · Vibración libre: sistema masa-resorte-amortiguador sin fuerza externa.
   · 2 · Vibración forzada: fuerza armónica, desbalance rotatorio, base ondulada
     (carretera) o reductor de velocidad.
   · 3 · Dos grados de libertad: frecuencias naturales, modos y respuesta de dos masas.

2. Escriba los parámetros en el panel izquierdo (unidades del SI; puede usar
   coma o punto decimal) y presione «Simular» (o Enter dentro de un campo).
   Si un dato no es válido aparece un mensaje que indica cuál.

3. En los módulos 1 y 2 el amortiguamiento se puede dar como c o como ζ con los
   botones de opción; al alternar, el valor se convierte automáticamente.

4. En el módulo 2 el deslizador fija r = ω/ωn. Para la base ondulada puede marcar
   «Definir ω con V y λ» y escribir la velocidad (km/h) y la longitud de onda.
   Si r queda entre 0,8 y 1,2 aparece una advertencia de resonancia.

5. «Superponer con simulaciones anteriores» conserva las curvas previas para
   comparar. «Limpiar» borra gráficas, resultados y el historial.

6. «Exportar» guarda un CSV (tiempo, desplazamiento, velocidad, energía) y la
   gráfica en PNG con el mismo nombre. También está en el menú Archivo.

7. Herramientas > Estimar ζ desde un CSV calcula el amortiguamiento por el
   método del decremento logarítmico a partir de un registro x(t).

Las gráficas tienen barra de herramientas (zoom, desplazamiento, guardar).
"""


class VentanaPrincipal(tk.Tk):
    """Ventana de la aplicación. Ejecutar con ``VentanaPrincipal().mainloop()``."""

    def __init__(self):
        super().__init__()
        self.title("Simulador de vibraciones mecánicas")
        self.geometry("1380x860")
        self.minsize(1100, 680)
        self._configurar_estilo()

        self._estado = tk.StringVar(value="Listo.")
        ttk.Label(self, textvariable=self._estado, relief="sunken",
                  anchor="w", padding=(6, 2)).pack(side="bottom", fill="x")

        self._crear_menu()
        self.cuaderno = ttk.Notebook(self)
        self.cuaderno.pack(fill="both", expand=True, padx=4, pady=4)
        self.pestanas = [PestanaLibre(self.cuaderno, self),
                         PestanaForzada(self.cuaderno, self),
                         PestanaDosGDL(self.cuaderno, self)]
        for pestana in self.pestanas:
            self.cuaderno.add(pestana, text=pestana.titulo)

        self.protocol("WM_DELETE_WINDOW", self.salir)
        # Con los valores por defecto cada módulo muestra una simulación al abrir.
        self.after(150, self._simulacion_inicial)

    # ------------------------------------------------------------------
    def _configurar_estilo(self):
        estilo = ttk.Style(self)
        if sys.platform.startswith("linux") and "clam" in estilo.theme_names():
            estilo.theme_use("clam")

    def _crear_menu(self):
        barra = tk.Menu(self)

        archivo = tk.Menu(barra, tearoff=False)
        archivo.add_command(label="Guardar resultados (CSV)…",
                            command=lambda: self.pestana_actual().guardar_csv())
        archivo.add_command(label="Guardar gráficas (PNG)…",
                            command=lambda: self.pestana_actual().guardar_png())
        archivo.add_separator()
        archivo.add_command(label="Salir", command=self.salir)
        barra.add_cascade(label="Archivo", menu=archivo)

        herramientas = tk.Menu(barra, tearoff=False)
        herramientas.add_command(label="Estimar ζ desde un CSV (decremento logarítmico)…",
                                 command=self.estimar_zeta)
        barra.add_cascade(label="Herramientas", menu=herramientas)

        ayuda = tk.Menu(barra, tearoff=False)
        ayuda.add_command(label="Instrucciones de uso", command=self.mostrar_instrucciones)
        ayuda.add_command(label="Acerca de", command=self.mostrar_acerca_de)
        barra.add_cascade(label="Ayuda", menu=ayuda)
        self.config(menu=barra)

    # ------------------------------------------------------------------
    def pestana_actual(self):
        return self.pestanas[self.cuaderno.index("current")]

    def estado(self, texto: str) -> None:
        """Escribe un mensaje en la barra de estado."""
        self._estado.set(texto)

    def _simulacion_inicial(self):
        for pestana in self.pestanas:
            pestana.simular(mostrar_errores=False)
        self.estado("Listo. Modifique los parámetros y presione «Simular».")

    def salir(self):
        self.destroy()

    # ------------------------------------------------------------------
    def estimar_zeta(self):
        ruta = filedialog.askopenfilename(
            parent=self, title="Seleccione un CSV con tiempo y desplazamiento",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")])
        if not ruta:
            return
        try:
            r = estimar_zeta_desde_csv(ruta)
        except ErrorDeParametros as error:
            messagebox.showerror("No se pudo estimar ζ", str(error), parent=self)
            return
        messagebox.showinfo(
            "Estimación de ζ",
            f"Picos usados: {r['n_ciclos'] + 1}  ({r['n_ciclos']} ciclos)\n"
            f"Decremento logarítmico  δ = {r['delta']:.4g}\n"
            f"Razón de amortiguamiento  ζ = {r['zeta']:.4g}\n"
            f"Periodo amortiguado  Td = {r['Td']:.4g} s\n"
            f"Frecuencia natural  ωn = {r['wn']:.4g} rad/s  (fn = {r['fn']:.4g} Hz)",
            parent=self)

    def mostrar_instrucciones(self):
        ventana = tk.Toplevel(self)
        ventana.title("Instrucciones de uso")
        texto = tk.Text(ventana, wrap="word", width=86, height=30, padx=10, pady=8)
        barra = ttk.Scrollbar(ventana, orient="vertical", command=texto.yview)
        texto.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        texto.pack(side="left", fill="both", expand=True)
        texto.insert("1.0", INSTRUCCIONES)
        texto.configure(state="disabled")

    def mostrar_acerca_de(self):
        messagebox.showinfo(
            "Acerca de",
            f"Simulador de vibraciones mecánicas  v{__version__}\n\n"
            "Programación para Ingenieros — Ingeniería Mecánica\n"
            "Universidad de Córdoba\n\n"
            "Integrantes:\n  " + "\n  ".join(INTEGRANTES), parent=self)
