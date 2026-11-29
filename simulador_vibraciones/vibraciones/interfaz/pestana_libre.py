"""Módulo 1: vibración libre de un sistema de 1 grado de libertad."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .. import exportacion, graficas
from ..solucionador import METODOS, variacion_relativa_energia
from .pestana_base import BloqueSistema1GDL, PestanaBase
from .widgets import fmt


def _fmt_raices(r1, r2) -> str:
    """Formato de las raíces de la ecuación característica (reales o complejas)."""
    if abs(r1.imag) > 1e-12 * max(abs(r1), 1e-300):
        return f"r₁,₂ = {r1.real:.5g} ± {abs(r1.imag):.5g} i"
    return f"r₁ = {r1.real:.5g}   r₂ = {r2.real:.5g}"


class PestanaLibre(PestanaBase):
    """Entradas: m, k, c (o ζ), x₀, v₀, t. Salidas: ωn, fn, Tn, ζ, ωd, tipo de
    amortiguamiento; x(t), diagrama de fase, energía; RMSE numérica vs analítica."""

    titulo = "1 · Vibración libre (1 GDL)"
    nombre_archivo = "vibracion_libre"

    def _crear_panel(self, padre):
        self.bloque = BloqueSistema1GDL(
            padre, self.simular,
            dict(m=10, k=4000, c=20, x0=0.05, v0=0, t_final=5))

        marco = ttk.LabelFrame(padre, text="Método numérico", padding=6)
        marco.pack(fill="x", padx=6, pady=3)
        self.var_metodo = tk.StringVar(value="RK45 (solve_ivp)")
        ttk.Combobox(marco, textvariable=self.var_metodo, values=list(METODOS),
                     state="readonly").pack(fill="x")

    # ------------------------------------------------------------------
    def _calcular(self, numero):
        sistema, t_final = self.bloque.leer()
        etiqueta = f"Sim {numero}: ωn={sistema.wn:.3g}, ζ={sistema.zeta:.3g}"
        return self.solucionador.simular(sistema, t_final, metodo=self.var_metodo.get(),
                                         comparar_rk4=True, etiqueta=etiqueta)

    def _dibujar(self, simulaciones, mostrar_analitica):
        graficas.dibujar_libre(self.fig, simulaciones, mostrar_analitica)

    def _escribir_csv(self, ruta, sim):
        exportacion.exportar_csv_1gdl(ruta, sim.numerico)

    # ------------------------------------------------------------------
    def _texto(self, sim):
        s, n = sim.sistema, sim.numerico
        L = [("PARÁMETROS CARACTERÍSTICOS\n", "titulo"),
             (f"  ωn = {fmt(s.wn)} rad/s     fn = {fmt(s.fn)} Hz     Tn = {fmt(s.Tn)} s\n", None),
             (f"  c  = {fmt(s.c)} N·s/m     cc = {fmt(s.cc)} N·s/m     ζ = {fmt(s.zeta)}\n", None)]
        if s.wd is not None:
            L.append((f"  ωd = {fmt(s.wd)} rad/s  (frecuencia amortiguada)\n", None))
        else:
            L.append(("  ωd: no existe (ζ ≥ 1, el sistema no oscila)\n", None))
        L.append((f"  Tipo de amortiguamiento: {s.tipo_amortiguamiento}\n", "ok"))
        r1, r2 = s.raices()
        L.append((f"  Raíces: {_fmt_raices(r1, r2)}\n", None))
        delta = s.decremento_logaritmico()
        if delta is not None:
            L.append((f"  Decremento logarítmico: δ = {fmt(delta)}\n", None))

        L.append(("\nVERIFICACIÓN NUMÉRICA\n", "titulo"))
        L.append((f"  Método: {n.metodo}\n", None))
        escala = max(float(abs(n.x).max()), 1e-300)
        correcto = sim.rmse_x <= 1e-5 * escala
        L.append((f"  RMSE (numérica vs analítica) = {sim.rmse_x:.3e} m   "
                  f"{'✓ coinciden' if correcto else '⚠ revise tolerancias o paso'}\n",
                  "ok" if correcto else "alerta"))
        if sim.rmse_rk4 is not None:
            L.append((f"  RMSE (RK4 propio vs solve_ivp) = {sim.rmse_rk4:.3e} m\n", None))

        L.append(("\nENERGÍA\n", "titulo"))
        if n.E[0] == 0.0:
            L.append(("  Condiciones iniciales nulas: no hay vibración libre (E = 0).\n", "alerta"))
        elif s.c == 0.0:
            variacion = variacion_relativa_energia(n.E)
            ok = variacion < 1e-5
            L.append((f"  Sin amortiguamiento: máx|E − E₀|/E₀ = {variacion:.2e}  "
                      f"{'✓ la energía se conserva' if ok else '⚠ no se conserva: revise el paso'}\n",
                      "ok" if ok else "alerta"))
        else:
            disipada = 100.0 * (1.0 - n.E[-1] / n.E[0])
            L.append((f"  E(0) = {fmt(n.E[0])} J → E(t_final) = {fmt(n.E[-1])} J "
                      f"({disipada:.1f} % disipada por el amortiguador)\n", None))
        return L, ""
