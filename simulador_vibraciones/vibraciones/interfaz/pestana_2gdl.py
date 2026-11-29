"""Módulo 3: vibración libre de un sistema de 2 grados de libertad."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from .. import exportacion, graficas
from ..modelo import SistemaDosGDL
from ..solucionador import variacion_relativa_energia
from .pestana_base import PestanaBase
from .widgets import CampoNumerico, fmt

PERSONALIZADAS = "Personalizadas (x₀ y v₀)"
MODO_1 = "Excitar solo el modo 1"
MODO_2 = "Excitar solo el modo 2"
OPCIONES_CI = (PERSONALIZADAS, MODO_1, MODO_2)


class PestanaDosGDL(PestanaBase):
    """Dos masas en serie: soporte –(k₁,c₁)– m₁ –(k₂,c₂)– m₂.

    Entradas: m₁, m₂, k₁, k₂, c₁, c₂, condiciones iniciales y t.
    Salidas: frecuencias naturales y modos (scipy.linalg.eigh), respuesta de
    ambas masas, deformación del resorte 2 y energía.
    """

    titulo = "3 · Dos grados de libertad"
    nombre_archivo = "dos_grados_de_libertad"

    def _crear_panel(self, padre):
        enter = self.simular

        marco = ttk.LabelFrame(padre, text="Sistema (2 GDL)", padding=6)
        marco.pack(fill="x", padx=6, pady=(6, 3))
        marco.columnconfigure(1, weight=1)
        ttk.Label(marco, text="m₁ está unida al soporte (k₁, c₁);\nm₂ cuelga de m₁ (k₂, c₂).",
                  foreground="#555555").grid(row=0, column=0, columnspan=3, sticky="w", padx=4)
        self.m1 = CampoNumerico(marco, 1, "m₁", "kg", 40, "m₁", enter, positivo=True)
        self.m2 = CampoNumerico(marco, 2, "m₂", "kg", 300, "m₂", enter, positivo=True)
        self.k1 = CampoNumerico(marco, 3, "k₁", "N/m", 180000, "k₁", enter, positivo=True)
        self.k2 = CampoNumerico(marco, 4, "k₂", "N/m", 20000, "k₂", enter, positivo=True)
        self.c1 = CampoNumerico(marco, 5, "c₁", "N·s/m", 100, "c₁", enter, no_negativo=True)
        self.c2 = CampoNumerico(marco, 6, "c₂", "N·s/m", 1500, "c₂", enter, no_negativo=True)

        marco_ci = ttk.LabelFrame(padre, text="Condiciones iniciales", padding=6)
        marco_ci.pack(fill="x", padx=6, pady=3)
        marco_ci.columnconfigure(1, weight=1)
        self.var_ci = tk.StringVar(value=PERSONALIZADAS)
        lista = ttk.Combobox(marco_ci, textvariable=self.var_ci, values=OPCIONES_CI,
                             state="readonly")
        lista.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        lista.bind("<<ComboboxSelected>>", lambda _evento: self._actualizar_campos())
        self.x1_0 = CampoNumerico(marco_ci, 1, "x₁(0)", "m", 0, "x₁(0)", enter)
        self.x2_0 = CampoNumerico(marco_ci, 2, "x₂(0)", "m", 0.05, "x₂(0)", enter)
        self.v1_0 = CampoNumerico(marco_ci, 3, "v₁(0)", "m/s", 0, "v₁(0)", enter)
        self.v2_0 = CampoNumerico(marco_ci, 4, "v₂(0)", "m/s", 0, "v₂(0)", enter)
        self.amplitud = CampoNumerico(marco_ci, 5, "Amplitud", "m", 0.05,
                                      "Amplitud del modo", enter, positivo=True)

        marco_t = ttk.LabelFrame(padre, text="Simulación", padding=6)
        marco_t.pack(fill="x", padx=6, pady=3)
        marco_t.columnconfigure(1, weight=1)
        self.t_final = CampoNumerico(marco_t, 0, "t final", "s", 3, "Tiempo de simulación",
                                     enter, positivo=True, maximo=3600)
        self._actualizar_campos()

    def _actualizar_campos(self):
        personalizadas = self.var_ci.get() == PERSONALIZADAS
        for campo in (self.x1_0, self.x2_0, self.v1_0, self.v2_0):
            campo.habilitar(personalizadas)
        self.amplitud.habilitar(not personalizadas)

    # ------------------------------------------------------------------
    def _leer_sistema(self) -> SistemaDosGDL:
        parametros = dict(m1=self.m1.leer(), m2=self.m2.leer(), k1=self.k1.leer(),
                          k2=self.k2.leer(), c1=self.c1.leer(), c2=self.c2.leer())
        if self.var_ci.get() == PERSONALIZADAS:
            return SistemaDosGDL(**parametros,
                                 x0=(self.x1_0.leer(), self.x2_0.leer()),
                                 v0=(self.v1_0.leer(), self.v2_0.leer()))
        sistema = SistemaDosGDL(**parametros)
        indice = 0 if self.var_ci.get() == MODO_1 else 1
        return sistema.con_modo(indice, self.amplitud.leer())

    def _calcular(self, numero):
        sistema = self._leer_sistema()
        t_final = self.t_final.leer()
        omegas, _ = sistema.frecuencias_y_modos()
        etiqueta = f"Sim {numero}: ω₁={omegas[0]:.3g}, ω₂={omegas[1]:.3g}"
        return self.solucionador.simular_2gdl(sistema, t_final, etiqueta=etiqueta)

    def _dibujar(self, simulaciones, mostrar_analitica):
        graficas.dibujar_2gdl(self.fig, simulaciones, mostrar_analitica)

    def _escribir_csv(self, ruta, sim):
        exportacion.exportar_csv_2gdl(ruta, sim.numerico)

    # ------------------------------------------------------------------
    def _texto(self, sim):
        s, n = sim.sistema, sim.numerico
        omegas, Phi = s.frecuencias_y_modos()
        L = [("FRECUENCIAS NATURALES (sin amortiguamiento)\n", "titulo")]
        for j in range(2):
            relacion = "masas en fase" if Phi[0, j] * Phi[1, j] > 0 else "masas en contrafase"
            L.append((f"  Modo {j + 1}: ω = {fmt(omegas[j])} rad/s   f = "
                      f"{fmt(omegas[j] / (2 * math.pi))} Hz   "
                      f"φ = [{Phi[0, j]:.4f}, {Phi[1, j]:.4f}]ᵀ  ({relacion})\n", None))

        if s.amortiguado:
            L.append(("\nSISTEMA AMORTIGUADO (valores propios de la matriz de estado)\n", "titulo"))
            polos = s.polos()
            for lam in sorted(polos, key=lambda p: (abs(p.imag), p.real)):
                if lam.imag > 1e-9:
                    z = -lam.real / abs(lam)
                    L.append((f"  Par oscilatorio: fd = {fmt(lam.imag / (2 * math.pi))} Hz   "
                              f"ζ = {fmt(z)}\n", None))
                elif abs(lam.imag) <= 1e-9:
                    L.append((f"  Raíz real (sobreamortiguada): λ = {fmt(lam.real)} 1/s\n", None))

        L.append(("\nVERIFICACIÓN NUMÉRICA\n", "titulo"))
        if sim.rmse_x is not None:
            metodo = "superposición modal" if not s.amortiguado else "valores propios de la matriz de estado"
            escala = max(float(np.abs(n.x).max()), 1e-300)
            correcto = sim.rmse_x <= 1e-5 * escala
            L.append((f"  Analítica por {metodo}.\n", None))
            L.append((f"  RMSE (numérica vs analítica) = {sim.rmse_x:.3e} m   "
                      f"{'✓ coinciden' if correcto else '⚠ revise tolerancias o paso'}\n",
                      "ok" if correcto else "alerta"))
        else:
            L.append(("  No se pudo calcular la solución analítica (matriz mal condicionada).\n",
                      "alerta"))

        L.append(("\nENERGÍA\n", "titulo"))
        if n.E[0] == 0.0:
            L.append(("  Condiciones iniciales nulas: el sistema permanece en reposo.\n", "alerta"))
        elif not s.amortiguado:
            variacion = variacion_relativa_energia(n.E)
            ok = variacion < 1e-5
            L.append((f"  Sin amortiguamiento: máx|E − E₀|/E₀ = {variacion:.2e}  "
                      f"{'✓ la energía se conserva' if ok else '⚠ no se conserva'}\n",
                      "ok" if ok else "alerta"))
        else:
            disipada = 100.0 * (1.0 - n.E[-1] / n.E[0])
            L.append((f"  E(0) = {fmt(n.E[0])} J → E(t_final) = {fmt(n.E[-1])} J "
                      f"({disipada:.1f} % disipada)\n", None))
        return L, ""
