"""Módulo 2: vibración forzada de un sistema de 1 grado de libertad."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

from .. import exportacion, graficas
from ..modelo import (DesbalanceRotatorio, ErrorDeParametros, FuerzaArmonica,
                      MovimientoBase, RANGO_RESONANCIA, ResaltoVelocidad)
from ..solucionador import METODOS
from .pestana_base import BloqueSistema1GDL, PestanaBase
from .widgets import CampoNumerico, fmt, habilitar

ARMONICA = "Fuerza armónica"
DESBALANCE = "Desbalance rotatorio"
BASE = "Base ondulada (carretera)"
RESALTO = "Reductor de velocidad"
TIPOS = (ARMONICA, DESBALANCE, BASE, RESALTO)
CORTO = {ARMONICA: "armónica", DESBALANCE: "desbalance", BASE: "base", RESALTO: "resalto"}
G = 9.81  # m/s²


class PestanaForzada(PestanaBase):
    """Excitación seleccionable: fuerza armónica, desbalance rotatorio, movimiento
    de la base (carretera ondulada) o reductor de velocidad.

    La frecuencia se elige con el deslizador de r = ω/ωn o, para la base,
    con la velocidad V y la longitud de onda λ de la carretera (ω = 2πV/λ).
    """

    titulo = "2 · Vibración forzada (1 GDL)"
    nombre_archivo = "vibracion_forzada"

    # ------------------------------------------------------------------
    # Construcción del panel
    # ------------------------------------------------------------------
    def _crear_panel(self, padre):
        self.bloque = BloqueSistema1GDL(
            padre, self.simular,
            dict(m=10, k=4000, c=40, x0=0, v0=0, t_final=10))

        marco = ttk.LabelFrame(padre, text="Excitación", padding=6)
        marco.pack(fill="x", padx=6, pady=3)
        marco.columnconfigure(1, weight=1)

        ttk.Label(marco, text="Tipo").grid(row=0, column=0, sticky="w", padx=(4, 6))
        self.var_tipo = tk.StringVar(value=ARMONICA)
        lista = ttk.Combobox(marco, textvariable=self.var_tipo, values=TIPOS, state="readonly")
        lista.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)
        lista.bind("<<ComboboxSelected>>", lambda _evento: self._actualizar_campos())

        ttk.Label(marco, text="Razón de frecuencias r = ω/ωn").grid(
            row=1, column=0, columnspan=3, sticky="w", padx=4, pady=(6, 0))
        self.var_r = tk.DoubleVar(value=0.5)
        self.deslizador = ttk.Scale(marco, from_=0.1, to=3.0, orient="horizontal",
                                    variable=self.var_r, command=self._actualizar_etiqueta_r)
        self.deslizador.grid(row=2, column=0, columnspan=3, sticky="ew", padx=4)
        self.etiqueta_r = ttk.Label(marco, text="", foreground="#1f4e79")
        self.etiqueta_r.grid(row=3, column=0, columnspan=3, sticky="w", padx=4)

        self.var_usar_vl = tk.BooleanVar(value=False)
        self.casilla_vl = ttk.Checkbutton(marco, text="Definir ω con V y λ (carretera)",
                                          variable=self.var_usar_vl,
                                          command=self._actualizar_campos)
        self.casilla_vl.grid(row=4, column=0, columnspan=3, sticky="w", padx=4, pady=(4, 0))

        enter = self.simular
        self.f_F0 = CampoNumerico(marco, 5, "F₀", "N", 100, "F₀ (amplitud de la fuerza)",
                                  enter, no_negativo=True)
        self.f_m0 = CampoNumerico(marco, 6, "m₀", "kg", 0.5, "m₀ (masa desbalanceada)",
                                  enter, no_negativo=True)
        self.f_e = CampoNumerico(marco, 7, "e", "m", 0.02, "e (excentricidad)",
                                 enter, no_negativo=True)
        self.f_Y = CampoNumerico(marco, 8, "Y", "m", 0.02, "Y (amplitud de la base)",
                                 enter, no_negativo=True)
        self.f_lam = CampoNumerico(marco, 9, "λ", "m", 5, "λ (longitud de onda de la carretera)",
                                   enter, positivo=True)
        self.f_V = CampoNumerico(marco, 10, "V", "km/h", 30, "V (velocidad del vehículo)",
                                 enter, positivo=True)
        self.f_h = CampoNumerico(marco, 11, "h", "m", 0.10, "h (altura del resalto)",
                                 enter, positivo=True)
        self.f_L = CampoNumerico(marco, 12, "L", "m", 2.0, "L (longitud del resalto)",
                                 enter, positivo=True)

        marco_metodo = ttk.LabelFrame(padre, text="Método numérico", padding=6)
        marco_metodo.pack(fill="x", padx=6, pady=3)
        self.var_metodo = tk.StringVar(value="RK45 (solve_ivp)")
        ttk.Combobox(marco_metodo, textvariable=self.var_metodo, values=list(METODOS),
                     state="readonly").pack(fill="x")

        # La etiqueta de r depende de m y k: se actualiza mientras se escribe.
        for campo in (self.bloque.m, self.bloque.k, self.f_V, self.f_lam):
            campo.var.trace_add("write", lambda *_args: self._actualizar_etiqueta_r())
        self._actualizar_campos()

    # ------------------------------------------------------------------
    # Estado de los campos según el tipo de excitación
    # ------------------------------------------------------------------
    def _actualizar_campos(self):
        tipo = self.var_tipo.get()
        base = tipo == BASE
        resalto = tipo == RESALTO
        usar_vl = base and self.var_usar_vl.get()

        self.f_F0.habilitar(tipo == ARMONICA)
        self.f_m0.habilitar(tipo == DESBALANCE)
        self.f_e.habilitar(tipo == DESBALANCE)
        self.f_Y.habilitar(base)
        habilitar(self.casilla_vl, base)
        self.f_lam.habilitar(base)
        self.f_V.habilitar(usar_vl or resalto)
        self.f_h.habilitar(resalto)
        self.f_L.habilitar(resalto)
        habilitar(self.deslizador, not (resalto or usar_vl))
        self._actualizar_etiqueta_r()

    def _omega_carretera(self) -> float:
        """ω = 2πV/λ con V en km/h y λ en m."""
        V = self.f_V.leer() / 3.6
        return 2.0 * math.pi * V / self.f_lam.leer()

    def _actualizar_etiqueta_r(self, *_args):
        if self.var_tipo.get() == RESALTO:
            self.etiqueta_r.configure(text="El resalto no es armónico: no usa r.")
            return
        try:
            wn = math.sqrt(self.bloque.k.leer() / self.bloque.m.leer())
            if self.var_tipo.get() == BASE and self.var_usar_vl.get():
                omega = self._omega_carretera()
                texto = f"V y λ  →  ω = {omega:.4g} rad/s,  r = {omega / wn:.3g}"
            else:
                r = round(self.var_r.get(), 2)
                omega = r * wn
                texto = f"r = {r:.2f}  →  ω = {omega:.4g} rad/s  ({omega / (2 * math.pi):.3g} Hz)"
        except (ErrorDeParametros, tk.TclError):
            texto = "r = ?   (revise m, k, V y λ)"
        self.etiqueta_r.configure(text=texto)

    # ------------------------------------------------------------------
    # Cálculo
    # ------------------------------------------------------------------
    def _omega(self, wn: float) -> float:
        if self.var_tipo.get() == BASE and self.var_usar_vl.get():
            return self._omega_carretera()
        return round(self.var_r.get(), 2) * wn

    def _crear_excitacion(self, tipo, wn):
        if tipo == ARMONICA:
            return FuerzaArmonica(self.f_F0.leer(), self._omega(wn))
        if tipo == DESBALANCE:
            return DesbalanceRotatorio(self.f_m0.leer(), self.f_e.leer(), self._omega(wn))
        if tipo == BASE:
            return MovimientoBase(self.f_Y.leer(), self._omega(wn))
        return ResaltoVelocidad(self.f_h.leer(), self.f_L.leer(), self.f_V.leer() / 3.6)

    def _calcular(self, numero):
        sistema, t_final = self.bloque.leer()
        tipo = self.var_tipo.get()
        sistema.excitacion = self._crear_excitacion(tipo, sistema.wn)
        etiqueta = f"Sim {numero}: {CORTO[tipo]}, ζ={sistema.zeta:.3g}"
        if sistema.excitacion.es_armonica:
            etiqueta += f", r={sistema.razon_frecuencias(sistema.excitacion.omega):.3g}"
        return self.solucionador.simular(sistema, t_final, metodo=self.var_metodo.get(),
                                         etiqueta=etiqueta)

    def _dibujar(self, simulaciones, mostrar_analitica):
        graficas.dibujar_forzada(self.fig, simulaciones, mostrar_analitica)

    def _escribir_csv(self, ruta, sim):
        exportacion.exportar_csv_1gdl(ruta, sim.numerico)

    # ------------------------------------------------------------------
    # Texto de resultados
    # ------------------------------------------------------------------
    def _texto(self, sim):
        s, n, ex = sim.sistema, sim.numerico, sim.sistema.excitacion
        z = s.zeta
        aviso = ""
        L = [("SISTEMA\n", "titulo"),
             (f"  ωn = {fmt(s.wn)} rad/s   fn = {fmt(s.fn)} Hz   ζ = {fmt(z)}   "
              f"({s.tipo_amortiguamiento})\n", None),
             ("\nEXCITACIÓN\n", "titulo"),
             (f"  {ex.descripcion()}\n", None)]

        if ex.es_armonica:
            r = s.razon_frecuencias(ex.omega)
            M = float(s.factor_amplificacion(r, z))
            fase = math.degrees(float(s.fase(r, z)))
            TR = float(s.transmisibilidad(r, z))
            L.append((f"  r = ω/ωn = {fmt(r)}      f = {fmt(ex.omega / (2 * math.pi))} Hz\n", None))
            L.append(("\nRESPUESTA ESTACIONARIA\n", "titulo"))
            L.append((f"  Amplitud X = {fmt(s.amplitud_estacionaria())} m\n", None))
            L.append((f"  M = X/X_est = {fmt(M)}      ϕ = {fase:.1f}°\n", None))
            if ex.clave == "desbalance":
                L.append((f"  m·X/(m₀·e) = r²·M = {fmt(r * r * M)}\n", None))
            if ex.clave == "base":
                L.append((f"  X/Y = TR = {fmt(TR)}\n", None))
                self._texto_velocidad_critica(L, s)
            else:
                L.append((f"  TR = F_T/F₀ = {fmt(TR)}\n", None))
            if r > math.sqrt(2.0):
                L.append(("  r > √2: TR < 1 → hay aislamiento de vibraciones.\n", "ok"))
            else:
                L.append(("  r < √2: TR ≥ 1 → NO hay aislamiento (se amplifica la transmisión).\n",
                          None))
            pico = s.r_pico(z)
            if z == 0.0:
                L.append(("  Sin amortiguamiento: M → ∞ en r = 1 (resonancia).\n", None))
            elif pico is not None:
                L.append((f"  Pico de la curva M: r = {fmt(pico)},  Mmax = {fmt(s.m_maximo(z))}\n",
                          None))
            else:
                L.append(("  ζ ≥ 0,707: la curva M no tiene pico de resonancia.\n", None))
            if s.cerca_de_resonancia():
                aviso = (f"⚠ ADVERTENCIA: el sistema opera cerca de la resonancia "
                         f"(r = {r:.2f}; zona crítica {RANGO_RESONANCIA[0]:g} < r < "
                         f"{RANGO_RESONANCIA[1]:g}). Se esperan amplitudes grandes.")
                L.append((f"  {aviso}\n", "alerta"))
        else:
            L.append((f"  Duración del paso por el resalto T = L/V = {fmt(ex.duracion)} s\n", None))
            if sim.t_final < 1.5 * ex.duracion:
                L.append(("  ⚠ El tiempo de simulación es muy corto: aumente t final.\n", "alerta"))

        L.append(("\nRESPUESTA TEMPORAL\n", "titulo"))
        a_max = float(abs(n.a).max())
        L.append((f"  Máx |x| = {fmt(float(abs(n.x).max()))} m      "
                  f"Máx |a| = {fmt(a_max)} m/s² ({fmt(a_max / G)} g)\n", None))

        L.append(("\nVERIFICACIÓN NUMÉRICA\n", "titulo"))
        L.append((f"  Método: {n.metodo}\n", None))
        if sim.rmse_x is not None:
            escala = max(float(abs(n.x).max()), 1e-300)
            correcto = sim.rmse_x <= 1e-5 * escala
            L.append((f"  RMSE (numérica vs analítica) = {sim.rmse_x:.3e} m   "
                      f"{'✓ coinciden' if correcto else '⚠ revise tolerancias o paso'}\n",
                      "ok" if correcto else "alerta"))
        else:
            L.append(("  Esta excitación no tiene solución analítica simple: "
                      "solo se muestra la numérica.\n", None))
        if sim.rmse_rk4 is not None:
            L.append((f"  RMSE (RK4 propio vs solve_ivp) = {sim.rmse_rk4:.3e} m\n", None))
        return L, aviso

    def _texto_velocidad_critica(self, L, sistema):
        """Agrega la velocidad crítica de resonancia para la λ escrita (si es válida)."""
        try:
            lam = self.f_lam.leer()
            Vc = sistema.velocidad_critica(lam)
        except ErrorDeParametros:
            return
        L.append((f"  Velocidad crítica (λ = {fmt(lam)} m): V = {fmt(Vc)} m/s = "
                  f"{fmt(Vc * 3.6)} km/h\n", None))
