"""Solución numérica y analítica de los sistemas vibratorios.

La clase ``Solucionador`` recibe un modelo (``SistemaVibratorio`` o
``SistemaDosGDL``) y entrega los resultados como objetos simples con arreglos
de NumPy. Tampoco depende de la interfaz.

Ejemplo en consola:

    >>> from vibraciones.modelo import SistemaVibratorio
    >>> from vibraciones.solucionador import Solucionador
    >>> sim = Solucionador().simular(SistemaVibratorio(10, 4000, c=20, x0=0.05), 5.0)
    >>> sim.rmse_x < 1e-8       # la numérica coincide con la analítica
    True
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp

from .modelo import (ErrorDeParametros, SistemaDosGDL, SistemaVibratorio,
                     TOL_CRITICO, validar_numero)

# Nombre que ve el usuario  ->  nombre interno del método.
METODOS = {
    "RK45 (solve_ivp)": "RK45",
    "RK23 (solve_ivp)": "RK23",
    "LSODA (solve_ivp)": "LSODA",
    "RK4 propio": "RK4",
}


class ErrorNumerico(RuntimeError):
    """El integrador no pudo resolver el problema."""


# --------------------------------------------------------------------------
# Contenedores de resultados
# --------------------------------------------------------------------------
@dataclass
class Resultado:
    """Historia temporal de un sistema de 1 GDL (todos los arreglos tienen N puntos)."""
    t: np.ndarray            # tiempo (s)
    x: np.ndarray            # desplazamiento (m)
    v: np.ndarray            # velocidad (m/s)
    a: np.ndarray            # aceleración (m/s²)
    Ec: np.ndarray           # energía cinética (J)
    Ep: np.ndarray           # energía potencial (J)
    E: np.ndarray            # energía total (J)
    metodo: str
    x_particular: Optional[np.ndarray] = None  # parte estacionaria (solo analítica, forzada)


@dataclass
class Simulacion:
    """Paquete completo de una simulación de 1 GDL."""
    etiqueta: str
    sistema: SistemaVibratorio
    t_final: float
    metodo: str
    numerico: Resultado
    analitico: Optional[Resultado]     # None si no existe solución analítica (resalto)
    rmse_x: Optional[float]            # RMSE entre numérica y analítica (m)
    rmse_rk4: Optional[float]          # RMSE entre RK4 propio y solve_ivp (m)
    advertencias: list


@dataclass
class Resultado2GDL:
    """Historia temporal de un sistema de 2 GDL. x, v tienen forma (2, N)."""
    t: np.ndarray
    x: np.ndarray
    v: np.ndarray
    Ec: np.ndarray
    Ep: np.ndarray
    E: np.ndarray
    metodo: str


@dataclass
class Simulacion2GDL:
    """Paquete completo de una simulación de 2 GDL."""
    etiqueta: str
    sistema: SistemaDosGDL
    t_final: float
    numerico: Resultado2GDL
    analitico: Optional[Resultado2GDL]
    rmse_x: Optional[float]
    advertencias: list


def variacion_relativa_energia(E: np.ndarray) -> float:
    """max|E - E(0)| / E(0). Devuelve 0 si E(0) = 0. Sirve para comprobar que
    en un sistema sin amortiguamiento ni fuerza la energía se conserva."""
    E0 = float(E[0])
    if E0 == 0.0:
        return 0.0
    return float(np.max(np.abs(E - E0)) / abs(E0))


# --------------------------------------------------------------------------
# Solucionador
# --------------------------------------------------------------------------
class Solucionador:
    """Resuelve las ecuaciones de movimiento de forma numérica y analítica.

    Parámetros
    ----------
    rtol, atol : float
        Tolerancias relativa y absoluta de ``solve_ivp``.
    """

    PUNTOS_POR_PERIODO = 100   # puntos de salida por periodo del fenómeno más rápido
    PUNTOS_MIN = 500
    PUNTOS_MAX = 50_000
    MAX_CICLOS = 1500          # límite de carga: ~5 ms por ciclo => unos 8 s como máximo

    def __init__(self, rtol: float = 1e-9, atol: float = 1e-12):
        self.rtol = rtol
        self.atol = atol

    # ======================================================================
    # Utilidades
    # ======================================================================
    @staticmethod
    def rmse(a, b) -> float:
        """Raíz del error cuadrático medio: √( (1/N) Σ (a_i - b_i)² )."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _verificar_carga(self, sistema, t_final: float) -> None:
        """Evita simulaciones que congelarían la aplicación (millones de ciclos)."""
        periodo = self._periodo_minimo(sistema)
        ciclos = t_final / periodo
        if ciclos > self.MAX_CICLOS:
            raise ErrorDeParametros(
                f"La simulación abarca unos {ciclos:.0f} ciclos del fenómeno más rápido "
                f"(periodo {periodo:.3g} s) y tardaría demasiado. Reduzca el tiempo de "
                f"simulación a {self.MAX_CICLOS * periodo:.3g} s o menos, o use una "
                f"frecuencia de excitación más baja.")

    def _puntos_necesarios(self, periodo_minimo: float, t_final: float) -> int:
        dt = periodo_minimo / self.PUNTOS_POR_PERIODO
        return int(math.ceil(t_final / dt)) + 1

    def vector_tiempo(self, sistema, t_final: float) -> np.ndarray:
        """Malla uniforme de tiempo con ~100 puntos por cada periodo del
        fenómeno más rápido (natural, de la excitación o del resalto)."""
        necesarios = self._puntos_necesarios(self._periodo_minimo(sistema), t_final)
        puntos = int(min(max(necesarios, self.PUNTOS_MIN), self.PUNTOS_MAX))
        return np.linspace(0.0, t_final, puntos)

    @staticmethod
    def _periodo_minimo(sistema) -> float:
        if isinstance(sistema, SistemaDosGDL):
            omegas, _ = sistema.frecuencias_y_modos()
            return 2.0 * math.pi / float(np.max(omegas))
        periodos = [sistema.Tn]
        extra = sistema.excitacion.periodo_caracteristico()
        if extra:
            periodos.append(extra)
        return min(periodos)

    @staticmethod
    def _empaquetar(sistema, t, x, v, metodo, x_particular=None) -> Resultado:
        a = sistema.aceleracion(t, x, v)
        Ec, Ep, E = sistema.energia(x, v)
        return Resultado(t=t, x=x, v=v, a=a, Ec=Ec, Ep=Ep, E=E, metodo=metodo,
                         x_particular=x_particular)

    # ======================================================================
    # 1 GDL — numérica
    # ======================================================================
    def resolver_numerica(self, sistema: SistemaVibratorio, t: np.ndarray,
                          metodo: str = "RK45") -> Resultado:
        """Integra con ``scipy.integrate.solve_ivp`` (RK45, RK23 o LSODA).

        El vector de estado es y = [x, x'] (guía, sección 1.8) y los resultados
        se evalúan exactamente en los instantes ``t`` (argumento ``t_eval``).
        """
        opciones = {}
        paso = sistema.excitacion.paso_maximo()
        if paso:
            opciones["max_step"] = paso
        sol = solve_ivp(sistema.ecuacion_estado, (float(t[0]), float(t[-1])),
                        [sistema.x0, sistema.v0], method=metodo, t_eval=t,
                        rtol=self.rtol, atol=self.atol, **opciones)
        if not sol.success or sol.y.shape[1] != len(t):
            raise ErrorNumerico(f"El integrador {metodo} falló: {sol.message}")
        return self._empaquetar(sistema, t, sol.y[0], sol.y[1], f"{metodo} (solve_ivp)")

    def resolver_rk4(self, sistema: SistemaVibratorio, t: np.ndarray) -> Resultado:
        """Runge-Kutta de 4.º orden implementado a mano (guía, sección 1.8).

        Usa como paso h la separación de la malla ``t`` (que debe ser uniforme).
        """
        f = sistema.ecuacion_estado
        y = np.empty((2, len(t)))
        y[:, 0] = (sistema.x0, sistema.v0)
        for i in range(len(t) - 1):
            h = t[i + 1] - t[i]
            ti, yi = t[i], y[:, i]
            k1 = f(ti, yi)
            k2 = f(ti + h / 2.0, yi + h / 2.0 * k1)
            k3 = f(ti + h / 2.0, yi + h / 2.0 * k2)
            k4 = f(ti + h, yi + h * k3)
            y[:, i + 1] = yi + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self._empaquetar(sistema, t, y[0], y[1], "RK4 propio")

    # ======================================================================
    # 1 GDL — analítica
    # ======================================================================
    @staticmethod
    def _libre_analitica(sistema: SistemaVibratorio, t, x0: float, v0: float):
        """Vibración libre con condiciones iniciales (x0, v0). Devuelve (x, v).

        Implementa los tres casos de la guía (sección 1.3); ζ = 0 es el caso
        subamortiguado con ωd = ωn.
        """
        wn, z = sistema.wn, sistema.zeta
        t = np.asarray(t, dtype=float)
        if z < 1.0 - TOL_CRITICO:                                   # subamortiguado
            wd = wn * math.sqrt(1.0 - z * z)
            A = x0
            B = (v0 + z * wn * x0) / wd
            env = np.exp(-z * wn * t)
            c, s = np.cos(wd * t), np.sin(wd * t)
            x = env * (A * c + B * s)
            v = env * (-z * wn * (A * c + B * s) + wd * (-A * s + B * c))
        elif abs(z - 1.0) <= TOL_CRITICO:                           # crítico
            C1, C2 = x0, v0 + wn * x0
            env = np.exp(-wn * t)
            x = (C1 + C2 * t) * env
            v = (C2 - wn * (C1 + C2 * t)) * env
        else:                                                       # sobreamortiguado
            raiz = math.sqrt(z * z - 1.0)
            r2 = -wn * (z + raiz)
            r1 = wn * wn / r2          # r1·r2 = ωn²  (evita cancelación numérica)
            C1 = (v0 - r2 * x0) / (r1 - r2)
            C2 = (r1 * x0 - v0) / (r1 - r2)
            e1, e2 = np.exp(r1 * t), np.exp(r2 * t)
            x = C1 * e1 + C2 * e2
            v = C1 * r1 * e1 + C2 * r2 * e2
        return x, v

    def resolver_analitica(self, sistema: SistemaVibratorio, t: np.ndarray) -> Optional[Resultado]:
        """Solución analítica exacta. Devuelve None si no existe (resalto).

        Excitación armónica: x(t) = x_h(t) + x_p(t), con x_p la respuesta
        estacionaria  x_p = Re{ F̂ e^{iωt} / (k - mω² + icω) }  y x_h la
        vibración libre con las condiciones iniciales corregidas:
        x_h(0) = x0 - x_p(0),  x_h'(0) = v0 - x_p'(0).
        Este método vale para fuerza armónica, desbalance y movimiento de base.
        En resonancia exacta sin amortiguamiento se usa la solución particular
        x_p = Re{ F̂ t e^{iωt} / (2 i m ω) } (crece linealmente con t).
        """
        ex = sistema.excitacion
        t = np.asarray(t, dtype=float)
        if not ex.es_armonica:
            if ex.clave == "libre":
                x, v = self._libre_analitica(sistema, t, sistema.x0, sistema.v0)
                return self._empaquetar(sistema, t, x, v, "Analítica")
            return None

        w = ex.omega
        F = ex.fasor(sistema)
        m, k, c = sistema.m, sistema.k, sistema.c
        denominador = complex(k - m * w * w, c * w)
        e_iwt = np.exp(1j * w * t)
        if abs(denominador) < 1e-12 * k:     # resonancia exacta, ζ = 0
            xp = (F * t * e_iwt / (2j * m * w)).real
            vp = (F * e_iwt * (1.0 + 1j * w * t) / (2j * m * w)).real
            xp0 = 0.0
            vp0 = (F / (2j * m * w)).real
        else:
            G = F / denominador
            xp = (G * e_iwt).real
            vp = (1j * w * G * e_iwt).real
            xp0 = G.real
            vp0 = (1j * w * G).real
        xh, vh = self._libre_analitica(sistema, t, sistema.x0 - xp0, sistema.v0 - vp0)
        return self._empaquetar(sistema, t, xh + xp, vh + vp, "Analítica", x_particular=xp)

    # ======================================================================
    # 1 GDL — simulación completa
    # ======================================================================
    def simular(self, sistema: SistemaVibratorio, t_final, metodo: str = "RK45 (solve_ivp)",
                comparar_rk4: bool = False, etiqueta: str = "") -> Simulacion:
        """Resuelve el sistema y compara con la solución analítica.

        Parámetros
        ----------
        t_final : float
            Tiempo de simulación (s), > 0.
        metodo : str
            Una de las claves de ``METODOS``.
        comparar_rk4 : bool
            Si es True (y el método no es RK4), calcula además el RK4 propio y
            su RMSE contra ``solve_ivp``.
        """
        t_final = validar_numero(t_final, "Tiempo de simulación", positivo=True)
        if metodo not in METODOS:
            raise ErrorDeParametros(f"Método desconocido: {metodo!r}.")
        clave = METODOS[metodo]
        self._verificar_carga(sistema, t_final)
        advertencias = []

        necesarios = self._puntos_necesarios(self._periodo_minimo(sistema), t_final)
        if necesarios > self.PUNTOS_MAX:
            advertencias.append(
                f"Resolución limitada a {self.PUNTOS_MAX} puntos: el tiempo de simulación "
                "es muy largo respecto al periodo más rápido. Reduzca el tiempo si ve "
                "detalles poco suavizados.")
        t = self.vector_tiempo(sistema, t_final)

        rmse_rk4 = None
        if clave == "RK4":
            numerico = self.resolver_rk4(sistema, t)
            referencia = self.resolver_numerica(sistema, t, "RK45")
            rmse_rk4 = self.rmse(numerico.x, referencia.x)
        else:
            numerico = self.resolver_numerica(sistema, t, clave)
            if comparar_rk4:
                rmse_rk4 = self.rmse(self.resolver_rk4(sistema, t).x, numerico.x)

        analitico = self.resolver_analitica(sistema, t)
        rmse_x = self.rmse(numerico.x, analitico.x) if analitico is not None else None
        return Simulacion(etiqueta=etiqueta, sistema=sistema, t_final=t_final, metodo=metodo,
                          numerico=numerico, analitico=analitico, rmse_x=rmse_x,
                          rmse_rk4=rmse_rk4, advertencias=advertencias)

    # ======================================================================
    # 2 GDL
    # ======================================================================
    def resolver_numerica_2gdl(self, sistema: SistemaDosGDL, t: np.ndarray) -> Resultado2GDL:
        """Integra y = [x1, x2, v1, v2] con solve_ivp (RK45)."""
        y0 = np.concatenate([sistema.x0, sistema.v0])
        sol = solve_ivp(sistema.ecuacion_estado, (float(t[0]), float(t[-1])), y0,
                        method="RK45", t_eval=t, rtol=self.rtol, atol=self.atol)
        if not sol.success or sol.y.shape[1] != len(t):
            raise ErrorNumerico(f"El integrador falló: {sol.message}")
        X, V = sol.y[:2], sol.y[2:]
        Ec, Ep, E = sistema.energia(X, V)
        return Resultado2GDL(t=t, x=X, v=V, Ec=Ec, Ep=Ep, E=E, metodo="RK45 (solve_ivp)")

    def resolver_analitica_2gdl(self, sistema: SistemaDosGDL, t: np.ndarray) -> Optional[Resultado2GDL]:
        """Solución analítica del 2 GDL.

        * Sin amortiguamiento: superposición modal  x(t) = Σ φ_i (q_i0 cos ω_i t
          + q'_i0/ω_i sin ω_i t), con φ normalizados por masa.
        * Con amortiguamiento: descomposición en valores propios de la matriz de
          estado, y(t) = V·exp(Λt)·V⁻¹·y(0).
        Devuelve None si la descomposición está mal condicionada.
        """
        t = np.asarray(t, dtype=float)
        if not sistema.amortiguado:
            w, Phi = sistema.modos_masa_normalizados()
            q0 = Phi.T @ sistema.M @ sistema.x0
            qd0 = Phi.T @ sistema.M @ sistema.v0
            wt = np.outer(w, t)
            q = q0[:, None] * np.cos(wt) + (qd0 / w)[:, None] * np.sin(wt)
            qd = -(q0 * w)[:, None] * np.sin(wt) + qd0[:, None] * np.cos(wt)
            X, V = Phi @ q, Phi @ qd
        else:
            lam, vec = np.linalg.eig(sistema.A)
            if np.linalg.cond(vec) > 1e10:
                return None
            y0 = np.concatenate([sistema.x0, sistema.v0])
            coef = np.linalg.solve(vec, y0)
            Y = ((vec * coef[None, :]) @ np.exp(np.outer(lam, t))).real
            X, V = Y[:2], Y[2:]
        Ec, Ep, E = sistema.energia(X, V)
        return Resultado2GDL(t=t, x=X, v=V, Ec=Ec, Ep=Ep, E=E, metodo="Analítica")

    def simular_2gdl(self, sistema: SistemaDosGDL, t_final, etiqueta: str = "") -> Simulacion2GDL:
        """Resuelve el 2 GDL (numérica + analítica) y calcula el RMSE."""
        t_final = validar_numero(t_final, "Tiempo de simulación", positivo=True)
        self._verificar_carga(sistema, t_final)
        advertencias = []
        if self._puntos_necesarios(self._periodo_minimo(sistema), t_final) > self.PUNTOS_MAX:
            advertencias.append(f"Resolución limitada a {self.PUNTOS_MAX} puntos.")
        t = self.vector_tiempo(sistema, t_final)
        numerico = self.resolver_numerica_2gdl(sistema, t)
        analitico = self.resolver_analitica_2gdl(sistema, t)
        rmse_x = self.rmse(numerico.x, analitico.x) if analitico is not None else None
        return Simulacion2GDL(etiqueta=etiqueta, sistema=sistema, t_final=t_final,
                              numerico=numerico, analitico=analitico, rmse_x=rmse_x,
                              advertencias=advertencias)
