"""Modelo físico de los sistemas vibratorios.

Este módulo NO sabe nada de ventanas ni de gráficas: solo contiene la física.
Se puede usar desde la consola:

    >>> from vibraciones.modelo import SistemaVibratorio
    >>> s = SistemaVibratorio(m=10, k=4000, c=20, x0=0.05)
    >>> round(s.fn, 3), round(s.zeta, 3), s.tipo_amortiguamiento
    (3.183, 0.05, 'Subamortiguado')

Clases principales
------------------
``SistemaVibratorio``   masa-resorte-amortiguador de 1 grado de libertad (1 GDL).
``SistemaDosGDL``       dos masas en serie (modelo de la guía, sección 1.7).
``Excitacion`` y sus hijas: fuerza armónica, desbalance rotatorio,
                        movimiento de la base y reductor de velocidad.
``ErrorDeParametros``   se lanza cuando un dato es inválido (texto, m <= 0...).

Convención: todas las magnitudes están en unidades del SI
(kg, N/m, N·s/m, m, m/s, s, rad/s).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.linalg import eigh

# Tolerancia para decidir que ζ = 1 (amortiguamiento crítico).
TOL_CRITICO = 1e-6
# Rango de r = ω/ωn considerado "cerca de la resonancia" (guía, módulo 2).
RANGO_RESONANCIA = (0.8, 1.2)


# --------------------------------------------------------------------------
# Validación de datos
# --------------------------------------------------------------------------
class ErrorDeParametros(ValueError):
    """Dato de entrada inválido (texto, vacío, no finito o físicamente imposible)."""


def validar_numero(valor, nombre, *, positivo=False, no_negativo=False,
                   minimo=None, maximo=None) -> float:
    """Convierte ``valor`` a ``float`` y verifica que sea físicamente válido.

    Acepta coma o punto decimal ("0,5" o "0.5"). Si algo está mal lanza
    ``ErrorDeParametros`` con un mensaje claro para el usuario.

    Parámetros
    ----------
    valor : str | int | float
        Dato a convertir.
    nombre : str
        Nombre del dato, solo para el mensaje de error.
    positivo : bool
        Exige valor > 0 (por ejemplo, masa y rigidez).
    no_negativo : bool
        Exige valor >= 0 (por ejemplo, el amortiguamiento).
    minimo, maximo : float | None
        Cotas inclusivas opcionales.
    """
    if isinstance(valor, str):
        valor = valor.strip().replace(",", ".")
        if valor == "":
            raise ErrorDeParametros(f"El campo «{nombre}» está vacío.")
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        raise ErrorDeParametros(
            f"«{nombre}» debe ser un número (se recibió {valor!r}).") from None
    if not math.isfinite(numero):
        raise ErrorDeParametros(f"«{nombre}» debe ser un número finito.")
    if positivo and numero <= 0:
        raise ErrorDeParametros(
            f"«{nombre}» debe ser mayor que cero (se recibió {numero:g}).")
    if no_negativo and numero < 0:
        raise ErrorDeParametros(
            f"«{nombre}» no puede ser negativo (se recibió {numero:g}).")
    if minimo is not None and numero < minimo:
        raise ErrorDeParametros(
            f"«{nombre}» debe ser mayor o igual que {minimo:g} (se recibió {numero:g}).")
    if maximo is not None and numero > maximo:
        raise ErrorDeParametros(
            f"«{nombre}» debe ser menor o igual que {maximo:g} (se recibió {numero:g}).")
    return numero


# --------------------------------------------------------------------------
# Excitaciones (lado derecho F(t) de la ecuación de movimiento)
# --------------------------------------------------------------------------
class Excitacion:
    """Clase base: vibración libre (sin excitación).

    Toda excitación se reduce a una *fuerza equivalente* F(t) que se coloca
    en el lado derecho de  m x'' + c x' + k x = F(t).

    Las excitaciones armónicas además entregan un *fasor* F̂ tal que
    F(t) = Re{F̂ · e^{iωt}}; con él se obtiene la solución analítica
    estacionaria de forma general (ver ``Solucionador``).
    """

    nombre = "Vibración libre"
    clave = "libre"
    es_armonica = False
    omega = 0.0  # rad/s (solo tiene sentido en las armónicas)

    def fuerza(self, t, sistema):
        """Fuerza equivalente F(t) en N (escalar o arreglo)."""
        return np.zeros_like(np.asarray(t, dtype=float))

    def fasor(self, sistema) -> Optional[complex]:
        """Amplitud compleja F̂ (None si la excitación no es armónica)."""
        return None

    def senal_base(self, t):
        """Desplazamiento y(t) de la base (None si no hay movimiento de base)."""
        return None

    def paso_maximo(self) -> Optional[float]:
        """Paso máximo recomendado para el integrador (None = sin límite)."""
        return None

    def periodo_caracteristico(self) -> Optional[float]:
        """Escala de tiempo de la excitación (s), para elegir el paso de salida."""
        return None

    def descripcion(self) -> str:
        return self.nombre


class SinExcitacion(Excitacion):
    """Vibración libre: F(t) = 0."""


class FuerzaArmonica(Excitacion):
    """F(t) = F0 · cos(ωt)  (guía, sección 1.4)."""

    nombre = "Fuerza armónica"
    clave = "armonica"
    es_armonica = True

    def __init__(self, F0, omega):
        self.F0 = validar_numero(F0, "F₀ (amplitud de la fuerza)", no_negativo=True)
        self.omega = validar_numero(omega, "ω (frecuencia de excitación)", positivo=True)

    def fuerza(self, t, sistema):
        return self.F0 * np.cos(self.omega * np.asarray(t, dtype=float))

    def fasor(self, sistema):
        return complex(self.F0)

    def periodo_caracteristico(self):
        return 2.0 * math.pi / self.omega

    def descripcion(self):
        return f"{self.nombre}: F₀ = {self.F0:g} N, ω = {self.omega:.4g} rad/s"


class DesbalanceRotatorio(Excitacion):
    """F(t) = m0 · e · ω² · sin(ωt)  (guía, sección 1.5)."""

    nombre = "Desbalance rotatorio"
    clave = "desbalance"
    es_armonica = True

    def __init__(self, m0, e, omega):
        self.m0 = validar_numero(m0, "m₀ (masa desbalanceada)", no_negativo=True)
        self.e = validar_numero(e, "e (excentricidad)", no_negativo=True)
        self.omega = validar_numero(omega, "ω (velocidad de giro)", positivo=True)

    @property
    def amplitud_fuerza(self) -> float:
        """Amplitud de la fuerza centrífuga m0·e·ω² (N)."""
        return self.m0 * self.e * self.omega ** 2

    def fuerza(self, t, sistema):
        return self.amplitud_fuerza * np.sin(self.omega * np.asarray(t, dtype=float))

    def fasor(self, sistema):
        # sin(ωt) = Re{ -i · e^{iωt} }
        return -1j * self.amplitud_fuerza

    def periodo_caracteristico(self):
        return 2.0 * math.pi / self.omega

    def descripcion(self):
        return (f"{self.nombre}: m₀ = {self.m0:g} kg, e = {self.e:g} m, "
                f"ω = {self.omega:.4g} rad/s")


class MovimientoBase(Excitacion):
    """Base que se mueve como y(t) = Y · sin(ωt)  (carretera ondulada).

    La ecuación  m x'' + c(x' - y') + k(x - y) = 0  equivale a
    m x'' + c x' + k x = c y' + k y,  que es la fuerza equivalente usada aquí.
    La variable x es el desplazamiento ABSOLUTO de la masa.
    """

    nombre = "Movimiento de la base"
    clave = "base"
    es_armonica = True

    def __init__(self, Y, omega):
        self.Y = validar_numero(Y, "Y (amplitud de la base)", no_negativo=True)
        self.omega = validar_numero(omega, "ω (frecuencia de la base)", positivo=True)

    @classmethod
    def desde_velocidad(cls, Y, velocidad, longitud_onda):
        """Crea la excitación a partir de la velocidad V (m/s) y la longitud
        de onda λ (m) de la carretera:  ω = 2πV/λ  (guía, sección 1.5)."""
        V = validar_numero(velocidad, "V (velocidad del vehículo)", positivo=True)
        lam = validar_numero(longitud_onda, "λ (longitud de onda)", positivo=True)
        return cls(Y, 2.0 * math.pi * V / lam)

    def fuerza(self, t, sistema):
        t = np.asarray(t, dtype=float)
        w = self.omega
        return (sistema.k * self.Y * np.sin(w * t)
                + sistema.c * self.Y * w * np.cos(w * t))

    def fasor(self, sistema):
        # k·Y·sin(ωt) + c·Y·ω·cos(ωt) = Re{ Y(cω - i k) · e^{iωt} }
        return self.Y * (sistema.c * self.omega - 1j * sistema.k)

    def senal_base(self, t):
        return self.Y * np.sin(self.omega * np.asarray(t, dtype=float))

    def periodo_caracteristico(self):
        return 2.0 * math.pi / self.omega

    def descripcion(self):
        return f"{self.nombre}: Y = {self.Y:g} m, ω = {self.omega:.4g} rad/s"


class ResaltoVelocidad(Excitacion):
    """Reductor de velocidad: la base sube y baja una sola vez.

    Se modela como media onda seno:  y(t) = h · sin(πt/T)  para 0 <= t <= T,
    con T = L/V (tiempo que tarda el vehículo en cruzar el resalto de largo L
    a la velocidad V) y  y = 0  fuera de ese intervalo.
    """

    nombre = "Reductor de velocidad (resalto)"
    clave = "resalto"
    es_armonica = False

    def __init__(self, h, L, V):
        self.h = validar_numero(h, "h (altura del resalto)", positivo=True)
        self.L = validar_numero(L, "L (longitud del resalto)", positivo=True)
        self.V = validar_numero(V, "V (velocidad del vehículo)", positivo=True)

    @property
    def duracion(self) -> float:
        """Tiempo T = L/V que dura el paso por el resalto (s)."""
        return self.L / self.V

    def senal_base(self, t):
        t = np.asarray(t, dtype=float)
        T = self.duracion
        return np.where((t >= 0.0) & (t <= T), self.h * np.sin(math.pi * t / T), 0.0)

    def fuerza(self, t, sistema):
        t = np.asarray(t, dtype=float)
        T = self.duracion
        dentro = (t >= 0.0) & (t <= T)
        y = self.h * np.sin(math.pi * t / T)
        yp = self.h * (math.pi / T) * np.cos(math.pi * t / T)
        return np.where(dentro, sistema.k * y + sistema.c * yp, 0.0)

    def paso_maximo(self):
        # Evita que el integrador "salte" por encima del resalto.
        return self.duracion / 50.0

    def periodo_caracteristico(self):
        return self.duracion

    def descripcion(self):
        return (f"{self.nombre}: h = {self.h:g} m, L = {self.L:g} m, "
                f"V = {self.V * 3.6:.4g} km/h (T = {self.duracion:.3g} s)")


# --------------------------------------------------------------------------
# Sistema de 1 grado de libertad
# --------------------------------------------------------------------------
class SistemaVibratorio:
    """Sistema masa-resorte-amortiguador de 1 GDL.

        m x'' + c x' + k x = F(t)

    Parámetros
    ----------
    m : float
        Masa (kg), > 0.
    k : float
        Rigidez (N/m), > 0.
    c : float, opcional
        Amortiguamiento viscoso (N·s/m), >= 0.
    zeta : float, opcional
        Razón de amortiguamiento (adimensional), >= 0.
        Se debe dar **exactamente uno** de los dos: ``c`` o ``zeta``.
    x0, v0 : float
        Condiciones iniciales: desplazamiento (m) y velocidad (m/s).
    excitacion : Excitacion, opcional
        Por defecto vibración libre. Se puede cambiar después con
        ``sistema.excitacion = ...``.

    Lanza ``ErrorDeParametros`` si algún dato es inválido.
    """

    def __init__(self, m, k, c=None, zeta=None, x0=0.0, v0=0.0, excitacion=None):
        self.m = validar_numero(m, "m (masa)", positivo=True)
        self.k = validar_numero(k, "k (rigidez)", positivo=True)
        self.x0 = validar_numero(x0, "x₀ (desplazamiento inicial)")
        self.v0 = validar_numero(v0, "v₀ (velocidad inicial)")

        if c is not None and zeta is not None:
            raise ErrorDeParametros("Indique el amortiguamiento con c o con ζ, no con ambos.")
        if c is None and zeta is None:
            raise ErrorDeParametros("Falta el amortiguamiento: indique c o ζ.")
        if zeta is not None:
            z = validar_numero(zeta, "ζ (razón de amortiguamiento)", no_negativo=True)
            self.c = z * self.cc
        else:
            self.c = validar_numero(c, "c (amortiguamiento)", no_negativo=True)

        self.excitacion = excitacion if excitacion is not None else SinExcitacion()

    # ---- parámetros característicos (guía, sección 1.2) -------------------
    @property
    def wn(self) -> float:
        """Frecuencia natural ωn = √(k/m)  (rad/s)."""
        return math.sqrt(self.k / self.m)

    @property
    def fn(self) -> float:
        """Frecuencia natural fn = ωn/2π  (Hz)."""
        return self.wn / (2.0 * math.pi)

    @property
    def Tn(self) -> float:
        """Periodo natural Tn = 1/fn  (s)."""
        return 1.0 / self.fn

    @property
    def cc(self) -> float:
        """Amortiguamiento crítico cc = 2√(k m)  (N·s/m)."""
        return 2.0 * math.sqrt(self.k * self.m)

    @property
    def zeta(self) -> float:
        """Razón de amortiguamiento ζ = c/cc."""
        return self.c / self.cc

    @property
    def wd(self) -> Optional[float]:
        """Frecuencia amortiguada ωd = ωn√(1-ζ²) (rad/s); None si ζ >= 1."""
        if self.zeta < 1.0 - TOL_CRITICO:
            return self.wn * math.sqrt(1.0 - self.zeta ** 2)
        return None

    @property
    def tipo_amortiguamiento(self) -> str:
        """Clasificación automática según ζ (guía, sección 1.3)."""
        z = self.zeta
        if z == 0.0:
            return "Sin amortiguamiento (ζ = 0)"
        if z < 1.0 - TOL_CRITICO:
            return "Subamortiguado"
        if abs(z - 1.0) <= TOL_CRITICO:
            return "Críticamente amortiguado"
        return "Sobreamortiguado"

    def raices(self):
        """Raíces de r² + 2ζωn r + ωn² = 0 (pueden ser complejas)."""
        z, wn = self.zeta, self.wn
        disc = complex(z * z - 1.0)
        raiz = wn * np.sqrt(disc)
        return (-z * wn + raiz, -z * wn - raiz)

    def decremento_logaritmico(self) -> Optional[float]:
        """δ = 2πζ/√(1-ζ²) (solo si 0 < ζ < 1; si no, None)."""
        z = self.zeta
        if 0.0 < z < 1.0 - TOL_CRITICO:
            return 2.0 * math.pi * z / math.sqrt(1.0 - z * z)
        return None

    @staticmethod
    def zeta_desde_decremento(delta: float) -> float:
        """ζ = δ/√(4π² + δ²)  (estimación a partir de datos medidos)."""
        return delta / math.sqrt(4.0 * math.pi ** 2 + delta ** 2)

    # ---- ecuación de movimiento ------------------------------------------
    def fuerza(self, t):
        """Fuerza equivalente F(t) de la excitación actual."""
        return self.excitacion.fuerza(t, self)

    def ecuacion_estado(self, t, y):
        """Lado derecho de dy/dt = f(t, y) con y = [x, x'] (guía, sección 1.8)."""
        F = float(self.fuerza(t))
        return np.array([y[1], (F - self.c * y[1] - self.k * y[0]) / self.m])

    def aceleracion(self, t, x, v):
        """Aceleración x'' despejada de la ecuación de movimiento."""
        return (self.fuerza(t) - self.c * v - self.k * x) / self.m

    def energia(self, x, v):
        """Devuelve (Ec, Ep, E) con Ec = ½mv², Ep = ½kx², E = Ec + Ep  (J)."""
        Ec = 0.5 * self.m * np.asarray(v) ** 2
        Ep = 0.5 * self.k * np.asarray(x) ** 2
        return Ec, Ep, Ec + Ep

    def variante(self, **cambios) -> "SistemaVibratorio":
        """Copia del sistema cambiando algunos parámetros (m, k, c, zeta, x0, v0,
        excitacion). Útil para comparar diseños, p. ej. ``s.variante(k=15000)``."""
        parametros = dict(m=self.m, k=self.k, x0=self.x0, v0=self.v0,
                          excitacion=self.excitacion)
        if "zeta" in cambios:
            parametros["zeta"] = cambios.pop("zeta")
        else:
            parametros["c"] = cambios.pop("c", self.c)
        parametros.update(cambios)
        return SistemaVibratorio(**parametros)

    # ---- respuesta en frecuencia (guía, secciones 1.4 y 1.5) --------------
    def razon_frecuencias(self, omega: float) -> float:
        """r = ω/ωn."""
        return omega / self.wn

    @staticmethod
    def factor_amplificacion(r, zeta):
        """M = 1/√((1-r²)² + (2ζr)²). Devuelve inf en la resonancia sin amortiguar."""
        r = np.asarray(r, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / np.sqrt((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)

    @staticmethod
    def transmisibilidad(r, zeta):
        """TR = √(1+(2ζr)²) · M."""
        r = np.asarray(r, dtype=float)
        return np.sqrt(1.0 + (2.0 * zeta * r) ** 2) * SistemaVibratorio.factor_amplificacion(r, zeta)

    @staticmethod
    def fase(r, zeta):
        """ϕ = atan2(2ζr, 1-r²) en radianes, en el cuadrante correcto (0 <= ϕ <= π)."""
        r = np.asarray(r, dtype=float)
        return np.arctan2(2.0 * zeta * r, 1.0 - r ** 2)

    @staticmethod
    def factor_desbalance(r, zeta):
        """m·X/(m0·e) = r²·M para desbalance rotatorio."""
        r = np.asarray(r, dtype=float)
        return r ** 2 * SistemaVibratorio.factor_amplificacion(r, zeta)

    @staticmethod
    def r_pico(zeta: float) -> Optional[float]:
        """r donde M es máximo: √(1-2ζ²), válido si ζ < 1/√2; si no, None."""
        if zeta < 1.0 / math.sqrt(2.0):
            return math.sqrt(1.0 - 2.0 * zeta ** 2)
        return None

    @staticmethod
    def m_maximo(zeta: float) -> Optional[float]:
        """Mmax = 1/(2ζ√(1-ζ²)), válido si 0 < ζ < 1/√2; si no, None."""
        if 0.0 < zeta < 1.0 / math.sqrt(2.0):
            return 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta ** 2))
        return None

    def cerca_de_resonancia(self) -> bool:
        """True si la excitación es armónica y 0,8 < r < 1,2."""
        if not self.excitacion.es_armonica:
            return False
        r = self.razon_frecuencias(self.excitacion.omega)
        return RANGO_RESONANCIA[0] < r < RANGO_RESONANCIA[1]

    def amplitud_estacionaria(self) -> Optional[float]:
        """Amplitud X de la respuesta estacionaria (m).

        Devuelve None si la excitación no es armónica y ``inf`` en resonancia
        exacta sin amortiguamiento.
        """
        ex = self.excitacion
        if not ex.es_armonica:
            return None
        w = ex.omega
        denominador = abs(complex(self.k - self.m * w * w, self.c * w))
        if denominador < 1e-12 * self.k:
            return math.inf
        return abs(ex.fasor(self)) / denominador

    def velocidad_critica(self, longitud_onda: float) -> float:
        """Velocidad (m/s) que produce resonancia en una carretera de longitud
        de onda λ:  ω = 2πV/λ = ωn  ⇒  V = ωn·λ/2π."""
        lam = validar_numero(longitud_onda, "λ (longitud de onda)", positivo=True)
        return self.wn * lam / (2.0 * math.pi)

    def __repr__(self):
        return (f"SistemaVibratorio(m={self.m:g}, k={self.k:g}, c={self.c:g}, "
                f"x0={self.x0:g}, v0={self.v0:g}, excitacion={self.excitacion.clave!r})")


# --------------------------------------------------------------------------
# Sistema de 2 grados de libertad
# --------------------------------------------------------------------------
class SistemaDosGDL:
    """Dos masas en serie (guía, sección 1.7):

        soporte --(k1, c1)-- m1 --(k2, c2)-- m2

        M x'' + C x' + K x = 0   con

        M = [[m1, 0], [0, m2]]
        C = [[c1+c2, -c2], [-c2, c2]]
        K = [[k1+k2, -k2], [-k2, k2]]

    Atención: en este modelo m1 es la masa unida al soporte y m2 la que cuelga
    de m1. Para un cuarto de vehículo, m1 haría de rueda (k1 = neumático) y m2
    de carrocería (k2, c2 = suspensión).

    Solo se estudia vibración libre con condiciones iniciales x0 y v0 (m, m/s).
    """

    def __init__(self, m1, m2, k1, k2, c1=0.0, c2=0.0, x0=(0.0, 0.0), v0=(0.0, 0.0)):
        self.m1 = validar_numero(m1, "m₁", positivo=True)
        self.m2 = validar_numero(m2, "m₂", positivo=True)
        self.k1 = validar_numero(k1, "k₁", positivo=True)
        self.k2 = validar_numero(k2, "k₂", positivo=True)
        self.c1 = validar_numero(c1, "c₁", no_negativo=True)
        self.c2 = validar_numero(c2, "c₂", no_negativo=True)
        self.x0 = np.array([validar_numero(x0[0], "x₁(0)"), validar_numero(x0[1], "x₂(0)")])
        self.v0 = np.array([validar_numero(v0[0], "v₁(0)"), validar_numero(v0[1], "v₂(0)")])

        self.M = np.array([[self.m1, 0.0], [0.0, self.m2]])
        self.C = np.array([[self.c1 + self.c2, -self.c2], [-self.c2, self.c2]])
        self.K = np.array([[self.k1 + self.k2, -self.k2], [-self.k2, self.k2]])

        # Matriz de estado A (4x4) para y = [x1, x2, v1, v2]  (guía, sección 1.8)
        Minv = np.linalg.inv(self.M)
        self.A = np.block([[np.zeros((2, 2)), np.eye(2)],
                           [-Minv @ self.K, -Minv @ self.C]])

    @property
    def amortiguado(self) -> bool:
        return self.c1 > 0.0 or self.c2 > 0.0

    # ---- frecuencias y modos ----------------------------------------------
    def modos_masa_normalizados(self):
        """(ω, Φ) con Φᵀ M Φ = I. Resuelve (K - ω²M)Φ = 0 con scipy.linalg.eigh."""
        autovalores, vectores = eigh(self.K, self.M)
        omegas = np.sqrt(np.clip(autovalores, 0.0, None))
        return omegas, vectores

    def frecuencias_y_modos(self):
        """Devuelve (ω, Φ): frecuencias naturales ω1 < ω2 (rad/s) y modos Φ
        (columnas) escalados para que el mayor componente valga 1 en magnitud
        y el primero sea positivo. Modo 1: en fase; modo 2: en contrafase."""
        omegas, Phi = self.modos_masa_normalizados()
        Phi = Phi.copy()
        for j in range(Phi.shape[1]):
            col = Phi[:, j]
            col = col / np.max(np.abs(col))
            referencia = col[0] if abs(col[0]) > 1e-12 else col[1]
            if referencia < 0:
                col = -col
            Phi[:, j] = col
        return omegas, Phi

    def polos(self):
        """Valores propios de la matriz de estado (describen el sistema amortiguado)."""
        return np.linalg.eigvals(self.A)

    def con_modo(self, indice: int, amplitud: float) -> "SistemaDosGDL":
        """Copia del sistema con condiciones iniciales que excitan SOLO un modo:
        x(0) = amplitud · φ_indice y v(0) = 0. ``indice`` es 0 o 1.
        (Con amortiguamiento no proporcional el modo no se mantiene "puro".)"""
        if indice not in (0, 1):
            raise ErrorDeParametros("El modo debe ser 1 o 2.")
        _, Phi = self.frecuencias_y_modos()
        x0 = amplitud * Phi[:, indice]
        return SistemaDosGDL(self.m1, self.m2, self.k1, self.k2, self.c1, self.c2,
                             x0=x0, v0=(0.0, 0.0))

    # ---- ecuación de movimiento y energía ---------------------------------
    def ecuacion_estado(self, t, y):
        """dy/dt = A·y."""
        return self.A @ y

    def energia(self, X, V):
        """(Ec, Ep, E) para X, V de forma (2, N)."""
        X = np.asarray(X)
        V = np.asarray(V)
        Ec = 0.5 * np.sum(V * (self.M @ V), axis=0)
        Ep = 0.5 * np.sum(X * (self.K @ X), axis=0)
        return Ec, Ep, Ec + Ep

    def __repr__(self):
        return (f"SistemaDosGDL(m1={self.m1:g}, m2={self.m2:g}, k1={self.k1:g}, "
                f"k2={self.k2:g}, c1={self.c1:g}, c2={self.c2:g})")
