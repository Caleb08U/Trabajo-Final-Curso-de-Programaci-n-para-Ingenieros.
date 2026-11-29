"""Análisis de datos experimentales: estimación de ζ por decremento logarítmico.

Dado el registro x(t) de una vibración libre subamortiguada, se detectan los
picos positivos con ``scipy.signal.find_peaks`` y se calcula

    δ = (1/N) · ln(x₁ / x_{N+1})        (promedio sobre N ciclos)
    ζ = δ / √(4π² + δ²)                 (guía, sección 1.3)

El archivo CSV puede ser el que exporta esta misma aplicación
(``tiempo_s, desplazamiento_m, ...``) o cualquier CSV cuyas dos primeras
columnas sean tiempo y desplazamiento.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .modelo import ErrorDeParametros, SistemaVibratorio


def estimar_zeta(t, x, prominencia_relativa: float = 0.05) -> dict:
    """Estima ζ, ωd, ωn y fn a partir de una vibración libre subamortiguada.

    Parámetros
    ----------
    t, x : array
        Tiempo (s) y desplazamiento. Se supone un muestreo razonablemente fino.
    prominencia_relativa : float
        Los picos deben sobresalir al menos esta fracción de max|x| (filtra ruido).

    Devuelve un diccionario con ``delta``, ``zeta``, ``n_ciclos``, ``Td`` (s),
    ``wd``, ``wn`` (rad/s), ``fn`` (Hz) y ``picos`` (índices en ``t``).
    Lanza ``ErrorDeParametros`` si los datos no permiten la estimación.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    if t.shape != x.shape or t.ndim != 1 or len(t) < 10:
        raise ErrorDeParametros("Se necesitan al menos 10 datos de tiempo y desplazamiento.")
    escala = float(np.max(np.abs(x)))
    if escala == 0.0:
        raise ErrorDeParametros("El desplazamiento es nulo en todos los datos.")

    picos, _ = find_peaks(x, prominence=prominencia_relativa * escala)
    picos = picos[x[picos] > 0.0]
    if len(picos) < 2:
        raise ErrorDeParametros(
            "No se encontraron al menos 2 picos positivos. Verifique que el registro sea una "
            "vibración libre subamortiguada con varias oscilaciones visibles.")

    n_ciclos = len(picos) - 1
    delta = math.log(x[picos[0]] / x[picos[-1]]) / n_ciclos
    if delta <= 0.0:
        raise ErrorDeParametros("Los picos no decrecen: no hay amortiguamiento que estimar.")
    zeta = SistemaVibratorio.zeta_desde_decremento(delta)
    Td = float(np.mean(np.diff(t[picos])))
    wd = 2.0 * math.pi / Td
    wn = wd / math.sqrt(1.0 - zeta ** 2)
    return {"delta": delta, "zeta": zeta, "n_ciclos": n_ciclos, "Td": Td,
            "wd": wd, "wn": wn, "fn": wn / (2.0 * math.pi), "picos": picos}


def leer_csv_tiempo_desplazamiento(ruta):
    """Lee un CSV y devuelve (t, x). Acepta separador coma, punto y coma o tabulador,
    con o sin encabezado. Si el encabezado trae ``tiempo_s`` y ``desplazamiento_m``
    usa esas columnas; si no, usa las dos primeras."""
    ruta = Path(ruta)
    try:
        texto = ruta.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise ErrorDeParametros(f"No se pudo leer el archivo: {error}") from None
    # Separador: ";" o tabulador si aparecen en la primera línea (Excel en español
    # usa ";" con decimales en coma); si no, coma.
    primera_linea = texto.splitlines()[0] if texto.strip() else ""
    delimitador = next((d for d in (";", "\t") if d in primera_linea), ",")
    filas = [f for f in csv.reader(texto.splitlines(), delimiter=delimitador) if f]
    if not filas:
        raise ErrorDeParametros("El archivo está vacío.")

    def a_numero(celda):
        celda = celda.strip()
        if delimitador != ",":
            celda = celda.replace(",", ".")
        return float(celda)

    columna_t, columna_x = 0, 1
    try:
        a_numero(filas[0][0])
        datos = filas
    except ValueError:                       # la primera fila es encabezado
        nombres = [c.strip().lower() for c in filas[0]]
        if "tiempo_s" in nombres and "desplazamiento_m" in nombres:
            columna_t = nombres.index("tiempo_s")
            columna_x = nombres.index("desplazamiento_m")
        datos = filas[1:]
    try:
        t = np.array([a_numero(f[columna_t]) for f in datos])
        x = np.array([a_numero(f[columna_x]) for f in datos])
    except (ValueError, IndexError):
        raise ErrorDeParametros(
            "El archivo debe tener columnas numéricas de tiempo y desplazamiento.") from None
    return t, x


def estimar_zeta_desde_csv(ruta) -> dict:
    """Lee el CSV y estima ζ (ver ``estimar_zeta``)."""
    t, x = leer_csv_tiempo_desplazamiento(ruta)
    return estimar_zeta(t, x)
