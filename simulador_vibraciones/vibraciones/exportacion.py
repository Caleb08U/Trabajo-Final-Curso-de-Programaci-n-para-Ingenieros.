"""Exportación de resultados a archivos CSV.

Formato 1 GDL:  tiempo_s, desplazamiento_m, velocidad_m_s, energia_J
Formato 2 GDL:  tiempo_s, x1_m, x2_m, v1_m_s, v2_m_s, energia_J

Los archivos usan coma como separador y punto decimal, y se pueden abrir en
Excel o leer con ``pandas.read_csv`` / ``numpy.loadtxt``.
"""

from __future__ import annotations

import csv
from pathlib import Path

ENCABEZADO_1GDL = ["tiempo_s", "desplazamiento_m", "velocidad_m_s", "energia_J"]
ENCABEZADO_2GDL = ["tiempo_s", "x1_m", "x2_m", "v1_m_s", "v2_m_s", "energia_J"]


def exportar_csv_1gdl(ruta, resultado) -> Path:
    """Guarda un ``Resultado`` de 1 GDL. Devuelve la ruta escrita."""
    ruta = Path(ruta)
    with ruta.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(ENCABEZADO_1GDL)
        for fila in zip(resultado.t, resultado.x, resultado.v, resultado.E):
            escritor.writerow([f"{valor:.10g}" for valor in fila])
    return ruta


def exportar_csv_2gdl(ruta, resultado) -> Path:
    """Guarda un ``Resultado2GDL``. Devuelve la ruta escrita."""
    ruta = Path(ruta)
    with ruta.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(ENCABEZADO_2GDL)
        for t, x1, x2, v1, v2, E in zip(resultado.t, resultado.x[0], resultado.x[1],
                                        resultado.v[0], resultado.v[1], resultado.E):
            escritor.writerow([f"{valor:.10g}" for valor in (t, x1, x2, v1, v2, E)])
    return ruta


def rutas_para_simulaciones(base, cantidad: int):
    """Nombres de archivo CSV para ``cantidad`` simulaciones.

    Una sola simulación  -> ``base.csv``
    Varias               -> ``base_sim1.csv``, ``base_sim2.csv``...
    """
    base = Path(base)
    if base.suffix.lower() == ".csv":
        base = base.with_suffix("")
    if cantidad == 1:
        return [Path(f"{base}.csv")]
    return [Path(f"{base}_sim{i}.csv") for i in range(1, cantidad + 1)]
