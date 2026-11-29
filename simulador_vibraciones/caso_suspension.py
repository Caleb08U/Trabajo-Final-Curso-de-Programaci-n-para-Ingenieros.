"""Caso de estudio: suspensión de un cuarto de vehículo (modelo de 1 GDL).

Se usa el modelo y el solucionador SIN abrir la interfaz, lo que demuestra que
la capa de cálculo es independiente de la ventana. Genera en ``resultados/``:

    caso_resalto_<V>kmh.png       respuesta al reductor de velocidad a distintas V
    caso_carretera_critica.png    carretera ondulada a la velocidad crítica
    caso_transmisibilidad_V.png   X/Y en función de la velocidad (carretera ondulada)

y muestra en pantalla las tablas de resultados que van en el informe.

Ejecutar:   python caso_suspension.py

╔══════════════════════════════════════════════════════════════════════════╗
║  IMPORTANTE (grupo): los valores de ``DATOS`` y de ``ENTORNO`` son        ║
║  ILUSTRATIVOS, NO son de un vehículo real. Reemplácenlos por los datos    ║
║  del vehículo elegido y citen la fuente de cada uno en el informe.        ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vibraciones import graficas  # noqa: E402
from vibraciones.modelo import (MovimientoBase, ResaltoVelocidad,  # noqa: E402
                                SistemaVibratorio)
from vibraciones.solucionador import Solucionador  # noqa: E402

SALIDA = Path(__file__).parent / "resultados"
G = 9.81

# TODO (grupo): datos de UN cuarto del vehículo, con su fuente.
DATOS = {
    "vehiculo": "Vehículo de ejemplo (REEMPLAZAR)",
    "m": 300.0,        # kg  masa suspendida por rueda  (≈ masa del vehículo / 4)
    "k": 17000.0,      # N/m rigidez del resorte de la suspensión
    "c": 1400.0,       # N·s/m amortiguamiento del amortiguador
    "fuente": "TODO: citar catálogo, ficha técnica o referencia",
}
# TODO (grupo): geometría del obstáculo y de la carretera.
ENTORNO = {
    "h_resalto": 0.10,      # m   altura del reductor de velocidad
    "L_resalto": 2.0,       # m   longitud del reductor en el sentido de la marcha
    "velocidades_resalto": (10, 20, 30, 40),   # km/h
    "lambda_carretera": 5.0,   # m  longitud de onda de la carretera ondulada
    "Y_carretera": 0.02,       # m  amplitud de la ondulación
}


def respuesta_resalto(sistema, V_kmh, solucionador, t_final=4.0):
    """Simula el paso por el resalto a V km/h y devuelve (simulación, métricas)."""
    s = sistema.variante(excitacion=ResaltoVelocidad(
        ENTORNO["h_resalto"], ENTORNO["L_resalto"], V_kmh / 3.6))
    sim = solucionador.simular(s, t_final, etiqueta=f"Sim: {V_kmh:g} km/h")
    n = sim.numerico
    base = s.excitacion.senal_base(n.t)
    return sim, {
        "x_max": float(np.max(np.abs(n.x))),
        "a_max_g": float(np.max(np.abs(n.a))) / G,
        "recorrido_max": float(np.max(np.abs(n.x - base))),     # deformación del resorte
    }


def main():
    SALIDA.mkdir(exist_ok=True)
    sol = Solucionador()
    d = DATOS
    s0 = SistemaVibratorio(d["m"], d["k"], c=d["c"])

    print(f"CASO DE ESTUDIO: {d['vehiculo']}   (fuente: {d['fuente']})")
    print(f"  m = {d['m']:g} kg   k = {d['k']:g} N/m   c = {d['c']:g} N·s/m")
    print(f"  ωn = {s0.wn:.3f} rad/s   fn = {s0.fn:.3f} Hz   ζ = {s0.zeta:.3f}"
          f"   ({s0.tipo_amortiguamiento})")
    print(f"  Pico de M en r = {s0.r_pico(s0.zeta):.3f}, Mmax = {s0.m_maximo(s0.zeta):.3f}"
          if s0.r_pico(s0.zeta) else "  ζ ≥ 0,707: sin pico de resonancia")

    # ---- 1. Reductor de velocidad a distintas velocidades -----------------
    print("\n1) PASO POR EL REDUCTOR DE VELOCIDAD "
          f"(h = {ENTORNO['h_resalto']:g} m, L = {ENTORNO['L_resalto']:g} m)")
    print(f"  {'V (km/h)':>9} {'T (s)':>7} {'máx|x| (m)':>11} {'máx|a| (g)':>11} "
          f"{'recorrido (m)':>14}")
    for V in ENTORNO["velocidades_resalto"]:
        sim, m = respuesta_resalto(s0, V, sol)
        print(f"  {V:9g} {sim.sistema.excitacion.duracion:7.3f} {m['x_max']:11.4f} "
              f"{m['a_max_g']:11.3f} {m['recorrido_max']:14.4f}")
        fig = graficas.crear_figura()
        graficas.dibujar_forzada(fig, [sim])
        fig.savefig(SALIDA / f"caso_resalto_{V:g}kmh.png", dpi=150)

    # ---- 2. Comparación de diseños a una velocidad ------------------------
    V_cmp = ENTORNO["velocidades_resalto"][1]
    print(f"\n2) COMPARACIÓN DE DISEÑOS A {V_cmp:g} km/h")
    print(f"  {'Diseño':<28} {'ζ':>6} {'fn (Hz)':>8} {'máx|a| (g)':>11} {'recorrido (m)':>14}")
    disenos = {"Original": s0,
               "Resorte 30 % más blando": s0.variante(k=0.7 * s0.k),
               "Amortiguador 50 % mayor": s0.variante(c=1.5 * s0.c),
               "Ambos cambios": s0.variante(k=0.7 * s0.k, c=1.5 * s0.c)}
    for nombre, s in disenos.items():
        _, m = respuesta_resalto(s, V_cmp, sol)
        print(f"  {nombre:<28} {s.zeta:6.3f} {s.fn:8.3f} {m['a_max_g']:11.3f} "
              f"{m['recorrido_max']:14.4f}")

    # ---- 3. Carretera ondulada: resonancia ---------------------------------
    lam, Y = ENTORNO["lambda_carretera"], ENTORNO["Y_carretera"]
    V_crit = s0.velocidad_critica(lam)
    print(f"\n3) CARRETERA ONDULADA (λ = {lam:g} m, Y = {Y:g} m)")
    print(f"  Velocidad crítica de resonancia: {V_crit:.3f} m/s = {V_crit * 3.6:.2f} km/h")

    sc = s0.variante(excitacion=MovimientoBase.desde_velocidad(Y, V_crit, lam))
    sim = sol.simular(sc, 10.0, etiqueta="Sim: V crítica")
    print(f"  Amplitud estacionaria a V crítica: X = {sc.amplitud_estacionaria() * 1000:.1f} mm "
          f"(X/Y = {sc.amplitud_estacionaria() / Y:.2f})")
    fig = graficas.crear_figura()
    graficas.dibujar_forzada(fig, [sim])
    fig.savefig(SALIDA / "caso_carretera_critica.png", dpi=150)

    velocidades = np.linspace(5, 100, 400)                       # km/h
    omegas = 2 * math.pi * (velocidades / 3.6) / lam
    r = omegas / s0.wn
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for nombre, s in disenos.items():
        rr = omegas / s.wn
        ax.plot(velocidades, SistemaVibratorio.transmisibilidad(rr, s.zeta), label=nombre)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.axvline(V_crit * 3.6, color="gray", ls=":", lw=1)
    ax.set(xlabel="Velocidad V (km/h)", ylabel="X/Y = TR",
           title=f"Carretera ondulada (λ = {lam:g} m)", ylim=(0, 6))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(SALIDA / "caso_transmisibilidad_V.png", dpi=150)

    print(f"\nFiguras guardadas en: {SALIDA}")


if __name__ == "__main__":
    main()
