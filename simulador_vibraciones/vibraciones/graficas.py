"""Gráficas de los tres módulos.

Todas las funciones reciben una ``Figure`` de Matplotlib y una lista de
simulaciones, y dibujan sobre ella. No dependen de Tkinter, así que se pueden
probar y usar en scripts (ver ``caso_suspension.py``).

    fig = crear_figura()
    dibujar_libre(fig, [simulacion])
    fig.savefig("grafica.png")

Para superponer simulaciones basta pasar varias en la lista: cada una se dibuja
con un color distinto.
"""

from __future__ import annotations

import math

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from .modelo import RANGO_RESONANCIA, SistemaVibratorio

_PALETA = matplotlib.colormaps["tab10"]
_GRISES = matplotlib.colormaps["Greys"]

# Valores de ζ de las curvas de referencia en las gráficas de respuesta en frecuencia.
ZETAS_REFERENCIA = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def color(i: int):
    """Color i-ésimo de la paleta (se repite cada 10)."""
    return _PALETA(i % 10)


def crear_figura() -> Figure:
    """Figura con diseño automático ("constrained") lista para incrustar o guardar."""
    return Figure(figsize=(9.0, 6.5), dpi=100, layout="constrained")


def _estilo(ax, titulo, xlabel, ylabel):
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)


def _leyenda(ax, **kwargs):
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=7, framealpha=0.85, **kwargs)


# ==========================================================================
# Módulo 1 — vibración libre
# ==========================================================================
def dibujar_libre(fig, simulaciones, mostrar_analitica=True):
    """x(t), diagrama de fase y energía. La solución analítica va en líneas
    discontinuas negras encima de la numérica."""
    fig.clear()
    gs = fig.add_gridspec(2, 2)
    ax_x = fig.add_subplot(gs[0, :])
    ax_f = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    unica = len(simulaciones) == 1
    etiqueta_ana = True

    for i, sim in enumerate(simulaciones):
        col = color(i)
        n = sim.numerico
        ax_x.plot(n.t, n.x, color=col, lw=1.6, label=f"{sim.etiqueta} · {n.metodo}")
        if mostrar_analitica and sim.analitico is not None:
            ax_x.plot(n.t, sim.analitico.x, "k--", lw=0.9,
                      label="Analítica" if etiqueta_ana else None)
            etiqueta_ana = False
        s = sim.sistema
        if unica and s.wd is not None and s.zeta > 0:      # envolvente exponencial
            A = math.hypot(s.x0, (s.v0 + s.zeta * s.wn * s.x0) / s.wd)
            env = A * np.exp(-s.zeta * s.wn * n.t)
            ax_x.plot(n.t, env, ":", color="gray", lw=1.0, label="Envolvente ±Ae^(-ζωₙt)")
            ax_x.plot(n.t, -env, ":", color="gray", lw=1.0)

        ax_f.plot(n.x, n.v, color=col, lw=1.3)
        ax_f.plot(n.x[0], n.v[0], "o", color=col, markersize=5, markeredgecolor="k")

        if unica:
            ax_e.plot(n.t, n.E, "k", lw=1.6, label="E total")
            ax_e.plot(n.t, n.Ec, color="tab:blue", lw=1.0, label="Cinética")
            ax_e.plot(n.t, n.Ep, color="tab:orange", lw=1.0, label="Potencial")
        else:
            ax_e.plot(n.t, n.E, color=col, lw=1.4, label=sim.etiqueta)

    _estilo(ax_x, "Desplazamiento x(t)", "t (s)", "x (m)")
    _estilo(ax_f, "Diagrama de fase", "x (m)", r"$\dot{x}$ (m/s)")
    _estilo(ax_e, "Energía", "t (s)", "E (J)")
    ax_x.axhline(0, color="k", lw=0.5)
    ax_e.set_ylim(bottom=0)
    _leyenda(ax_x, loc="upper right")
    _leyenda(ax_e, loc="upper right")


# ==========================================================================
# Módulo 2 — vibración forzada
# ==========================================================================
def _r_operacion(sim):
    ex = sim.sistema.excitacion
    if ex.es_armonica:
        return sim.sistema.razon_frecuencias(ex.omega)
    return None


def dibujar_forzada(fig, simulaciones, mostrar_analitica=True):
    """Respuesta en el tiempo + curvas M, TR y ϕ contra r con el punto de operación."""
    fig.clear()
    gs = fig.add_gridspec(2, 3)
    ax_t = fig.add_subplot(gs[0, :])
    ax_m = fig.add_subplot(gs[1, 0])
    ax_tr = fig.add_subplot(gs[1, 1])
    ax_p = fig.add_subplot(gs[1, 2])
    unica = len(simulaciones) == 1
    et_ana = et_est = True

    # ---- respuesta en el tiempo ------------------------------------------
    for i, sim in enumerate(simulaciones):
        col = color(i)
        n = sim.numerico
        ax_t.plot(n.t, n.x, color=col, lw=1.5, label=f"{sim.etiqueta} · {n.metodo}")
        if sim.analitico is not None:
            if mostrar_analitica:
                ax_t.plot(n.t, sim.analitico.x, "k--", lw=0.9,
                          label="Analítica" if et_ana else None)
                et_ana = False
            if sim.analitico.x_particular is not None:
                ax_t.plot(n.t, sim.analitico.x_particular, ":", color=col, lw=1.4,
                          label="Estacionaria (parte particular)" if et_est else None)
                et_est = False
        if unica:
            base = sim.sistema.excitacion.senal_base(n.t)
            if base is not None:
                ax_t.plot(n.t, base, color="gray", lw=1.0, label="Base y(t)")
    _estilo(ax_t, "Respuesta en el tiempo (transitoria + estacionaria)", "t (s)", "x (m)")
    ax_t.axhline(0, color="k", lw=0.5)
    _leyenda(ax_t, loc="upper right")

    # ---- curvas de frecuencia --------------------------------------------
    desbalance = simulaciones[-1].sistema.excitacion.clave == "desbalance"
    r_ops = [r for r in (_r_operacion(s) for s in simulaciones) if r is not None]
    r_max = min(10.0, max([3.0] + [1.15 * r for r in r_ops]))
    r = np.linspace(0.001, r_max, 900)
    SV = SistemaVibratorio

    f_amp = SV.factor_desbalance if desbalance else SV.factor_amplificacion
    f_tr = SV.transmisibilidad
    f_fase = lambda rr, z: np.degrees(SV.fase(rr, z))  # noqa: E731
    colores_ref = _GRISES(np.linspace(0.30, 0.80, len(ZETAS_REFERENCIA)))

    curvas = ((ax_m, f_amp), (ax_tr, f_tr), (ax_p, f_fase))
    for ax, f in curvas:
        for z, c_ref in zip(ZETAS_REFERENCIA, colores_ref):
            ax.plot(r, f(r, z), color=c_ref, lw=0.9, label=f"ζ = {z:g}")

    marcadores = {id(ax_m): [], id(ax_tr): []}
    for i, sim in enumerate(simulaciones):
        col = color(i)
        z = sim.sistema.zeta
        r_op = _r_operacion(sim)
        if z > 0:
            for ax, f in curvas:
                ax.plot(r, f(r, z), color=col, lw=1.8,
                        label=f"{sim.etiqueta.split(':')[0]} (ζ = {z:.3g})")
        if r_op is None:
            continue
        es_desb = sim.sistema.excitacion.clave == "desbalance"
        for ax, f in curvas:
            if ax is ax_m and es_desb != desbalance:
                continue
            y = float(f(r_op, z))
            if math.isfinite(y):
                ax.plot(r_op, y, "o", color=col, markersize=7, markeredgecolor="k", zorder=5)
                if ax in (ax_m, ax_tr):
                    marcadores[id(ax)].append(y)

    ymax = lambda ys: min(25.0, max([5.5] + [1.15 * y for y in ys]))  # noqa: E731
    _estilo(ax_m, "Amplificación " + (r"$mX/(m_0e)$" if desbalance else r"$M=X/X_{est}$"),
            r"$r=\omega/\omega_n$", "M")
    ax_m.axvspan(*RANGO_RESONANCIA, color="red", alpha=0.08)
    ax_m.set_xlim(0, r_max)
    ax_m.set_ylim(0, ymax(marcadores[id(ax_m)]))
    _leyenda(ax_m, loc="upper right")

    _estilo(ax_tr, "Transmisibilidad TR", r"$r=\omega/\omega_n$", "TR")
    ax_tr.axhline(1.0, color="k", ls="--", lw=0.8)
    ax_tr.axvspan(math.sqrt(2.0), max(r_max, 2.0), color="green", alpha=0.08)
    ax_tr.text(0.98, 0.55, "TR < 1\n(aislamiento)", transform=ax_tr.transAxes, ha="right",
               va="center", fontsize=7, color="darkgreen")
    ax_tr.set_xlim(0, r_max)
    ax_tr.set_ylim(0, ymax(marcadores[id(ax_tr)]))

    _estilo(ax_p, "Ángulo de fase ϕ", r"$r=\omega/\omega_n$", "ϕ (°)")
    ax_p.set_xlim(0, r_max)
    ax_p.set_ylim(0, 180)
    ax_p.set_yticks([0, 45, 90, 135, 180])


# ==========================================================================
# Módulo 3 — 2 grados de libertad
# ==========================================================================
def dibujar_2gdl(fig, simulaciones, mostrar_analitica=True):
    """x1(t), x2(t), modos de vibración, deformación x2-x1 y energía."""
    fig.clear()
    gs = fig.add_gridspec(2, 3)
    ax_x = fig.add_subplot(gs[0, :2])
    ax_modos = fig.add_subplot(gs[0, 2])
    ax_rel = fig.add_subplot(gs[1, :2])
    ax_e = fig.add_subplot(gs[1, 2])
    unica = len(simulaciones) == 1
    et_ana = True

    for i, sim in enumerate(simulaciones):
        n = sim.numerico
        if unica:
            c1, c2 = "tab:blue", "tab:orange"
            ax_x.plot(n.t, n.x[0], color=c1, lw=1.5, label=r"$x_1$ (m$_1$)")
            ax_x.plot(n.t, n.x[1], color=c2, lw=1.5, label=r"$x_2$ (m$_2$)")
            ax_e.plot(n.t, n.E, "k", lw=1.6, label="E total")
            ax_e.plot(n.t, n.Ec, color="tab:blue", lw=1.0, label="Cinética")
            ax_e.plot(n.t, n.Ep, color="tab:orange", lw=1.0, label="Potencial")
        else:
            col = color(i)
            ax_x.plot(n.t, n.x[0], color=col, lw=1.4, label=f"x₁ · {sim.etiqueta}")
            ax_x.plot(n.t, n.x[1], color=col, lw=1.4, ls="--", label=f"x₂ · {sim.etiqueta}")
            ax_e.plot(n.t, n.E, color=col, lw=1.4, label=sim.etiqueta)
        ax_rel.plot(n.t, n.x[1] - n.x[0], color=color(i), lw=1.4,
                    label=sim.etiqueta if not unica else None)
        if mostrar_analitica and sim.analitico is not None:
            ax_x.plot(n.t, sim.analitico.x[0], "k:", lw=0.9, label="Analítica" if et_ana else None)
            ax_x.plot(n.t, sim.analitico.x[1], "k:", lw=0.9)
            et_ana = False

    _estilo(ax_x, "Respuesta en el tiempo de ambas masas", "t (s)", "x (m)")
    ax_x.axhline(0, color="k", lw=0.5)
    _leyenda(ax_x, loc="upper right")
    _estilo(ax_rel, "Deformación del resorte 2  (x₂ − x₁)", "t (s)", "x₂ − x₁ (m)")
    ax_rel.axhline(0, color="k", lw=0.5)
    _leyenda(ax_rel, loc="upper right")
    _estilo(ax_e, "Energía", "t (s)", "E (J)")
    ax_e.set_ylim(bottom=0)
    _leyenda(ax_e, loc="upper right")

    # ---- modos de vibración (del último sistema simulado) ------------------
    sistema = simulaciones[-1].sistema
    omegas, Phi = sistema.frecuencias_y_modos()
    posiciones = np.array([0.0, 1.0, 2.0])
    for j, c_modo in enumerate(("tab:red", "tab:green")):
        forma = np.concatenate([[0.0], Phi[:, j]])
        ax_modos.plot(forma, posiciones, "-s", color=c_modo, lw=1.6, markersize=6,
                      label=f"Modo {j + 1}: {omegas[j]:.3g} rad/s ({omegas[j] / (2 * math.pi):.3g} Hz)")
    ax_modos.axvline(0.0, color="gray", lw=0.8)
    ax_modos.set_yticks(posiciones)
    ax_modos.set_yticklabels(["soporte", "m₁", "m₂"], fontsize=8)
    ax_modos.set_xlim(-1.3, 1.3)
    ax_modos.set_ylim(-1.15, 2.3)
    _estilo(ax_modos, "Modos de vibración", "amplitud relativa", "")
    ax_modos.legend(fontsize=7, loc="lower center", framealpha=0.9)
