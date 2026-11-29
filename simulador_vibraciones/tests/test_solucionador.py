"""Pruebas del solucionador: numérica vs analítica, energía, RK4, resonancia, 2 GDL."""
import unittest

import numpy as np

from vibraciones.modelo import (DesbalanceRotatorio, ErrorDeParametros, FuerzaArmonica,
                                MovimientoBase, ResaltoVelocidad, SistemaDosGDL,
                                SistemaVibratorio)
from vibraciones.solucionador import METODOS, Solucionador, variacion_relativa_energia


class TestLibre(unittest.TestCase):
    def setUp(self):
        self.sol = Solucionador()

    def test_cuatro_casos_numerica_igual_analitica(self):
        for z in (0.0, 0.05, 1.0, 2.5):
            s = SistemaVibratorio(10, 4000, zeta=z, x0=0.05, v0=0.3)
            sim = self.sol.simular(s, 5.0, comparar_rk4=True)
            self.assertLess(sim.rmse_x, 1e-8, msg=f"zeta={z}")
            self.assertLess(sim.rmse_rk4, 1e-5, msg=f"zeta={z}")

    def test_condiciones_iniciales_analitica(self):
        for z in (0.0, 0.2, 1.0, 3.0):
            s = SistemaVibratorio(2, 300, zeta=z, x0=0.1, v0=-0.4)
            r = self.sol.resolver_analitica(s, np.linspace(0, 1, 11))
            self.assertAlmostEqual(r.x[0], 0.1)
            self.assertAlmostEqual(r.v[0], -0.4)

    def test_energia_se_conserva_sin_amortiguamiento(self):
        sim = self.sol.simular(SistemaVibratorio(10, 4000, c=0, x0=0.05), 10)
        self.assertLess(variacion_relativa_energia(sim.numerico.E), 1e-6)

    def test_energia_decrece_con_amortiguamiento(self):
        sim = self.sol.simular(SistemaVibratorio(10, 4000, zeta=0.1, x0=0.05), 5)
        self.assertTrue(np.all(np.diff(sim.numerico.E) <= 1e-9))

    def test_metodos(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1, x0=0.05)
        for nombre in METODOS:
            sim = self.sol.simular(s, 3, metodo=nombre)
            self.assertLess(sim.rmse_x, 1e-5, msg=nombre)
        with self.assertRaises(ErrorDeParametros):
            self.sol.simular(s, 3, metodo="inventado")

    def test_tiempo_invalido(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1)
        for t in (0, -1, "abc"):
            with self.assertRaises(ErrorDeParametros):
                self.sol.simular(s, t)

    def test_periodo_de_oscilacion(self):
        s = SistemaVibratorio(10, 4000, c=0, x0=0.05)
        t = np.linspace(0, s.Tn, 5)
        r = self.sol.resolver_analitica(s, t)
        self.assertAlmostEqual(r.x[-1], 0.05)


class TestForzada(unittest.TestCase):
    def setUp(self):
        self.sol = Solucionador()

    def test_excitaciones_armonicas(self):
        casos = (FuerzaArmonica(100, 10), DesbalanceRotatorio(0.5, 0.02, 25),
                 MovimientoBase(0.02, 15), FuerzaArmonica(100, 20))
        for ex in casos:
            s = SistemaVibratorio(10, 4000, zeta=0.1, x0=0.01, v0=0.1, excitacion=ex)
            sim = self.sol.simular(s, 10)
            self.assertLess(sim.rmse_x, 1e-8, msg=ex.clave)
            self.assertEqual(sim.analitico.x[0], sim.analitico.x[0])

    def test_amplitud_estacionaria_coincide_con_simulacion(self):
        for ex in (FuerzaArmonica(100, 10), DesbalanceRotatorio(0.5, 0.02, 25),
                   MovimientoBase(0.02, 15)):
            s = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=ex)
            sim = self.sol.simular(s, 10)
            cola = sim.numerico.x[len(sim.numerico.x) * 3 // 4:]
            self.assertAlmostEqual(np.max(np.abs(cola)), s.amplitud_estacionaria(), delta=1e-4 * 0.1 + 2e-4)

    def test_resonancia_exacta_formula_de_la_guia(self):
        s = SistemaVibratorio(10, 4000, c=0, excitacion=FuerzaArmonica(100, 20.0))
        sim = self.sol.simular(s, 3)
        t = sim.analitico.t
        esperado = 100 / (2 * 10 * 20) * t * np.sin(20 * t)
        np.testing.assert_allclose(sim.analitico.x, esperado, atol=1e-12)
        self.assertLess(sim.rmse_x, 1e-7)

    def test_resalto_sin_analitica_pero_con_rk4(self):
        s = SistemaVibratorio(300, 17000, zeta=0.3, excitacion=ResaltoVelocidad(0.1, 2.0, 20 / 3.6))
        sim = self.sol.simular(s, 4, metodo="RK4 propio")
        self.assertIsNone(sim.analitico)
        self.assertIsNone(sim.rmse_x)
        self.assertLess(sim.rmse_rk4, 5e-4)
        self.assertGreater(np.max(np.abs(sim.numerico.x)), 0.05)
        # tras el resalto el sistema vuelve al reposo
        self.assertLess(abs(sim.numerico.x[-1]), 1e-3)

    def test_resolucion_limitada_genera_advertencia(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=FuerzaArmonica(10, 18))
        sim = self.sol.simular(s, 300)            # ~955 ciclos => más de 50 000 puntos
        self.assertTrue(sim.advertencias)
        self.assertLessEqual(len(sim.numerico.t), Solucionador.PUNTOS_MAX)

    def test_simulacion_demasiado_larga_se_rechaza(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=FuerzaArmonica(10, 4000))
        with self.assertRaises(ErrorDeParametros):
            self.sol.simular(s, 3600)
        d = SistemaDosGDL(40, 300, 180000, 20000)
        with self.assertRaises(ErrorDeParametros):
            self.sol.simular_2gdl(d, 3600)


class TestDosGDL(unittest.TestCase):
    def setUp(self):
        self.sol = Solucionador()

    def test_sin_amortiguamiento(self):
        s = SistemaDosGDL(40, 300, 180000, 20000, 0, 0, x0=(0, 0.05))
        sim = self.sol.simular_2gdl(s, 3)
        self.assertLess(sim.rmse_x, 1e-8)
        self.assertLess(variacion_relativa_energia(sim.numerico.E), 1e-6)

    def test_con_amortiguamiento(self):
        s = SistemaDosGDL(40, 300, 180000, 20000, 100, 1500, x0=(0, 0.05), v0=(0.1, 0))
        sim = self.sol.simular_2gdl(s, 3)
        self.assertLess(sim.rmse_x, 1e-8)
        self.assertTrue(np.all(np.diff(sim.numerico.E) <= 1e-6))

    def test_un_solo_modo_oscila_a_su_frecuencia(self):
        base = SistemaDosGDL(40, 300, 180000, 20000)
        w, _ = base.frecuencias_y_modos()
        for j in (0, 1):
            s = base.con_modo(j, 0.01)
            t = np.linspace(0, 2 * np.pi / w[j], 9)
            r = self.sol.resolver_analitica_2gdl(s, t)
            np.testing.assert_allclose(r.x[:, -1], s.x0, atol=1e-10)   # vuelve tras un periodo
            # en cada instante x es paralelo al modo: x1·φ2 − x2·φ1 = 0 (modo puro)
            _, Phi = s.frecuencias_y_modos()
            cruz = r.x[0] * Phi[1, j] - r.x[1] * Phi[0, j]
            np.testing.assert_allclose(cruz, 0.0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
