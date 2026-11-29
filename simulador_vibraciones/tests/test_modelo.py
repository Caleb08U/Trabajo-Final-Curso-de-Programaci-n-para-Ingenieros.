"""Pruebas del modelo físico (sin interfaz)."""
import math
import unittest

import numpy as np

from vibraciones.modelo import (DesbalanceRotatorio, ErrorDeParametros, FuerzaArmonica,
                                MovimientoBase, ResaltoVelocidad, SistemaDosGDL,
                                SistemaVibratorio, validar_numero)


class TestValidacion(unittest.TestCase):
    def test_coma_decimal(self):
        self.assertEqual(validar_numero("0,5", "x"), 0.5)

    def test_errores(self):
        for valor in ("", "abc", "nan", "inf", None):
            with self.assertRaises(ErrorDeParametros, msg=repr(valor)):
                validar_numero(valor, "x")
        with self.assertRaises(ErrorDeParametros):
            validar_numero(0, "m", positivo=True)
        with self.assertRaises(ErrorDeParametros):
            validar_numero(-1, "c", no_negativo=True)
        with self.assertRaises(ErrorDeParametros):
            validar_numero(5, "t", maximo=3)

    def test_sistema_invalido(self):
        for kw in (dict(m=0, k=1, c=1), dict(m=1, k=-1, c=1), dict(m=1, k=1, c=-1),
                   dict(m=1, k=1), dict(m=1, k=1, c=1, zeta=0.1), dict(m="x", k=1, c=1)):
            with self.assertRaises(ErrorDeParametros, msg=str(kw)):
                SistemaVibratorio(**kw)

    def test_excitaciones_invalidas(self):
        with self.assertRaises(ErrorDeParametros):
            FuerzaArmonica(10, 0)
        with self.assertRaises(ErrorDeParametros):
            ResaltoVelocidad(0.1, 2, 0)
        with self.assertRaises(ErrorDeParametros):
            DesbalanceRotatorio(-1, 0.1, 5)


class TestSistema1GDL(unittest.TestCase):
    def setUp(self):
        self.s = SistemaVibratorio(10, 4000, c=20, x0=0.05)

    def test_parametros(self):
        self.assertAlmostEqual(self.s.wn, 20.0)
        self.assertAlmostEqual(self.s.fn, 20 / (2 * math.pi))
        self.assertAlmostEqual(self.s.cc, 400.0)
        self.assertAlmostEqual(self.s.zeta, 0.05)
        self.assertAlmostEqual(self.s.wd, 20 * math.sqrt(1 - 0.05 ** 2))

    def test_c_y_zeta_equivalentes(self):
        otro = SistemaVibratorio(10, 4000, zeta=0.05)
        self.assertAlmostEqual(otro.c, 20.0)

    def test_clasificacion(self):
        tipos = {0.0: "Sin amortiguamiento", 0.3: "Subamortiguado",
                 1.0: "Críticamente", 2.0: "Sobreamortiguado"}
        for z, texto in tipos.items():
            self.assertIn(texto, SistemaVibratorio(10, 4000, zeta=z).tipo_amortiguamiento)

    def test_decremento(self):
        d = self.s.decremento_logaritmico()
        self.assertAlmostEqual(SistemaVibratorio.zeta_desde_decremento(d), 0.05)
        self.assertIsNone(SistemaVibratorio(1, 1, zeta=1.5).decremento_logaritmico())

    def test_curvas_frecuencia(self):
        z = 0.1
        self.assertAlmostEqual(float(SistemaVibratorio.factor_amplificacion(0.0, z)), 1.0)
        pico = SistemaVibratorio.r_pico(z)
        self.assertAlmostEqual(float(SistemaVibratorio.factor_amplificacion(pico, z)),
                               SistemaVibratorio.m_maximo(z))
        self.assertTrue(math.isinf(float(SistemaVibratorio.factor_amplificacion(1.0, 0.0))))
        # en r = √2 la transmisibilidad vale 1 para cualquier ζ
        for zz in (0.05, 0.3, 0.8):
            self.assertAlmostEqual(float(SistemaVibratorio.transmisibilidad(math.sqrt(2), zz)), 1.0)
        # fase: 90° en r = 1 y cuadrante correcto para r > 1
        self.assertAlmostEqual(math.degrees(float(SistemaVibratorio.fase(1.0, z))), 90.0)
        self.assertGreater(math.degrees(float(SistemaVibratorio.fase(2.0, z))), 90.0)
        self.assertIsNone(SistemaVibratorio.r_pico(0.8))

    def test_resonancia_y_velocidad_critica(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=FuerzaArmonica(100, 18))
        self.assertTrue(s.cerca_de_resonancia())
        s.excitacion = FuerzaArmonica(100, 5)
        self.assertFalse(s.cerca_de_resonancia())
        self.assertAlmostEqual(self.s.velocidad_critica(5.0), 20 * 5 / (2 * math.pi))

    def test_amplitud_estacionaria(self):
        s = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=FuerzaArmonica(100, 10))
        r = 0.5
        esperado = 100 / 4000 * float(SistemaVibratorio.factor_amplificacion(r, 0.1))
        self.assertAlmostEqual(s.amplitud_estacionaria(), esperado)
        base = SistemaVibratorio(10, 4000, zeta=0.1, excitacion=MovimientoBase(0.02, 10))
        self.assertAlmostEqual(base.amplitud_estacionaria() / 0.02,
                               float(SistemaVibratorio.transmisibilidad(r, 0.1)))
        self.assertTrue(math.isinf(SistemaVibratorio(10, 4000, c=0,
                        excitacion=FuerzaArmonica(1, 20)).amplitud_estacionaria()))

    def test_variante(self):
        v = self.s.variante(k=9000)
        self.assertEqual(v.k, 9000)
        self.assertEqual(v.c, self.s.c)
        self.assertAlmostEqual(self.s.variante(zeta=0.5).zeta, 0.5)

    def test_resalto(self):
        ex = ResaltoVelocidad(0.1, 2.0, 10.0)           # T = 0.2 s
        self.assertAlmostEqual(ex.duracion, 0.2)
        self.assertAlmostEqual(float(ex.senal_base(0.1)), 0.1)
        self.assertEqual(float(ex.senal_base(0.5)), 0.0)
        self.assertEqual(float(ex.fuerza(0.5, self.s)), 0.0)


class TestSistema2GDL(unittest.TestCase):
    def test_frecuencias_formula_cerrada(self):
        m, k = 3.0, 500.0
        s = SistemaDosGDL(m, m, k, k)
        w, _ = s.frecuencias_y_modos()
        esperado = [math.sqrt((3 - math.sqrt(5)) * k / (2 * m)),
                    math.sqrt((3 + math.sqrt(5)) * k / (2 * m))]
        np.testing.assert_allclose(w, esperado, rtol=1e-12)

    def test_modos_ortogonales_y_normalizados(self):
        s = SistemaDosGDL(40, 300, 180000, 20000)
        w, Phi = s.frecuencias_y_modos()
        self.assertTrue(np.allclose(np.max(np.abs(Phi), axis=0), 1.0))
        self.assertGreater(Phi[0, 0] * Phi[1, 0], 0)        # modo 1 en fase
        self.assertLess(Phi[0, 1] * Phi[1, 1], 0)           # modo 2 en contrafase
        self.assertAlmostEqual(float(Phi[:, 0] @ s.M @ Phi[:, 1]), 0.0, places=8)
        # (K - ω²M)φ = 0
        for j in range(2):
            np.testing.assert_allclose((s.K - w[j] ** 2 * s.M) @ Phi[:, j], 0, atol=1e-6)

    def test_matrices(self):
        s = SistemaDosGDL(1, 2, 10, 20, 3, 4)
        np.testing.assert_array_equal(s.K, [[30, -20], [-20, 20]])
        np.testing.assert_array_equal(s.C, [[7, -4], [-4, 4]])

    def test_invalido(self):
        with self.assertRaises(ErrorDeParametros):
            SistemaDosGDL(0, 1, 1, 1)
        with self.assertRaises(ErrorDeParametros):
            SistemaDosGDL(1, 1, 1, 1, c1=-1)

    def test_con_modo(self):
        s = SistemaDosGDL(40, 300, 180000, 20000)
        _, Phi = s.frecuencias_y_modos()
        np.testing.assert_allclose(s.con_modo(1, 0.02).x0, 0.02 * Phi[:, 1])
        with self.assertRaises(ErrorDeParametros):
            s.con_modo(2, 0.1)


if __name__ == "__main__":
    unittest.main()
