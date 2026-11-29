"""Pruebas de exportación a CSV y de la estimación de ζ."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vibraciones import exportacion
from vibraciones.analisis import estimar_zeta, estimar_zeta_desde_csv
from vibraciones.modelo import ErrorDeParametros, SistemaDosGDL, SistemaVibratorio
from vibraciones.solucionador import Solucionador


class TestExportacion(unittest.TestCase):
    def test_csv_1gdl(self):
        sim = Solucionador().simular(SistemaVibratorio(10, 4000, c=20, x0=0.05), 2)
        with tempfile.TemporaryDirectory() as d:
            ruta = exportacion.exportar_csv_1gdl(Path(d) / "a.csv", sim.numerico)
            with ruta.open(newline="", encoding="utf-8") as f:
                filas = list(csv.reader(f))
            self.assertEqual(filas[0], exportacion.ENCABEZADO_1GDL)
            self.assertEqual(len(filas) - 1, len(sim.numerico.t))
            datos = np.loadtxt(ruta, delimiter=",", skiprows=1)
            np.testing.assert_allclose(datos[:, 1], sim.numerico.x, rtol=1e-8, atol=1e-12)

    def test_csv_2gdl(self):
        sim = Solucionador().simular_2gdl(SistemaDosGDL(40, 300, 180000, 20000, x0=(0, .05)), 1)
        with tempfile.TemporaryDirectory() as d:
            ruta = exportacion.exportar_csv_2gdl(Path(d) / "b.csv", sim.numerico)
            datos = np.loadtxt(ruta, delimiter=",", skiprows=1)
            self.assertEqual(datos.shape[1], 6)

    def test_nombres(self):
        self.assertEqual([p.name for p in exportacion.rutas_para_simulaciones("x/res.csv", 1)], ["res.csv"])
        self.assertEqual([p.name for p in exportacion.rutas_para_simulaciones("x/res", 2)],
                         ["res_sim1.csv", "res_sim2.csv"])


class TestEstimacionZeta(unittest.TestCase):
    def test_recupera_zeta(self):
        for z in (0.02, 0.05, 0.2):
            sim = Solucionador().simular(SistemaVibratorio(10, 4000, zeta=z, x0=0.05), 5)
            est = estimar_zeta(sim.numerico.t, sim.numerico.x)
            self.assertAlmostEqual(est["zeta"], z, delta=0.03 * z + 1e-3)
            self.assertAlmostEqual(est["wn"], 20.0, delta=0.2)

    def test_desde_csv_exportado(self):
        sim = Solucionador().simular(SistemaVibratorio(10, 4000, zeta=0.05, x0=0.05), 5)
        with tempfile.TemporaryDirectory() as d:
            ruta = exportacion.exportar_csv_1gdl(Path(d) / "a.csv", sim.numerico)
            self.assertAlmostEqual(estimar_zeta_desde_csv(ruta)["zeta"], 0.05, delta=0.003)

    def test_csv_punto_y_coma_y_sin_encabezado(self):
        with tempfile.TemporaryDirectory() as d:
            t = np.linspace(0, 5, 2000)
            x = 0.05 * np.exp(-1.0 * t) * np.cos(19.97 * t)
            ruta = Path(d) / "c.csv"
            ruta.write_text("\n".join(f"{a:.6f};{b:.8f}".replace(".", ",") for a, b in zip(t, x)),
                            encoding="utf-8")
            self.assertAlmostEqual(estimar_zeta_desde_csv(ruta)["zeta"], 0.05, delta=0.003)

    def test_errores(self):
        with self.assertRaises(ErrorDeParametros):
            estimar_zeta(np.arange(20.0), np.zeros(20))
        with self.assertRaises(ErrorDeParametros):          # sobreamortiguado: sin picos
            sim = Solucionador().simular(SistemaVibratorio(10, 4000, zeta=2, x0=0.05), 3)
            estimar_zeta(sim.numerico.t, sim.numerico.x)
        with self.assertRaises(ErrorDeParametros):
            estimar_zeta_desde_csv("no_existe.csv")


if __name__ == "__main__":
    unittest.main()
