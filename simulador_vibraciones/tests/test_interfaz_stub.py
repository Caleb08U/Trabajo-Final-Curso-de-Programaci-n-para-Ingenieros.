"""Prueba de la lógica de la interfaz usando un Tkinter simulado (ver fake_tk.py).

Ejercita: creación de la ventana, simulación de los tres módulos, validación de
entradas, superposición, limpieza, exportación CSV/PNG, alternar c <-> ζ,
tipos de excitación y la herramienta de estimación de ζ.
"""
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from tests import fake_tk  # noqa: E402

ventana = None


def setUpModule():
    global ventana
    fake_tk.instalar()
    from vibraciones.interfaz.ventana_principal import VentanaPrincipal
    ventana = VentanaPrincipal()


def tearDownModule():
    fake_tk.desinstalar()


def errores():
    return [m for m in fake_tk.MENSAJES if m[0] == "error"]


class TestInterfaz(unittest.TestCase):
    def setUp(self):
        fake_tk.MENSAJES.clear()
        for p in ventana.pestanas:
            p.limpiar()
            p.var_superponer.set(False)

    def test_tres_pestanas(self):
        self.assertEqual(len(ventana.pestanas), 3)
        self.assertEqual(len(ventana.cuaderno.hijos), 3)

    def test_simulacion_inicial_de_cada_modulo(self):
        ventana._simulacion_inicial()
        for p in ventana.pestanas:
            self.assertEqual(len(p.historial), 1, msg=p.titulo)
            self.assertIn("RMSE", p.texto.contenido, msg=p.titulo)
        self.assertEqual(errores(), [])

    def test_modulo1_resultados(self):
        p = ventana.pestanas[0]
        p.simular()
        txt = p.texto.contenido
        for clave in ("ωn", "Subamortiguado", "δ =", "RMSE", "RK4 propio", "ENERG"):
            self.assertIn(clave, txt)
        self.assertEqual(errores(), [])

    def test_entradas_invalidas_muestran_mensaje_y_no_cierran(self):
        p = ventana.pestanas[0]
        for campo, valor in ((p.bloque.m, "abc"), (p.bloque.m, "0"), (p.bloque.k, "-5"),
                             (p.bloque.amort, "-1"), (p.bloque.t_final, ""), (p.bloque.x0, "x")):
            anterior = campo.var.get()
            campo.var.set(valor)
            fake_tk.MENSAJES.clear()
            p.simular()
            self.assertEqual(len(errores()), 1, msg=f"{campo.nombre}={valor!r}")
            self.assertEqual(p.historial, [])
            campo.var.set(anterior)

    def test_coma_decimal_en_campos(self):
        p = ventana.pestanas[0]
        p.bloque.x0.var.set("0,02")
        p.simular()
        self.assertEqual(errores(), [])
        p.bloque.x0.var.set("0.05")

    def test_superponer_y_limpiar(self):
        p = ventana.pestanas[0]
        p.var_superponer.set(True)
        for z in ("5", "30", "80"):
            p.bloque.amort.var.set(z)
            p.simular()
        self.assertEqual(len(p.historial), 3)
        self.assertEqual(errores(), [])
        p.var_superponer.set(False)
        p.simular()
        self.assertEqual(len(p.historial), 1)
        p.limpiar()
        self.assertEqual(p.historial, [])
        self.assertEqual(p.texto.contenido, "")
        p.bloque.amort.var.set("20")

    def test_alternar_c_zeta_convierte_valor(self):
        b = ventana.pestanas[0].bloque
        b.m.var.set("10"); b.k.var.set("4000"); b.amort.var.set("20")
        b.modo.set("zeta"); b._cambiar_modo()
        self.assertAlmostEqual(float(b.amort.var.get()), 0.05)
        b.modo.set("c"); b._cambiar_modo()
        self.assertAlmostEqual(float(b.amort.var.get()), 20.0)
        # con datos inválidos no falla: usa valores por defecto
        b.m.var.set("x")
        b.modo.set("zeta"); b._cambiar_modo()
        self.assertEqual(b.amort.var.get(), "0.1")
        b.m.var.set("10"); b.modo.set("c"); b._cambiar_modo(); b.amort.var.set("20")

    def test_zeta_como_entrada(self):
        p = ventana.pestanas[0]
        p.bloque.modo.set("zeta"); p.bloque.amort.var.set("1.0")
        p.simular()
        self.assertIn("Críticamente", p.texto.contenido)
        p.bloque.modo.set("c"); p.bloque.amort.var.set("20")

    def test_modulo2_todos_los_tipos(self):
        from vibraciones.interfaz import pestana_forzada as pf
        p = ventana.pestanas[1]
        for tipo in pf.TIPOS:
            p.var_tipo.set(tipo)
            p._actualizar_campos()
            p.simular()
            self.assertEqual(errores(), [], msg=tipo)
            self.assertEqual(len(p.historial), 1, msg=tipo)
        p.var_tipo.set(pf.ARMONICA); p._actualizar_campos()

    def test_modulo2_advertencia_de_resonancia(self):
        from vibraciones.interfaz import pestana_forzada as pf
        p = ventana.pestanas[1]
        p.var_tipo.set(pf.ARMONICA); p.var_r.set(0.9)
        p.simular()
        self.assertIn("resonancia", p.aviso.opciones["text"])
        p.var_r.set(2.0)
        p.simular()
        self.assertEqual(p.aviso.opciones["text"], "")
        self.assertIn("aislamiento", p.texto.contenido)
        p.var_r.set(0.5)

    def test_modulo2_base_con_velocidad_y_longitud_de_onda(self):
        from vibraciones.interfaz import pestana_forzada as pf
        p = ventana.pestanas[1]
        p.var_tipo.set(pf.BASE); p.var_usar_vl.set(True); p._actualizar_campos()
        p.simular()
        self.assertIn("Velocidad crítica", p.texto.contenido)
        p.f_V.var.set("0")
        p.simular()
        self.assertEqual(len(errores()), 1)
        p.f_V.var.set("30"); p.var_usar_vl.set(False); p.var_tipo.set(pf.ARMONICA)
        p._actualizar_campos()

    def test_modulo2_resalto_y_t_corto(self):
        from vibraciones.interfaz import pestana_forzada as pf
        p = ventana.pestanas[1]
        p.var_tipo.set(pf.RESALTO); p._actualizar_campos()
        p.bloque.t_final.var.set("0.1")
        p.simular()
        self.assertIn("muy corto", p.texto.contenido)
        p.bloque.t_final.var.set("10"); p.var_tipo.set(pf.ARMONICA); p._actualizar_campos()

    def test_modulo2_simulacion_demasiado_larga(self):
        p = ventana.pestanas[1]
        p.bloque.t_final.var.set("3000"); p.var_r.set(3.0)
        p.simular()
        self.assertEqual(len(errores()), 1)
        p.bloque.t_final.var.set("10"); p.var_r.set(0.5)

    def test_modulo3_modos_y_datos_invalidos(self):
        from vibraciones.interfaz import pestana_2gdl as p3
        p = ventana.pestanas[2]
        p.simular()
        self.assertIn("Modo 1", p.texto.contenido)
        self.assertIn("contrafase", p.texto.contenido)
        for opcion in (p3.MODO_1, p3.MODO_2):
            p.var_ci.set(opcion); p._actualizar_campos()
            p.simular()
            self.assertEqual(errores(), [], msg=opcion)
        p.var_ci.set(p3.PERSONALIZADAS); p._actualizar_campos()
        p.m1.var.set("-3")
        p.simular()
        self.assertEqual(len(errores()), 1)
        p.m1.var.set("40")

    def test_exportacion(self):
        with tempfile.TemporaryDirectory() as d:
            for i, p in enumerate(ventana.pestanas):
                p.limpiar()
                p.var_superponer.set(True)
                p.simular(); p.simular()
                fake_tk.RESPUESTAS["guardar"] = str(Path(d) / f"mod{i}.csv")
                fake_tk.MENSAJES.clear()
                p.exportar()
                nombres = sorted(f.name for f in Path(d).glob(f"mod{i}*"))
                self.assertEqual(nombres, [f"mod{i}.png", f"mod{i}_sim1.csv", f"mod{i}_sim2.csv"])
                self.assertEqual(errores(), [])
                p.var_superponer.set(False)
            ventana.pestanas[0].limpiar(); ventana.pestanas[0].simular()
            fake_tk.RESPUESTAS["guardar"] = str(Path(d) / "solo.csv")
            ventana.pestanas[0].guardar_csv()
            ventana.pestanas[0].guardar_png()
            self.assertTrue((Path(d) / "solo.csv").exists())

    def test_exportar_sin_resultados_avisa(self):
        p = ventana.pestanas[0]
        p.limpiar()
        p.exportar()
        self.assertEqual(fake_tk.MENSAJES[-1][0], "info")

    def test_estimar_zeta_desde_csv(self):
        p = ventana.pestanas[0]
        p.bloque.amort.var.set("20"); p.simular()
        with tempfile.TemporaryDirectory() as d:
            fake_tk.RESPUESTAS["guardar"] = str(Path(d) / "datos.csv")
            p.guardar_csv()
            fake_tk.RESPUESTAS["abrir"] = str(Path(d) / "datos.csv")
            fake_tk.MENSAJES.clear()
            ventana.estimar_zeta()
            self.assertEqual(fake_tk.MENSAJES[-1][0], "info")
            self.assertIn("ζ = 0.0", fake_tk.MENSAJES[-1][2])
            fake_tk.RESPUESTAS["abrir"] = str(Path(d) / "no_existe.csv")
            ventana.estimar_zeta()
            self.assertEqual(fake_tk.MENSAJES[-1][0], "error")

    def test_menu_y_ayuda(self):
        ventana.mostrar_instrucciones()
        ventana.mostrar_acerca_de()
        self.assertEqual(fake_tk.MENSAJES[-1][0], "info")
        self.assertIs(ventana.pestana_actual(), ventana.pestanas[0])


if __name__ == "__main__":
    unittest.main()
