# Trabajo-Final-Curso-de-Programaci-n-para-Ingenieros.
Trabajo final por Caleb Pérez, Andrea Carolina y Ximena Tordecilla

# Simulador de vibraciones mecánicas

Aplicación de escritorio en Python (Tkinter + NumPy + SciPy + Matplotlib) para simular
sistemas vibratorios de 1 y 2 grados de libertad. Proyecto de *Programación para
Ingenieros* — Ingeniería Mecánica, Universidad de Córdoba.

> Integrantes: Caleb_Perez_Avila, Andrea_Carolina_Trujillo_Mestra, Ximena_Tordecilla_Peña

## Qué hace

| Módulo | Contenido |
|---|---|
| **1 · Vibración libre (1 GDL)** | ωn, fn, Tn, ζ, ωd, tipo de amortiguamiento (sin amortiguar, sub, crítico, sobre); x(t), diagrama de fase y energía; solución numérica (`solve_ivp` RK45/RK23/LSODA o RK4 propio) comparada con la analítica mediante el **RMSE**. |
| **2 · Vibración forzada (1 GDL)** | Fuerza armónica, desbalance rotatorio, base ondulada (con velocidad V y longitud de onda λ) y reductor de velocidad. Respuesta transitoria + estacionaria, curvas M, TR y ϕ contra r con el punto de operación, advertencia de resonancia (0,8 < r < 1,2), velocidad crítica. |
| **3 · Dos grados de libertad** | Frecuencias naturales y modos con `scipy.linalg.eigh`, respuesta de ambas masas, deformación del resorte 2, energía, opción de excitar un solo modo. Solución analítica por superposición modal (sin amortiguar) o por valores propios (amortiguado). |

Además: validación de todas las entradas (mensajes claros, la ventana nunca se cierra por un
dato inválido), superposición de simulaciones, exportación a **CSV y PNG**, menús
(Archivo, Herramientas, Ayuda) y, como bonificación, **estimación de ζ por decremento
logarítmico** desde un CSV (*Herramientas*).

## Instalación y uso

Requiere Python 3.9 o superior.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

En Linux, Tkinter se instala aparte: `sudo apt install python3-tk`.
En Windows y macOS ya viene con Python.

Instrucciones de uso dentro de la aplicación: *Ayuda > Instrucciones de uso*.

## Estructura del proyecto

```
main.py                     punto de entrada
caso_suspension.py          caso de estudio (cuarto de vehículo) sin interfaz
requirements.txt
vibraciones/
  modelo.py                 FÍSICA: SistemaVibratorio, SistemaDosGDL, excitaciones, validación
  solucionador.py           CÁLCULO: Solucionador (solve_ivp, RK4 propio, analítica, RMSE)
  graficas.py               GRÁFICAS: funciones de Matplotlib (sin Tkinter)
  exportacion.py            CSV
  analisis.py               ζ por decremento logarítmico (find_peaks)
  interfaz/
    ventana_principal.py    VentanaPrincipal: menú, pestañas, barra de estado
    pestana_base.py         PestanaBase (botones, gráficas incrustadas, errores, exportar)
                            + BloqueSistema1GDL (campos m, k, c/ζ, x0, v0, t)
    pestana_libre.py        módulo 1
    pestana_forzada.py      módulo 2
    pestana_2gdl.py         módulo 3
    widgets.py              PanelDesplazable, CampoNumerico
tests/                      59 pruebas automáticas
```

Las capas `modelo`, `solucionador` y `graficas` **no dependen de Tkinter**: se pueden usar
desde la consola o desde un script.

```python
from vibraciones.modelo import SistemaVibratorio, FuerzaArmonica
from vibraciones.solucionador import Solucionador

s = SistemaVibratorio(m=10, k=4000, zeta=0.1, excitacion=FuerzaArmonica(100, 18))
sim = Solucionador().simular(s, t_final=10)
print(sim.rmse_x)            # error numérica vs analítica
```

### Diagrama de clases (simplificado)

```
Excitacion ◄── SinExcitacion, FuerzaArmonica, DesbalanceRotatorio, MovimientoBase, ResaltoVelocidad
SistemaVibratorio ──► usa una Excitacion            SistemaDosGDL
        ▲                                                 ▲
        └──────────────── Solucionador ───────────────────┘   (simular / simular_2gdl)
                               │ devuelve Simulacion / Simulacion2GDL (con Resultado / Resultado2GDL)
PestanaBase ◄── PestanaLibre, PestanaForzada, PestanaDosGDL   ──►  VentanaPrincipal (Tk)
```

## Modelo matemático

Ecuación de movimiento (1 GDL): `m x'' + c x' + k x = F(t)`.
Se escribe como sistema de primer orden `y = [x, x']` para `solve_ivp`.
Las excitaciones armónicas se reducen a un fasor F̂ tal que `F(t) = Re{F̂ e^{iωt}}`, con lo
que la solución analítica completa es `x = x_h + x_p`, `x_p = Re{F̂ e^{iωt}/(k − mω² + icω)}`.

| Excitación | F(t) equivalente |
|---|---|
| Fuerza armónica | `F0 cos(ωt)` |
| Desbalance rotatorio | `m0 e ω² sin(ωt)` |
| Base `y = Y sin(ωt)` | `k y + c y'` (x es desplazamiento absoluto) |
| Reductor de velocidad | `k y + c y'` con `y = h sin(πt/T)`, `0 ≤ t ≤ T = L/V` |

2 GDL: `M x'' + C x' + K x = 0` con las matrices de la guía (sección 1.7).
**Nota:** en este modelo en serie, `m1` es la masa unida al soporte (k1, c1) y `m2` la que
cuelga de `m1` (k2, c2).

## Pruebas

```bash
python -m unittest discover -s tests -t .
```

Verifican, entre otras cosas: numérica = analítica en los 4 casos de amortiguamiento y en las
3 excitaciones armónicas (RMSE < 1e-8), conservación de la energía sin amortiguamiento,
resonancia exacta contra la fórmula de la guía, frecuencias del 2 GDL contra la fórmula
cerrada, validación de entradas, CSV y estimación de ζ.
`tests/test_interfaz_stub.py` ejercita la lógica de la interfaz con un Tkinter simulado.

## Límites conocidos

* Para evitar congelar la ventana, una simulación se limita a ~1500 ciclos del fenómeno más
  rápido y a 3600 s; se avisa con un mensaje.
* El 2 GDL solo estudia vibración libre.
* La energía de la excitación por base usa el desplazamiento absoluto `x`.

## Crear un ejecutable (opcional)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name SimuladorVibraciones main.py
```
