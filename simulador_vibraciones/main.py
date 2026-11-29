"""Punto de entrada del simulador de vibraciones.

Ejecutar:   python main.py
"""

import sys


def main():
    try:
        from vibraciones.interfaz.ventana_principal import VentanaPrincipal
    except ImportError as error:
        print(f"No se pudo iniciar la interfaz: {error}\n"
              "Verifique que instaló las dependencias:  pip install -r requirements.txt\n"
              "En Linux, Tkinter se instala aparte:  sudo apt install python3-tk")
        sys.exit(1)

    try:                       # pantallas de alta resolución en Windows: texto más nítido
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:          # noqa: BLE001  (no es Windows o no está disponible)
        pass

    VentanaPrincipal().mainloop()


if __name__ == "__main__":
    main()
