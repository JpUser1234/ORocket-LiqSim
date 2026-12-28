"""Ventana propia del programa (Qt), sin navegador.

La interfaz es la misma de programa/web: la dibuja el motor web que trae Qt, dentro de una ventana de este proceso de
Python. El servidor local sigue por debajo, pero lo arranca y lo cierra la ventana.

Teclas: F11 pantalla completa, F5 recargar, Ctrl + / Ctrl − / Ctrl 0 tamaño, Ctrl+Q cerrar.
"""
import pathlib
import signal
import sys

from PySide6.QtCore import QTimer, QUrl, Qt
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

FONDO, CIAN = "#05080d", "#4de1ff"      # los de estilo.css
ACCESO = pathlib.Path.home() / ".local/share/applications/motor-cfd.desktop"


def icono():
    """El rombo del encabezado de la interfaz."""
    m = QPixmap(128, 128)
    m.fill(Qt.GlobalColor.transparent)
    p = QPainter(m)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(64, 64)
    p.rotate(45)
    p.setPen(QPen(QColor(CIAN), 9))
    p.setBrush(QColor(FONDO))
    p.drawRect(-38, -38, 76, 76)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(CIAN))
    p.drawEllipse(-13, -13, 26, 26)
    p.end()
    return QIcon(m)


class Pagina(QWebEnginePage):
    def javaScriptConsoleMessage(self, nivel, mensaje, linea, origen):
        if nivel == QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:
            print(f"[interfaz] {mensaje}  ({origen.rsplit('/', 1)[-1]}:{linea})", file=sys.stderr, flush=True)


class Ventana(QMainWindow):
    """`en_marcha()` devuelve los títulos de los trabajos que se cancelarían al cerrar."""

    def __init__(self, url, en_marcha=lambda: []):
        super().__init__()
        self.en_marcha = en_marcha
        self.setWindowTitle("Motor CFD")
        libre = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, libre.width() * 95 // 100), min(1000, libre.height() * 95 // 100))
        self.vista = QWebEngineView(self)
        self.pagina = Pagina(self.vista)
        self.pagina.setBackgroundColor(QColor(FONDO))                # sin destello blanco al abrir
        self.vista.setPage(self.pagina)
        self.vista.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)      # el clic derecho mueve el modelo
        self.pagina.titleChanged.connect(lambda t: self.setWindowTitle(t or "Motor CFD"))
        self.pagina.renderProcessTerminated.connect(self._se_cayo)
        self.setCentralWidget(self.vista)
        for tecla, accion in (("F11", self._pantalla_completa), ("F5", self.vista.reload), ("Ctrl+Q", self.close),
                              (QKeySequence.StandardKey.ZoomIn, lambda: self._zoom(1.1)), ("Ctrl+=", lambda: self._zoom(1.1)),
                              (QKeySequence.StandardKey.ZoomOut, lambda: self._zoom(1 / 1.1)),
                              ("Ctrl+0", lambda: self.vista.setZoomFactor(1.0))):
            QShortcut(QKeySequence(tecla), self, activated=accion)
        self.vista.load(QUrl(url))

    def _zoom(self, f):
        self.vista.setZoomFactor(min(3.0, max(0.4, self.vista.zoomFactor() * f)))

    def _pantalla_completa(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def _se_cayo(self, estado, codigo):
        """Solo se cae el dibujo: el servidor y las corridas siguen en este proceso."""
        if estado != QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus:
            print(f"[interfaz] el dibujo se detuvo ({estado.name}, código {codigo}); se recarga", file=sys.stderr, flush=True)
            QTimer.singleShot(1000, self.vista.reload)

    def closeEvent(self, ev):
        trabajos = self.en_marcha()
        if trabajos:
            r = QMessageBox.question(self, "Hay trabajos en marcha",
                                     "Si cierras se cancelan:\n\n· " + "\n· ".join(trabajos) + "\n\n¿Cerrar de todos modos?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
            if r != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
        ev.accept()


def crear_acceso():
    """Pone "Motor CFD" en el menú de aplicaciones, para abrirlo sin terminal."""
    app = QApplication.instance() or QApplication(["motor-cfd"])  # noqa: F841  (QPixmap lo necesita)
    ico = ACCESO.parents[1] / "icons/hicolor/128x128/apps/motor-cfd.png"
    for f in (ACCESO, ico):
        f.parent.mkdir(parents=True, exist_ok=True)
    icono().pixmap(128, 128).save(str(ico))
    lanzador = pathlib.Path(__file__).resolve().parent / "iniciar.sh"
    ACCESO.write_text("[Desktop Entry]\nType=Application\nName=Motor CFD\nComment=Importar, mallar y simular motores\n"
                      f'Exec="{lanzador}"\nIcon=motor-cfd\nTerminal=false\nCategories=Science;Engineering;\n')
    print(f"Creado {ACCESO}")


def _app():
    app = QApplication.instance() or QApplication(["motor-cfd"])
    app.setApplicationName("Motor CFD")
    if ACCESO.exists():
        app.setDesktopFileName(ACCESO.stem)      # une la ventana con su entrada del menú (nombre e icono)
    app.setWindowIcon(icono())
    return app


def preguntar(titulo, texto, boton):
    """Pregunta de sí o no antes de abrir la ventana. Devuelve True solo si se pulsa `boton`."""
    global _APP
    _APP = _app()
    m = QMessageBox(QMessageBox.Icon.Question, "Motor CFD", f"<b>{titulo}</b>")
    m.setInformativeText(texto)
    si = m.addButton(boton, QMessageBox.ButtonRole.AcceptRole)
    m.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
    m.exec()
    return m.clickedButton() is si


def abrir(url, en_marcha=lambda: []):
    """Muestra la ventana y vuelve cuando se cierra. Tiene que llamarse desde el hilo principal."""
    app = _app()
    v = Ventana(url, en_marcha)
    v.show()
    # Ctrl+C en la terminal cierra sin preguntar: exit(), porque quit() le pide permiso a la ventana y saldría el aviso.
    # Qt no deja correr a Python mientras espera eventos: el temporizador le da paso para atender la señal.
    anteriores = {s: signal.signal(s, lambda *_: app.exit(0)) for s in (signal.SIGINT, signal.SIGTERM)}
    pulso = QTimer()
    pulso.start(300)
    pulso.timeout.connect(lambda: None)
    try:
        app.exec()
    finally:
        for s, f in anteriores.items():
            signal.signal(s, f)
        pulso.stop()
        v.vista.setPage(None)      # la página debe destruirse antes que su perfil
        v.pagina.deleteLater()
