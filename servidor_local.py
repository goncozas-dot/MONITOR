"""Local web server for the temperature dashboard."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser


HOST = "127.0.0.1"
PORT = 8000
RUTA_TABLERO = Path(__file__).with_name("tablero.html")


class TableroHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        ruta = urlsplit(self.path).path
        if ruta not in ("/", "/tablero.html"):
            self.send_error(404, "Ruta no encontrada")
            return

        contenido = RUTA_TABLERO.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(contenido)


def main() -> None:
    if not RUTA_TABLERO.is_file():
        raise FileNotFoundError(f"No se encontro {RUTA_TABLERO.name}.")

    try:
        servidor = ThreadingHTTPServer((HOST, PORT), TableroHandler)
    except OSError as error:
        raise SystemExit(
            f"No se pudo iniciar el servidor en {HOST}:{PORT}: {error}"
        ) from error

    url = f"http://{HOST}:{PORT}/"
    print(f"Tablero disponible en {url}. Presiona Ctrl+C para detenerlo.")
    if not webbrowser.open(url):
        print(f"No se pudo abrir el navegador automaticamente. Visita {url}")

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
