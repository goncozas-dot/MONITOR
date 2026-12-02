"""Monitor de temperatura con inferencia TensorFlow Lite y panel OpenCV."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf


ZONAS = ("Recepción", "Almacenamiento", "Despacho")
UMBRAL_C = 25.0
TEMPERATURAS_PRUEBA = (23.0, 24.9, 25.0, 25.1, 25.3)
RUTA_MODELO = Path(__file__).with_name("modelo.tflite")
RUTA_HISTORIAL = Path(__file__).with_name("historial.csv")
COLUMNAS_HISTORIAL = (
    "fecha_hora",
    "zona",
    "temperatura_c",
    "estado_regla",
    "puntaje_modelo",
    "estado_modelo",
    "diferencia",
)


def inferir(interprete: tf.lite.Interpreter, temperatura: float) -> float:
    """Devuelve el puntaje de alerta calculado por el modelo TFLite."""
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    interprete.set_tensor(
        entrada["index"],
        np.asarray([[temperatura]], dtype=entrada["dtype"]),
    )
    interprete.invoke()
    return float(interprete.get_tensor(salida["index"]).reshape(-1)[0])


def preparar_interprete() -> tf.lite.Interpreter:
    if not RUTA_MODELO.is_file():
        raise FileNotFoundError(
            f"No se encontro {RUTA_MODELO.name}. Ejecuta primero: "
            "python entrenar.py"
        )
    interprete = tf.lite.Interpreter(model_path=str(RUTA_MODELO))
    interprete.allocate_tensors()
    return interprete


def estado_regla(temperatura: float) -> str:
    return "ALERTA" if temperatura >= UMBRAL_C else "NORMAL"


def dibujar_panel(
    zona: str, temperatura: float, puntaje: float, estado: str, regla: str
) -> np.ndarray:
    """Construye la pantalla OpenCV con la lectura y la salida del modelo."""
    color_estado = (60, 190, 90) if estado == "NORMAL" else (55, 75, 235)
    imagen = np.full((420, 760, 3), (25, 32, 45), dtype=np.uint8)
    cv2.rectangle(imagen, (22, 22), (738, 398), (43, 53, 70), -1)
    cv2.putText(
        imagen,
        "MONITOR DE TEMPERATURA",
        (52, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (245, 248, 252),
        2,
        cv2.LINE_AA,
    )
    zona_visual = {
        "Recepción": "Recepcion",
        "Almacenamiento": "Almacenamiento",
        "Despacho": "Despacho",
    }[zona]
    cv2.putText(
        imagen,
        f"Zona: {zona_visual}",
        (52, 143),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (195, 207, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        imagen,
        f"{temperatura:.1f} C",
        (52, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.65,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        imagen,
        f"ESTADO DEL MODELO: {estado}",
        (52, 292),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color_estado,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        imagen,
        f"Puntaje: {puntaje:.4f}  |  Regla (>= 25.0 C): {regla}",
        (52, 340),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (195, 207, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        imagen,
        "Presiona cualquier tecla para cerrar",
        (52, 375),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (145, 158, 175),
        1,
        cv2.LINE_AA,
    )
    return imagen


def guardar_lectura(
    zona: str, temperatura: float, puntaje: float, prediccion: str, regla: str
) -> None:
    if RUTA_HISTORIAL.exists():
        historial = pd.read_csv(RUTA_HISTORIAL)
        if tuple(historial.columns) != COLUMNAS_HISTORIAL:
            raise ValueError(
                f"Las columnas de {RUTA_HISTORIAL.name} no coinciden con "
                f"el formato esperado: {', '.join(COLUMNAS_HISTORIAL)}"
            )
    fila = pd.DataFrame(
        [
            {
                "fecha_hora": datetime.now().astimezone().isoformat(timespec="seconds"),
                "zona": zona,
                "temperatura_c": f"{temperatura:.1f}",
                "estado_regla": regla,
                "puntaje_modelo": f"{puntaje:.6f}",
                "estado_modelo": prediccion,
                "diferencia": "SI" if regla != prediccion else "NO",
            }
        ],
        columns=COLUMNAS_HISTORIAL,
    )
    fila.to_csv(
        RUTA_HISTORIAL,
        mode="a",
        header=not RUTA_HISTORIAL.exists(),
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_MINIMAL,
    )


def procesar_lectura(
    interprete: tf.lite.Interpreter,
    zona: str,
    temperatura: float,
    mostrar_ventana: bool,
    guardar: bool,
) -> tuple[float, str, str]:
    puntaje = inferir(interprete, temperatura)
    prediccion = "ALERTA" if puntaje >= 0.5 else "NORMAL"
    regla = estado_regla(temperatura)
    diferencia = "SI" if regla != prediccion else "NO"

    print(
        f"{zona:16} {temperatura:5.1f} C | "
        f"regla: {regla:6} | puntaje: {puntaje:.6f} | "
        f"modelo: {prediccion:6} | diferencia: {diferencia}"
    )
    if guardar:
        guardar_lectura(zona, temperatura, puntaje, prediccion, regla)
    if mostrar_ventana:
        panel = dibujar_panel(zona, temperatura, puntaje, prediccion, regla)
        cv2.imshow("Monitor de temperatura", panel)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return puntaje, prediccion, regla


def validar_temperatura(valor: str) -> float:
    try:
        temperatura = float(valor.replace(",", "."))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "La temperatura debe ser un numero, por ejemplo 24.9."
        ) from error
    if not np.isfinite(temperatura) or not -50 <= temperatura <= 100:
        raise argparse.ArgumentTypeError(
            "La temperatura debe estar entre -50 y 100 grados Celsius."
        )
    return temperatura


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predice el estado de una lectura simulada del almacen."
    )
    parser.add_argument("--zona", choices=ZONAS, help="Zona donde se tomo la lectura.")
    parser.add_argument(
        "--temperatura",
        type=validar_temperatura,
        help="Temperatura en grados Celsius (acepta punto o coma decimal).",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Ejecuta las cinco temperaturas solicitadas en la practica.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="No abre la ventana OpenCV (util para validar en terminal).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="No agrega lecturas al archivo historial.csv.",
    )
    args = parser.parse_args()

    if (args.zona is None) != (args.temperatura is None):
        parser.error("--zona y --temperatura deben usarse juntos.")
    if args.suite and args.zona is not None:
        parser.error("--suite no se combina con --zona ni --temperatura.")

    if args.suite:
        lecturas = [("Almacenamiento", temperatura) for temperatura in TEMPERATURAS_PRUEBA]
    else:
        zona = args.zona or input(f"Zona ({', '.join(ZONAS)}): ").strip()
        if zona not in ZONAS:
            parser.error(f"Zona no valida. Elige una de estas: {', '.join(ZONAS)}.")
        if args.temperatura is None:
            try:
                temperatura = validar_temperatura(input("Temperatura en C: ").strip())
            except argparse.ArgumentTypeError as error:
                parser.error(str(error))
        else:
            temperatura = args.temperatura
        lecturas = [(zona, temperatura)]

    interprete = preparar_interprete()
    print("ZONA             TEMP. | REGLA  | PUNTAJE  | MODELO | DIFERENCIA")
    for zona, temperatura in lecturas:
        procesar_lectura(
            interprete,
            zona,
            temperatura,
            mostrar_ventana=not args.no_window and not args.suite,
            guardar=not args.no_log,
        )
    if not args.no_log:
        print(f"Historial agregado en: {RUTA_HISTORIAL.name}")


if __name__ == "__main__":
    main()
