"""Entrena un clasificador binario de temperatura y lo exporta a TensorFlow Lite."""

from pathlib import Path

import numpy as np
import tensorflow as tf


UMBRAL_C = 25.0
RUTA_MODELO = Path(__file__).with_name("modelo.tflite")
SEMILLA = 530


def crear_datos() -> tuple[np.ndarray, np.ndarray]:
    """Genera lecturas simuladas e incluye ejemplos cercanos al umbral."""
    temperaturas = np.arange(10.0, 40.1, 0.1, dtype=np.float32)
    muestras_limite = np.concatenate(
        (
            np.full(120, UMBRAL_C - 0.1, dtype=np.float32),
            np.full(120, UMBRAL_C, dtype=np.float32),
        )
    )
    temperaturas = np.concatenate((temperaturas, muestras_limite))
    etiquetas = (temperaturas >= UMBRAL_C).astype(np.float32)
    orden = np.random.default_rng(SEMILLA).permutation(len(temperaturas))
    return temperaturas[orden, np.newaxis], etiquetas[orden, np.newaxis]


def main() -> None:
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)
    temperaturas, etiquetas = crear_datos()

    corte = int(len(temperaturas) * 0.8)
    x_entrenamiento, x_evaluacion = temperaturas[:corte], temperaturas[corte:]
    y_entrenamiento, y_evaluacion = etiquetas[:corte], etiquetas[corte:]

    modelo = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1,), name="temperatura_c"),
            tf.keras.layers.Rescaling(
                scale=0.1, offset=-UMBRAL_C / 10, name="normalizar_temperatura"
            ),
            tf.keras.layers.Dense(1, activation="sigmoid", name="probabilidad_alerta"),
        ]
    )
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    modelo.fit(
        x_entrenamiento,
        y_entrenamiento,
        epochs=500,
        batch_size=32,
        verbose=0,
    )
    perdida, precision = modelo.evaluate(
        x_evaluacion, y_evaluacion, verbose=0
    )

    convertido = tf.lite.TFLiteConverter.from_keras_model(modelo)
    RUTA_MODELO.write_bytes(convertido.convert())

    print(f"Lecturas simuladas: {len(temperaturas)}")
    print(f"Entrenamiento: {len(x_entrenamiento)} | Evaluacion: {len(x_evaluacion)}")
    print(f"Precision de evaluacion: {precision:.1%} (perdida: {perdida:.4f})")
    print(f"Modelo TensorFlow Lite: {RUTA_MODELO.name} ({RUTA_MODELO.stat().st_size} bytes)")
    print(f"Regla de etiquetas: ALERTA si temperatura >= {UMBRAL_C:.1f} C")


if __name__ == "__main__":
    main()
