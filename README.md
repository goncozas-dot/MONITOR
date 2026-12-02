# Monitor de temperatura

Proyecto de práctica con lecturas simuladas para Recepción, Almacenamiento y
Despacho. La regla de referencia es **ALERTA desde 25,0 °C**.

## Preparar el entorno en Windows

Abre PowerShell en esta carpeta y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import cv2, numpy, pandas, tensorflow; print('Entorno listo')"
```

El proyecto ya puede tener otra carpeta de entorno virtual (`venv`). Si ese es
el entorno que usas, sustituye `.venv` por `venv` en los comandos.

## Entrenar y ejecutar

```powershell
.\.venv\Scripts\python.exe entrenar.py
.\.venv\Scripts\python.exe monitor.py
```

El entrenamiento genera `modelo.tflite`. El monitor solicita zona y temperatura,
abre el panel OpenCV (cualquier tecla lo cierra) y agrega la lectura con la
predicción y su comparación con la regla en `historial.csv`.

Para una sola lectura sin ventana gráfica:

```powershell
.\.venv\Scripts\python.exe monitor.py --zona Almacenamiento --temperatura 24.9 --no-window
```

Para ejecutar los cinco valores de comprobación en Almacenamiento:

```powershell
.\.venv\Scripts\python.exe monitor.py --suite --no-log
```

## Tablero web en localhost

Desde PowerShell en la carpeta del proyecto, inicia el servidor local:

```powershell
.\venv\Scripts\python.exe servidor_local.py
```

El servidor abre `http://127.0.0.1:8000/` en el navegador y sirve solo
`tablero.html`, enlazado al equipo local. Presiona Ctrl+C en la terminal para
detenerlo. El tablero conserva sus registros en el almacenamiento local del
navegador; ese almacenamiento puede ser distinto al de cuando se abría el HTML
directamente como archivo.

El tablero usa un diseño oscuro de panel industrial y conserva la secuencia de
la actividad: tarjetas de zona, formulario y gráfico por zona, historial
filtrable y guía de práctica. Permite registrar lecturas manuales o cargar las
cinco temperaturas de prueba, filtrar alertas y exportar el historial.
**Simular lectura simultánea (3 zonas)** crea una
temperatura independiente entre 22,0 y 28,0 °C para Recepción, Almacenamiento y
Despacho, con la misma marca de tiempo, y actualiza las tres tarjetas en un
solo registro. Esta función genera datos de demostración; no lee sensores
físicos. Usa **Importar CSV** para cargar `historial.csv` del monitor Python.
Los registros del navegador se conservan localmente; una temperatura vacía o
fuera del rango permitido se rechaza.

Los valores del tablero aplican directamente la regla de referencia. El
puntaje probabilístico y la clase del modelo aparecen en `historial.csv` y en
la salida del monitor; una diferencia en el umbral se conserva para poder
comparar ambos resultados.

Si Windows bloquea una DLL de TensorFlow mediante App Control, solicita al
administrador del equipo o al instructor un entorno Python autorizado antes de
ejecutar el entrenamiento o la inferencia.

## Archivos

- `entrenar.py`: genera datos, entrena y convierte el clasificador a TFLite.
- `monitor.py`: realiza inferencias, muestra el panel OpenCV y registra el CSV.
- `servidor_local.py`: sirve el tablero web en localhost.
- `modelo.tflite`: artefacto generado por el entrenamiento.
- `tablero.html`: interfaz del tablero, sin librerías externas.
- `historial.csv`: lecturas guardadas por el monitor Python.
