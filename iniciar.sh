#!/usr/bin/env bash
# Abre el programa del motor en su propia ventana (opciones en src/app/iniciar.py).
# Python que usa: $MOTOR_PYTHON si está puesto; si no, el entorno .venv de esta carpeta, ~/.venvs/heat o el del sistema.
cd "$(dirname "$0")" || exit 1
for p in "$MOTOR_PYTHON" .venv/bin/python ~/.venvs/heat/bin/python; do
  [ -x "$p" ] && exec "$p" src/app/iniciar.py "$@"
done
exec python3 src/app/iniciar.py "$@"
