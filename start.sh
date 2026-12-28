#!/bin/bash
set -e
cd "$(dirname "$0")"
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 &
# exec: the UI becomes the main process, so the container stops when it stops
exec python src/app/UI.py
