#!/usr/bin/env bash

# ===========================
# Start script for Render
# ===========================

# Exit immediately if a command fails
set -e

# Optional: print Python version and packages (for debugging)
echo "Python version: $(python --version)"
echo "Installed packages:"
pip list

# Start the FastAPI app with Gunicorn + Uvicorn workers
exec gunicorn main:app \
    --bind 0.0.0.0:$PORT \
    --workers 1 \
    --worker-class uvicorn.workers.UvicornWorker \
    --timeout 120
