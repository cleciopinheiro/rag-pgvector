"""ASGI entry point: `uvicorn ragsearch.main:app`."""

from .api import create_app

app = create_app()
