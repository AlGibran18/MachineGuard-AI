"""Serve a verified, source-specific final production release internally."""

from src.api.staging import create_app


app = create_app(production=True)
