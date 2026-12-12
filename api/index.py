"""Vercel Python entrypoint: exposes the NUHI FastAPI app as a serverless function."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.nuhi_api.app.main import app  # noqa: E402,F401
