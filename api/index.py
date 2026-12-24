"""Vercel entrypoint: serves the FastAPI app from api.py as one Python function.

vercel.json rewrites every path that isn't a file in site/ to this function.
Render and Docker don't use this file; they run `uvicorn api:app`.
"""
import os
import sys

# Set before importing the app: api.py reads it at import time.
os.environ["BRACKET_BRAIN_SERVERLESS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api import app  # noqa: E402  (root api.py, which wins over this api/ folder)
