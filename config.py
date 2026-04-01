# config.py
import os
from pathlib import Path

# Base directory — always the root of the project
BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))

# All paths derived from BASE_DIR
REPOS_DIR    = BASE_DIR / "repo"          # ← matches your actual folder name
CHROMA_DIR   = str(BASE_DIR / "chroma_store")
MODELS_DIR   = str(BASE_DIR / "models")