"""Chemins centralisés du projet.

Permet d'accéder aux dossiers de données sans coder en dur des chemins absolus,
ce qui rend le projet reproductible quelle que soit la machine.
"""

from __future__ import annotations

from pathlib import Path

# Racine du projet = deux niveaux au-dessus de ce fichier (src/utils/paths.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTING_DIR: Path = PROJECT_ROOT / "reporting"


def ensure_dirs() -> None:
    """Crée les dossiers de données/modèles s'ils n'existent pas."""
    for directory in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTING_DIR):
        directory.mkdir(parents=True, exist_ok=True)
