"""Téléchargement du dataset Home Credit Default Risk (Kaggle).

Prérequis :
    1. Un compte Kaggle.
    2. Un token API Kaggle placé dans ``~/.kaggle/kaggle.json``
       (voir la section « Données » du README).
    3. Avoir accepté les règles de la compétition sur la page :
       https://www.kaggle.com/competitions/home-credit-default-risk/rules

Utilisation :
    python -m src.data.download                # télécharge + dézippe dans data/raw/
    python -m src.data.download --no-unzip     # garde uniquement l'archive .zip

Remarque : ce script N'EST PAS exécuté automatiquement et les données ne sont
jamais versionnées (``data/raw/`` est git-ignoré).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from src.utils.paths import RAW_DIR, ensure_dirs

COMPETITION = "home-credit-default-risk"


def download(unzip: bool = True) -> Path:
    """Télécharge les fichiers de la compétition dans ``data/raw/``.

    Args:
        unzip: si True, dézippe l'archive puis la supprime.

    Returns:
        Le dossier contenant les données brutes.
    """
    ensure_dirs()

    # Import tardif : l'authentification Kaggle se déclenche à l'import.
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except OSError as exc:  # token absent ou invalide
        sys.exit(
            "Erreur d'authentification Kaggle : vérifie que ~/.kaggle/kaggle.json "
            f"existe et est valide.\nDétail : {exc}"
        )

    api = KaggleApi()
    api.authenticate()

    print(f"Téléchargement de la compétition « {COMPETITION} » vers {RAW_DIR} ...")
    api.competition_download_files(COMPETITION, path=str(RAW_DIR), quiet=False)

    archive = RAW_DIR / f"{COMPETITION}.zip"
    if unzip and archive.exists():
        print("Décompression de l'archive ...")
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(RAW_DIR)
        archive.unlink()
        print("Archive supprimée après décompression.")

    print("Terminé. Fichiers disponibles :")
    for file in sorted(RAW_DIR.glob("*.csv")):
        size_mb = file.stat().st_size / 1e6
        print(f"  - {file.name} ({size_mb:.1f} Mo)")

    return RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge le dataset Home Credit.")
    parser.add_argument(
        "--no-unzip",
        action="store_true",
        help="Ne pas décompresser l'archive téléchargée.",
    )
    args = parser.parse_args()
    download(unzip=not args.no_unzip)


if __name__ == "__main__":
    main()
