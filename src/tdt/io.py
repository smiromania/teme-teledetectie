"""Incarcarea imaginilor folosite in teme."""
import os
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

# TDT_DATA permite datele in alt loc decat repo-ul (de exemplu in JupyterLite, unde pachetul e instalat ca wheel).
DATA = Path(os.environ.get("TDT_DATA", Path(__file__).resolve().parents[2] / "data"))
EUROSAT_CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
# Benzile Sentinel-2 in ordinea din EuroSAT_MS (B10 inclus, B8A la final).
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A")


def load_rgb(name: str) -> np.ndarray:
    """Crop Sentinel-2 TCI: 'urban' sau 'rural', uint8 HxWx3."""
    return np.asarray(Image.open(DATA / "sentinel2" / f"{name}.png").convert("RGB"))


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminanta ITU-R BT.601, uint8."""
    g = rgb[..., :3].astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def load_eurosat(kind: str = "rgb", classes=EUROSAT_CLASSES):
    """Returneaza (imagini, etichete, nume_fisiere) din subsetul local EuroSAT.

    kind='rgb' -> uint8 Nx64x64x3; kind='ms' -> uint16 Nx64x64x13.
    """
    ext = "*.jpg" if kind == "rgb" else "*.tif"
    imgs, labels, names = [], [], []
    for ci, cls in enumerate(classes):
        for f in sorted((DATA / "eurosat" / kind / cls).glob(ext)):
            imgs.append(np.asarray(Image.open(f)) if kind == "rgb" else tifffile.imread(f))
            labels.append(ci)
            names.append(f.stem)
    return np.stack(imgs), np.array(labels), names
