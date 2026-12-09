"""Descarca datele folosite in teme: crop-uri Sentinel-2 RGB si un subset EuroSAT (RGB + MS)."""
import argparse
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.windows import Window

DATA = Path(__file__).resolve().parents[1] / "data"
SCENE = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/35/T/MK/2025/8/S2A_35TMK_20250814_1_L2A"
SITES = {"urban": (26.100, 44.435), "rural": (26.750, 44.550)}
EUROSAT_RGB = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
EUROSAT_MS = "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip"


def sentinel_crops(size: int) -> None:
    out = DATA / "sentinel2"
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(f"{SCENE}/TCI.tif") as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        for name, (lon, lat) in SITES.items():
            row, col = src.index(*tr.transform(lon, lat))
            win = Window(col - size // 2, row - size // 2, size, size)
            rgb = np.moveaxis(src.read(window=win), 0, -1)
            Image.fromarray(rgb).save(out / f"{name}.png")
            print(name, rgb.shape)


def eurosat_subset(per_class: int, ms_per_class: int, seed: int) -> None:
    rnd = random.Random(seed)
    for url, kind in ((EUROSAT_RGB, "rgb"), (EUROSAT_MS, "ms")):
        local = DATA / "raw" / url.rsplit("/", 1)[-1]
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, local)
        with zipfile.ZipFile(local) as z:
            names = [n for n in z.namelist() if n.endswith((".jpg", ".tif"))]
            by_class: dict[str, list[str]] = {}
            for n in names:
                by_class.setdefault(n.split("/")[-2], []).append(n)
            for cls, files in sorted(by_class.items()):
                files.sort()
                pick = rnd.sample(files, per_class) if kind == "rgb" else None
                if kind == "ms":
                    # Aceleasi imagini ca in RGB: indexul din nume e comun.
                    stems = sorted(Path(p).stem for p in (DATA / "eurosat" / "rgb" / cls).glob("*.jpg"))
                    stems = set(stems[:ms_per_class])
                    pick = [f for f in files if Path(f).stem in stems]
                dst = DATA / "eurosat" / kind / cls
                dst.mkdir(parents=True, exist_ok=True)
                for f in pick:
                    (dst / Path(f).name).write_bytes(z.read(f))
                print(kind, cls, len(pick))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--ms-per-class", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not (DATA / "sentinel2" / "urban.png").exists():
        sentinel_crops(a.size)
    eurosat_subset(a.per_class, a.ms_per_class, a.seed)
