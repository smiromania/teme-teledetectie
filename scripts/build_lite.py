"""Pregateste continutul pentru JupyterLite: notebook-urile (cu celula de instalare si parametri redusi) si datele."""
import shutil
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "lite" / "content"

SETUP = '''# Configurare JupyterLite: instaleaza pachetele si pachetul tdt (inclus in site), apoi arata unde sunt datele.
import os
import warnings
from pathlib import Path

import piplite

await piplite.install(["numpy", "scipy", "scikit-image", "scikit-learn", "matplotlib", "pandas", "pillow", "jinja2", "tifffile"])
await piplite.install("tdt", deps=False)
os.environ["TDT_DATA"] = str(Path.cwd() / "data")
warnings.filterwarnings("ignore", category=DeprecationWarning)'''

NOTE = ("> **Versiunea din browser (JupyterLite).** Python rulează local, în browser, fără server. Prima celulă de cod instalează "
        "pachetele (durează ~1 minut la prima rulare). Rezultatele afișate provin din rularea completă locală. "
        "În browser, experimentele grele rulează cu parametri reduși, deci unele cifre pot diferi puțin. "
        "Modificările se păstrează doar în acest browser.")

# Experimentele grele, reduse ca sa ruleze in timp rezonabil in WebAssembly.
REDUCE = {
    "tema1": [("NW = 200", "NW = 50"), ("H.random_windows(q, s, 100, rng)", "H.random_windows(q, s, 25, rng)")],
    "tema2": [("ML, ST = 80, 2", "ML, ST = 80, 4")],
    "tema3": [],
    "tema4": [("for k in (16, 32, 64, 128, 256, 512):", "for k in (16, 32, 64, 128, 256):"),
              ("for sd in range(5)]", "for sd in range(2)]")],
    "tema5": [("TS = [2, 4, 6, 8, 10, 12, 15, 20, 25, 30]", "TS = [2, 4, 6, 8, 10, 12, 15, 20]"),
              ("max_iter=100", "max_iter=50")],
}


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name, subs in REDUCE.items():
        nb = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
        for old, new in subs:
            hits = [c for c in nb.cells if c.cell_type == "code" and old in c.source]
            if len(hits) != 1:
                raise SystemExit(f"{name}: '{old}' gasit de {len(hits)} ori")
            hits[0].source = hits[0].source.replace(old, new)
        setup = nbformat.v4.new_code_cell(SETUP)
        setup.id = "lite-setup"
        note = nbformat.v4.new_markdown_cell(NOTE)
        note.id = "lite-note"
        nb.cells[1:1] = [note, setup]
        nb.metadata["kernelspec"] = {"name": "python", "display_name": "Python (Pyodide)", "language": "python"}
        nbformat.write(nb, OUT / f"{name}.ipynb")
    shutil.copytree(ROOT / "data", OUT / "data", ignore=shutil.ignore_patterns("raw", ".DS_Store"))
    print(f"continut JupyterLite in {OUT}")


if __name__ == "__main__":
    main()
