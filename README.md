# Teme - analiza texturii și clasificarea imaginilor satelitare

Rezolvarea temelor 1-5: histograme și parametri Haralick, covarianță spațială, PCA, legătura
Fourier–autocorelație, Bag of Words și LDA pe imagini Sentinel-2.

| Temă | Conținut | Notebook |
|---|---|---|
| 1 | histograme RGB, PMF/PDF, GLCM, cei 14 parametri Haralick, dimensiunea minimă de estimare | `notebooks/tema1.ipynb` |
| 2 | vectorul mediilor și covarianța RGB, covarianța spațială 9×9, dependența de distanță și orientare | `notebooks/tema2.ipynb` |
| 3 | PCA spațial pe imagine grayscale, Fourier și autocorelație pe texturi sintetice | `notebooks/tema3.ipynb` |
| 4 | PCA pe cele 13 benzi Sentinel-2, Fourier și autocorelație pentru sin/triunghi/sinc/chirp, Bag of Words | `notebooks/tema4.ipynb` |
| 5 | LDA pe sacii de cuvinte, ordonarea imaginilor după probabilitatea topicurilor | `notebooks/tema5.ipynb` |

## Date

* `data/sentinel2/{urban,rural}.png` — decupaje TCI 1024×1024 (10 m) din scena `S2A_35TMK_20250814_1_L2A`:
  centrul Bucureștiului și terenuri agricole din Bărăgan.
* `data/eurosat/rgb` — 100 de imagini 64×64 pentru fiecare dintre cele 10 clase EuroSAT (1000 în total).
* `data/eurosat/ms` — 10 imagini pe clasă cu toate cele 13 benzi Sentinel-2.

Datele sunt incluse în repo. Pentru a le regenera: `uv run python scripts/download_data.py`
(descarcă arhivele EuroSAT de pe Zenodo, ~2,1 GB, în `data/raw/`).

## Rulare în browser cu JupyterLab (GitHub Codespaces)

1. O singură dată: în [setările Codespaces](https://github.com/settings/codespaces), la **Editor preference**, alege **JupyterLab**.
   Fără această setare, codespace-ul se deschide în VS Code.
2. Pornește un codespace: [codespaces.new/smiromania/teme-teledetectie](https://codespaces.new/smiromania/teme-teledetectie?ref=main),
   sau **Code → Codespaces → Create codespace on main**. Prima pornire instalează mediul (`uv sync`) în câteva minute.
   Un codespace deja creat se deschide în JupyterLab și din lista de la github.com/codespaces: **⋯ → Open in → JupyterLab**.
3. În JupyterLab, deschide `notebooks/temaN.ipynb` și alege kernelul **Python 3.12 (tdt)**.

Codespace-ul este privat: îl vede doar contul care l-a creat. Rulează pe 2 nuclee, iar cota gratuită a unui cont personal
ajunge pentru ~60 de ore pe lună. Oprește-l când nu îl folosești.

## Rulare locală

```bash
uv sync
uv run pytest                      # validarea implementărilor proprii față de scikit-image, scikit-learn, mahotas, scipy
uv run jupyter lab notebooks/
```

Algoritmii (histograme, GLCM, Haralick, covarianță, PCA, autocorelație, k-means, BoW) sunt implementați în
`src/tdt/` cu NumPy. Testele din `tests/` îi compară cu bibliotecile de referință.

## Bibliografie

* R. M. Haralick, K. Shanmugam, I. Dinstein, *Textural Features for Image Classification*, IEEE Trans. SMC, 1973.
* S. Cui, G. Schwarz, M. Datcu, *Remote Sensing Image Classification: No Features, No Clustering*, IEEE JSTARS, 2015.
* I. Calota, D. Faur, M. Datcu, *Dimensionality Reduction of Deep Learning for Earth Observation: Smaller, Faster, Simpler*, IEEE JSTARS, 2023.
* D. M. Blei, A. Y. Ng, M. I. Jordan, *Latent Dirichlet Allocation*, JMLR, 2003.
* P. Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS, 2019.
