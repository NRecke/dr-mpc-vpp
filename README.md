# Distributionally Robust Model Predictive Control for Virtual Power Plants

Code for the paper "Distributionally Robust Model Predictive Control for Virtual Power Plants"
(IFAC World Congress 2026, [arXiv:2605.14642](https://arxiv.org/abs/2605.14642)). It simulates a virtual power plant of
buildings, batteries, PV and wind on the electricity market in closed loop with three controllers:
perfect-foresight (PF-MPC), forecast-based (FC-MPC) and Wasserstein distributionally robust MPC (DR-MPC).

## Installation

Requires Python 3.11 and [MOSEK](https://www.mosek.com/products/academic-licenses/) with a valid
license (free for academic use).

```bash
pip install -r requirements.txt                # simulation, tables, figures, data preparation
pip install -r requirements-forecasting.txt    # additionally TiRex/PyTorch, for the forecasts
```

## Data

The data are not part of this repository. Create them in this order:

1. **Weather:** [ERA5](https://doi.org/10.24381/cds.adbb2d47) from the Copernicus Climate Data Store.
   The download requires a (free) Copernicus CDS account and its
   [API key](https://cds.climate.copernicus.eu/how-to-api).
   ```bash
   python prepare_weather_data.py --download
   ```
2. **Prices:** export the day-ahead prices from the
   [ENTSO-E Transparency Platform](https://newtransparency.entsoe.eu/market/energyPrices) (bidding zone
   NO1, time zone UTC, one CSV per year for 2022, 2023 and 2024) to `data/raw/prices/`.
   ```bash
   python prepare_price_data.py
   ```
3. **Forecasts:** computed with [TiRex](https://huggingface.co/NX-AI/TiRex) by NXAI, about 4 h on a CPU.
   ```bash
   python precompute_forecasts.py
   ```

Copernicus Climate Change Service (C3S): ERA5 hourly data on single levels from 1940 to present, Climate
Data Store, DOI 10.24381/cds.adbb2d47. Contains modified Copernicus Climate Change Service information [2025].

## Usage

```bash
# single run (about 5–10 min)
python run_experiments.py --period 2024-10-01 --regime full --mode dr --eps 0.25 --out results/single
# all 24 runs of the paper (about 2-3 h)
python run_experiments.py --all-paper --out results/paper_runs
# Tables 1-2 and Figures 4-5, written to results/tables_figures/
python make_tables_figures.py results/paper_runs
```

## Citation

```bibtex
@misc{recke2026drmpc,
  title         = {Distributionally Robust Model Predictive Control for Virtual Power Plants},
  author        = {Recke, Nikolas and Hudoba de Badyn, Mathias},
  year          = {2026},
  eprint        = {2605.14642},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2605.14642},
  note          = {Presented at the IFAC World Congress 2026}
}
```

## License and acknowledgements

MIT, see [LICENSE](LICENSE). This work was supported by the Research Council of Norway through FME Solar
(project 350244).
