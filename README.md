# STATS 420 final project: Fingerhut Cart Reminders

**Authors:** Ben Zeng, Yu Huang

This is the repository of STATS 420 final project. For the complete analysis, please see the notebook [`stats_420_project.ipynb`](stats_420_project.ipynb).

## How to reproduce

The data are not in this repository (`data/export.csv` is about 4.4 GB).

1. Install the dependencies (Python 3.12) and select a Jupyter kernel that has them:
   ```
   pip install -r requirements.txt
   ```
2. Put the event log at `data/export.csv` (`data/event-definitions.csv` is already here).
3. From the project folder, run the preprocessing once (about 20 seconds):
   ```
   python preprocess.py
   ```
4. Run all cells of `stats_420_project.ipynb`. It writes the chart inputs to `data/processed/plot_data/` and redraws every figure in `figures/` (PNG and PDF).

Files: `preprocess.py` (cleaning, repeated rows of one promotion merged, ongoing journeys dropped), `utils.py` (helper functions used by the notebook), `plot_figures.py` (all charts; `python plot_figures.py` redraws them from the saved inputs).

## AI disclaimer

We used AI only to draw figures, write utility functions, polish text, and manage git.
