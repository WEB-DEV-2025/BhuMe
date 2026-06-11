# Land Plot Alignment Pipeline

This repository contains the code, predictions, and transcripts for our Platinum Tier submission to the Land Plot Alignment hackathon challenge.

## Approach: Restraint-First Alignment
Our pipeline relies on three distinct modules to align cadastral plots to visual satellite boundaries while avoiding the corruption of plots that are already correct or fundamentally broken.

1. **Triage (Restraint):** Evaluates if the official recorded area roughly matches the drawn polygon (`Area Ratio Check`). Also evaluates if the plot already has high overlap with visual boundaries (`Baseline Edge Score Check`).
2. **Alignment (Accuracy):** Extracts a local patch around the plot and uses OpenCV normalized cross-correlation (template matching) to find the optimum physical pixel shift.
3. **Calibration (Trust):** Assigns a 0.0–1.0 confidence score based on the improvement in boundary overlap multiplied by a canopy penalty (since thick canopy obscures physical boundaries). 
4. **Dynamic Thresholds (Generalization):** Rather than using hard-coded values, the pipeline uses relative local statistics (e.g., 75th percentiles of brightness/canopy cover) to ensure the logic adapts automatically to new unseen villages.

## Repository Contents

* `src/`: The core pipeline code (`main.py`, `triage.py`, `alignment.py`, `calibration.py`, `utils.py`).
* `data/predictions.geojson`: Our final predicted geometries generated for the evaluation.
* `tests/`: A full suite of `pytest` unit and integration tests verifying Data Integrity, Restraint, AUC Simulation, and Shift correctness.
* `transcripts/`: Raw logs of the AI sessions showing how we leveraged Antigravity (Claude/Gemini) to build the solution.

## Running the Code

1. Set up a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   pip install -e .
   ```

2. Run the main pipeline:
   ```bash
   python -m src.main --input data/input.geojson --boundaries data/boundaries.tif --imagery data/imagery.tif --output data/predictions.geojson
   ```

3. Run the validation suite:
   ```bash
   pytest -v
   ```
