# Heart Disease ML Pipeline

This project fetches the UCI Heart Disease dataset using `ucimlrepo`, performs preprocessing, trains ML models,
and provides a Streamlit UI for live predictions.

## Quickstart
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Preprocess and train:
   ```bash
   python -m src.data_preprocessing
   python -m src.train
   ```

3. Launch UI:
   ```bash
   streamlit run ui/app.py
   ```
