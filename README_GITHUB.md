# Heart Disease ML Pipeline

This project predicts the risk of heart disease using machine learning. It includes data preprocessing, model training, evaluation, and a Streamlit web UI for live predictions.

## Features
- Fetches UCI Heart Disease dataset
- Cleans and preprocesses data
- Trains multiple ML models (Random Forest, Logistic Regression, etc.)
- Evaluates and saves model metrics
- Streamlit UI for user-friendly predictions

## Quickstart

1. **Install dependencies:**
   ```sh
   pip install -r requirements.txt
   ```
2. **Preprocess data and train model:**
   ```sh
   python -m src.data_preprocessing
   python -m src.train
   ```
3. **Run the Streamlit app:**
   ```sh
   streamlit run ui/app.py
   ```

## Project Structure
- `src/` - Source code for preprocessing, training, and config
- `models/` - Saved model and scaler
- `data/` - Raw and cleaned data
- `results/` - Evaluation metrics
- `ui/` - Streamlit app

## How to Upload to GitHub
1. Initialize git:
   ```sh
   git init
   git add .
   git commit -m "Initial commit"
   ```
2. Create a new repository on GitHub.
3. Add the remote and push:
   ```sh
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git branch -M main
   git push -u origin main
   ```

---

**Replace `<your-username>` and `<your-repo-name>` with your GitHub details.**
