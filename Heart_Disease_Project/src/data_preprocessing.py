from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from .config import CLEAN_DATA

def load_data():
    heart_disease = fetch_ucirepo(id=45)
    X = heart_disease.data.features
    y = heart_disease.data.targets
    df = pd.concat([X, y], axis=1)
    return df

def basic_cleaning(df):
    df = df.replace('?', np.nan)
    df = df.dropna()
    df['num'] = (df['num'] > 0).astype(int)  # binary target
    return df

def encode_and_scale(df):
    X = df.drop(columns=['num'])
    y = df['num']
    X = pd.get_dummies(X, drop_first=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, 'models/scaler.pkl')
    return pd.DataFrame(X_scaled, columns=X.columns), y

if __name__ == '__main__':
    df = load_data()
    df = basic_cleaning(df)
    X, y = encode_and_scale(df)
    out = pd.concat([X, y.reset_index(drop=True)], axis=1)
    out.to_csv(CLEAN_DATA, index=False)
    print('Saved cleaned data to', CLEAN_DATA)
