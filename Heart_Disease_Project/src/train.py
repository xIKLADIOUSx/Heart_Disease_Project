import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from .config import CLEAN_DATA, MODEL_PATH
from .models import MODELS

def train_model(model_name='random_forest'):
    df = pd.read_csv(CLEAN_DATA)
    X = df.drop(columns=['num'])
    y = df['num']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MODELS[model_name]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]
    report = classification_report(y_test, y_pred, output_dict=True)
    auc = roc_auc_score(y_test, y_proba)
    with open('results/evaluation_metrics.txt', 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write(str(report))
        f.write('\nAUC: ' + str(auc))
    joblib.dump(model, MODEL_PATH)
    print('Saved model to', MODEL_PATH)

if __name__ == '__main__':
    train_model('random_forest')
