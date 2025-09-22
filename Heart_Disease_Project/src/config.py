import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CLEAN_DATA = os.path.join(BASE_DIR, 'data', 'cleaned', 'cleaned_heart.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'final_model.pkl')
RANDOM_STATE = 42
