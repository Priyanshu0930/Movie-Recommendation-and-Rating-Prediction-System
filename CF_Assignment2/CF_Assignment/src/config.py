import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data")
RESULTS_PATH = os.path.join(BASE_DIR, "results")
NUM_FOLDS = 5
RANDOM_STATE = 42
N_ESTIMATORS = 350
MAX_DEPTH = 32
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2
MAX_FEATURES = 'sqrt'
