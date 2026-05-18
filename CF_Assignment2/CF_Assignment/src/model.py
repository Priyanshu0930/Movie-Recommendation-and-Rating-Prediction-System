from sklearn.ensemble import RandomForestClassifier
from config import RANDOM_STATE
def get_model():
    model = RandomForestClassifier(
        n_estimators=600,
        max_depth=28,
        min_samples_split=6,
        min_samples_leaf=2,
        max_features='log2',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        bootstrap=True,
        max_samples=0.85,
        class_weight='balanced_subsample',
        criterion='gini',
        warm_start=False
    )
    return model
