import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
def create_features(train_df, test_df):
    global_mean = train_df["rating"].mean()
    global_std = train_df["rating"].std()
    user_stats = train_df.groupby("user_id")["rating"].agg([('user_mean', 'mean'),('user_std', 'std'),('user_count', 'count'),('user_median', 'median'),('user_min', 'min'),('user_max', 'max')]).reset_index()
    user_stats['user_std'] = user_stats['user_std'].fillna(0)
    user_stats['user_range'] = user_stats['user_max'] - user_stats['user_min']
    item_stats = train_df.groupby("item_id")["rating"].agg([('item_mean', 'mean'),('item_std', 'std'),('item_count', 'count'),('item_median', 'median'),('item_min', 'min'),('item_max', 'max')]).reset_index()
    item_stats['item_std'] = item_stats['item_std'].fillna(0)
    item_stats['item_range'] = item_stats['item_max'] - item_stats['item_min']
    train_df_sorted = train_df.sort_values('timestamp')
    train_df_sorted['rating_order'] = train_df_sorted.groupby('user_id').cumcount()
    user_temporal = train_df_sorted.groupby('user_id').agg({'rating_order': 'max','timestamp': ['min', 'max']}).reset_index()
    user_temporal.columns = ['user_id', 'user_total_ratings', 'user_first_time', 'user_last_time']
    user_temporal['user_time_span'] = user_temporal['user_last_time'] - user_temporal['user_first_time']
    num_users = train_df["user_id"].max()
    num_items = train_df["item_id"].max()
    user_item_matrix = csr_matrix(
        (train_df["rating"].values,
         (train_df["user_id"].values - 1, train_df["item_id"].values - 1)),shape=(num_users, num_items))
    print("Computing SVD with 50 factors...")
    svd = TruncatedSVD(n_components=50, random_state=42, n_iter=7)
    user_factors = svd.fit_transform(user_item_matrix)
    item_factors = svd.components_.T
    print(f"SVD explained variance: {svd.explained_variance_ratio_.sum():.4f}")
    item_corating = train_df.groupby('item_id')['user_id'].apply(set).to_dict()
    def extract_features(df):
        df = df.merge(user_stats, on="user_id", how="left")
        df = df.merge(item_stats, on="item_id", how="left")
        df = df.merge(user_temporal, on="user_id", how="left")
        df = df.fillna({'user_mean': global_mean, 'user_std': global_std, 'user_count': 0, 'user_median': global_mean, 'user_min': 1, 'user_max': 5, 'user_range': 4,'item_mean': global_mean, 'item_std': global_std, 'item_count': 0,'item_median': global_mean, 'item_min': 1, 'item_max': 5, 'item_range': 4,'user_total_ratings': 0, 'user_time_span': 0})
        df['user_bias'] = df['user_mean'] - global_mean
        df['item_bias'] = df['item_mean'] - global_mean
        df['combined_bias'] = df['user_bias'] + df['item_bias']
        df['baseline_pred'] = (global_mean + df['user_bias'] + df['item_bias']).clip(1, 5)
        df['user_mean_normalized'] = (df['user_mean'] - global_mean) / (global_std + 0.01)
        df['item_mean_normalized'] = (df['item_mean'] - global_mean) / (global_std + 0.01)
        df['user_popularity'] = np.log1p(df['user_count'])
        df['item_popularity'] = np.log1p(df['item_count'])
        df['user_item_mean_diff'] = df['user_mean'] - df['item_mean']
        df['user_item_mean_product'] = df['user_mean'] * df['item_mean']
        df['user_item_std_product'] = df['user_std'] * df['item_std']
        df['user_item_median_diff'] = df['user_median'] - df['item_median']
        df['user_confidence'] = np.tanh(df['user_count'] / 20.0)
        df['item_confidence'] = np.tanh(df['item_count'] / 50.0)
        df['combined_confidence'] = df['user_confidence'] * df['item_confidence']
        df['user_consistency'] = 1.0 / (1.0 + df['user_std'])
        df['item_consistency'] = 1.0 / (1.0 + df['item_std'])
        df['user_rating_diversity'] = df['user_range'] / 4.0
        df['item_rating_diversity'] = df['item_range'] / 4.0
        users_idx = (df["user_id"].values - 1).clip(0, num_users - 1)
        items_idx = (df["item_id"].values - 1).clip(0, num_items - 1)
        user_factor_cols = {f'user_factor_{i}': user_factors[users_idx, i] for i in range(50)}
        item_factor_cols = {f'item_factor_{i}': item_factors[items_idx, i] for i in range(50)}
        svd_pred = np.sum(user_factors[users_idx] * item_factors[items_idx], axis=1)
        svd_user_magnitude = np.linalg.norm(user_factors[users_idx], axis=1)
        svd_item_magnitude = np.linalg.norm(item_factors[items_idx], axis=1)
        new_features = pd.DataFrame({**user_factor_cols,**item_factor_cols,'svd_pred': svd_pred,'svd_user_magnitude': svd_user_magnitude,'svd_item_magnitude': svd_item_magnitude}, index=df.index)
        df = pd.concat([df, new_features], axis=1)
        return df
    train_df = extract_features(train_df.copy())
    test_df = extract_features(test_df.copy())
    feature_cols = [
        'user_id', 'item_id',
        'user_mean', 'user_std', 'user_count', 'user_median', 'user_min', 'user_max', 'user_range',
        'item_mean', 'item_std', 'item_count', 'item_median', 'item_min', 'item_max', 'item_range',
        'user_bias', 'item_bias', 'combined_bias', 'baseline_pred',
        'user_mean_normalized', 'item_mean_normalized',
        'user_popularity', 'item_popularity',
        'user_item_mean_diff', 'user_item_mean_product', 'user_item_std_product', 'user_item_median_diff',
        'user_confidence', 'item_confidence', 'combined_confidence',
        'user_consistency', 'item_consistency',
        'user_rating_diversity', 'item_rating_diversity',
        'svd_pred', 'svd_user_magnitude', 'svd_item_magnitude']
    for i in range(50):
        feature_cols.append("user_factor_" + str(i))
        feature_cols.append("item_factor_" + str(i))
    X_train = train_df[feature_cols].values
    y_train = train_df["rating"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["rating"].values
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test