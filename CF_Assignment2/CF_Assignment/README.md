# MovieLens Rating Prediction - Collaborative Filtering
# Problem Understanding
Goal of the assignment is to predict movie ratings (1-5 stars) that users would have given for those movies they haven't watched yet. A classic Collaborative Filtering problem where we use historical rating patterns from multiple users to make predictions. For this assignment we used the MovieLens 100K dataset containing 100,000 ratings from 943 users on 1,682 movies.

# Approach Used
1. Feature Engineering
    a.User Statistics:Mean, standard deviation, median, min, max, count, and range of ratings per user
    b.Item Statistics:Mean, standard deviation, median, min, max, count, and range of ratings per item
    c.Bias Features:User bias and item bias relative to global mean
    d.Baseline Predictor:Combined global mean + user bias + item bias
    e.SVD (Singular Value Decomposition):50 latent factors extracted from user-item matrix to capture hidden patterns
    f.Interaction Features:Products and differences between user and item statistics
    g.Confidence Features:Reliability scores based on rating counts
    h.Temporal Features:Rating patterns over time
2. Model Selection
    a.Algorithm:Random Forest Classifier
    b.Rationale:Handles non-linear relationships, robust to overfitting, works well with heterogeneous features
    c.Hyperparameter Tuning:Three optimized configurations tested automatically
3. Validation Strategy
    a.5-Fold Cross-Validation:Dataset split into 5 folds (u1-u5)
    b.Automatic Testing:Script tests multiple configurations and selects the best one
    c.Metrics:Classification accuracy on held-out test sets

# Libraries Used
    pandas:Data manipulation and CSV handling
    numpy:Numerical computations and array operations
    scikit-learn:Machine learning algorithms (Random Forest, SVD, StandardScaler)
    scipy:Sparse matrix operations for efficient memory usage

# Code Structure
Had certain subfiles each playing a diffrent role like:
    1.main.py: Main execution script that runs 3 configurations, performs 5-fold CV, and saves results
    2.config.py: Configuration settings (paths, hyperparameters, constants) which stores global configuration like number of folds, paths, and random seed
    3.data_loader.py: Loads train/test data from fold files which reads tab-separated rating files and returns pandas DataFrames
    4.feature_engineering.py: Creates 150+ features including SVD, statistics, and interactions. Computes user/item statistics, SVD factors, and creates feature matrix
    5.model.py: Defines Random Forest model with optimized hyperparameters and returns configured Random Forest classifier with optimal hyperparameters
    6.trainer.py: Trains the model on training data and also act as a simple wrapper to fit the model on training data
    7.evaluator.py: Evaluates model accuracy on test data to compute accuracy metric by comparing predictions with actual ratings
    8.execution_X_fold_results.csv: Per-fold accuracy for each execution
    9.execution_X_summary.txt: Detailed summary for each execution
    10.all_executions_summary.txt: Master summary of all runs
    11.BEST_RESULT.txt: Best configuration and accuracy
    12.requirements.txt: Python dependencies

# How to Run
pip install -r requirements.txt
python src/main.py

The script will automatically:
1. Test 3 different hyperparameter configurations
2. Run 5-fold cross-validation for each configuration thorugh user data of u1 to u5
3. Displays progress and results for each fold
4. Shows the best configuration and accuracy at the end

# Conclusion
Successfully implemented a collaborative filtering system for movie rating prediction using:
1. Advanced Feature Engineering: 150+ features including SVD decomposition, user/item statistics, and interaction terms
2. Robust Model: Random Forest classifier with automatic hyperparameter tuning
3. Rigorous Evaluation: 5-fold cross-validation ensuring reliable performance estimates
4. Automated Pipeline: Single command execution with comprehensive result tracking

The system achieves approx. 43-46% average of accuracy on MovieLens100K dataset. Overe here the automated hyperparameter search ensured optimal model configuration without manual intervention.