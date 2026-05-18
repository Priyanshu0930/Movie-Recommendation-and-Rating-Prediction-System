import os
import sys
import pandas as pd
from datetime import datetime
import glob
import time
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)
from config import NUM_FOLDS, RESULTS_PATH, RANDOM_STATE
from data_loader import load_fold
from feature_engineering import create_features
from trainer import train_model
from evaluator import evaluate_model
def get_next_execution_number():
    try:
        existing_files = glob.glob(os.path.join(RESULTS_PATH, "execution_*_fold_results.csv"))
        if not existing_files:
            return 1
        execution_numbers = []
        for file in existing_files:
            try:
                num = int(file.split("execution_")[1].split("_")[0])
                execution_numbers.append(num)
            except:
                continue
        return max(execution_numbers) + 1 if execution_numbers else 1
    except Exception as e:
        print(f"Could not determine execution number: {e}")
        return 1
def get_model_with_config(config_name, config_params):
    try:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=config_params['n_estimators'],
            max_depth=config_params['max_depth'],
            min_samples_split=config_params['min_samples_split'],
            min_samples_leaf=config_params['min_samples_leaf'],
            max_features=config_params['max_features'],
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
            max_samples=config_params.get('max_samples', 0.85),
            class_weight=config_params.get('class_weight', 'balanced_subsample')
        )
        return model
    except Exception as e:
        print(f"Error creating model: {e}")
        raise
def run_single_execution(execution_num, config_name, config_params):
    print(f"\n{'='*60}")
    print(f"EXECUTION #{execution_num} - {config_name}")
    print(f"{'='*60}")
    print(f"Config: {config_params}")
    print(f"{'='*60}\n")
    fold_results = []
    start_time = time.time()
    for fold in range(1, NUM_FOLDS + 1):
        try:
            print(f"\nRunning Fold {fold}...")
            train_df, test_df = load_fold(fold)
            X_train, X_test, y_train, y_test = create_features(train_df, test_df)
            model = get_model_with_config(config_name, config_params)
            model = train_model(model, X_train, y_train)
            accuracy = evaluate_model(model, X_test, y_test)
            print(f"Fold {fold} Accuracy: {accuracy:.5f}")
            fold_results.append({
                "Fold": fold,
                "Accuracy": accuracy
            })
        except Exception as e:
            print(f"Error in Fold {fold}: {e}")
            fold_results.append({
                "Fold": fold,
                "Accuracy": 0.0
            })
    execution_time = time.time() - start_time
    results_df = pd.DataFrame(fold_results)
    results_path = os.path.join(RESULTS_PATH, f"execution_{execution_num}_fold_results.csv")
    results_df.to_csv(results_path, index=False)
    avg_accuracy = results_df["Accuracy"].mean()
    summary_path = os.path.join(RESULTS_PATH, f"execution_{execution_num}_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Execution #{execution_num} - {config_name}\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Execution Time: {execution_time:.2f} seconds\n")
        f.write(f"{'='*60}\n\n")
        f.write("Configuration:\n")
        for key, value in config_params.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\n{'='*60}\n\n")
        f.write("Individual Fold Results:\n")
        for _, row in results_df.iterrows():
            f.write(f"Fold {row['Fold']}: {row['Accuracy']:.5f}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"Average Accuracy: {avg_accuracy:.5f}\n")
    update_master_summary(execution_num, avg_accuracy, results_df, config_name)
    print("\n" + "="*60)
    print("EXECUTION RESULTS")
    print("="*60)
    print(results_df)
    print(f"\nAverage Accuracy: {avg_accuracy:.5f}")
    print(f"Execution Time: {execution_time:.2f} seconds")
    print(f"Results saved as execution #{execution_num}")
    return avg_accuracy, results_df
def update_master_summary(execution_num, avg_accuracy, results_df, config_name):
    try:
        master_path = os.path.join(RESULTS_PATH, "all_executions_summary.txt")
        existing_content = ""
        if os.path.exists(master_path):
            with open(master_path, "r") as f:
                existing_content = f.read()
        with open(master_path, "a") as f:
            if not existing_content:
                f.write("MASTER SUMMARY - ALL EXECUTIONS\n")
                f.write("="*60 + "\n\n")
            f.write(f"\nExecution #{execution_num} - {config_name} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-"*60 + "\n")
            for _, row in results_df.iterrows():
                f.write(f"Fold {row['Fold']}: {row['Accuracy']:.5f}\n")
            f.write(f"Average: {avg_accuracy:.5f}\n")
            f.write("="*60 + "\n")
    except Exception as e:
        print(f"Warning: Could not update master summary: {e}")
def main():
    try:
        os.makedirs(RESULTS_PATH, exist_ok=True)
        print("\n" + "="*60)
        print("MOVIELENS RATING PREDICTION")
        print("Automatic Hyperparameter Search")
        print("="*60 + "\n")
        configurations = [
            {
                'name': 'Optimized_v1',
                'params': {
                    'n_estimators': 600,
                    'max_depth': 28,
                    'min_samples_split': 6,
                    'min_samples_leaf': 2,
                    'max_features': 'log2',
                    'max_samples': 0.85,
                    'class_weight': 'balanced_subsample'
                }
            },
            {
                'name': 'Optimized_v2',
                'params': {
                    'n_estimators': 700,
                    'max_depth': 30,
                    'min_samples_split': 5,
                    'min_samples_leaf': 2,
                    'max_features': 'sqrt',
                    'max_samples': 0.85,
                    'class_weight': 'balanced_subsample'
                }
            },
            {
                'name': 'Optimized_v3',
                'params': {
                    'n_estimators': 800,
                    'max_depth': 26,
                    'min_samples_split': 7,
                    'min_samples_leaf': 3,
                    'max_features': 'log2',
                    'max_samples': 0.80,
                    'class_weight': 'balanced_subsample'
                }
            }
        ]
        
        best_accuracy = 0
        best_execution = None
        best_config = None
        all_results = []
        starting_execution_num = get_next_execution_number()
        for idx, config in enumerate(configurations):
            execution_num = starting_execution_num + idx
            try:
                avg_accuracy, results_df = run_single_execution(
                    execution_num,
                    config['name'],
                    config['params']
                )
                all_results.append({
                    'execution': execution_num,
                    'config': config['name'],
                    'accuracy': avg_accuracy
                })
                if avg_accuracy > best_accuracy:
                    best_accuracy = avg_accuracy
                    best_execution = execution_num
                    best_config = config['name']
                print(f"\n[SUCCESS] Completed execution #{execution_num}")
            except Exception as e:
                print(f"\nERROR #{execution_num}: {str(e)}")
                continue
        print("\n" + "="*60)
        print("FINAL SUMMARY - ALL CONFIGURATIONS TESTED")
        print("="*60 + "\n")
        if all_results:
            results_summary_df = pd.DataFrame(all_results)
            print(results_summary_df.to_string(index=False))
            print(f"\n{'='*60}")
            print("BEST RESULT")
            print(f"{'='*60}")
            print(f"Execution: #{best_execution}")
            print(f"Configuration: {best_config}")
            print(f"Average Accuracy: {best_accuracy:.5f}")
            print(f"{'='*60}\n")
            best_summary_path = os.path.join(RESULTS_PATH, "BEST_RESULT.txt")
            with open(best_summary_path, "w") as f:
                f.write("="*60 + "\n")
                f.write("BEST RESULT ACROSS ALL EXECUTIONS\n")
                f.write("="*60 + "\n\n")
                f.write(f"Execution: #{best_execution}\n")
                f.write(f"Configuration: {best_config}\n")
                f.write(f"Average Accuracy: {best_accuracy:.5f}\n")
                f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write("="*60 + "\n")
                f.write("ALL CONFIGURATIONS TESTED:\n")
                f.write("="*60 + "\n\n")
                f.write(results_summary_df.to_string(index=False))
                f.write("\n\n")
            print(f"Best result saved to: {best_summary_path}")
            print("\n*** All executions completed! Check results folder for details.\n")
        else:
            print("\nNo successful executions. Please check for errors above.\n")
    except Exception as e:
        print(f"\nERROR {e}")
        print("Please check that all dependencies are installed. If not the run following cmd")
        print("  pip install -r requirements.txt")
        sys.exit(1)
if __name__ == "__main__":
    main()