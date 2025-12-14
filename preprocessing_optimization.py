import numpy as np
import itertools
import warnings
from tqdm import tqdm
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)


def evaluate_simple_mlp(X_train, y_train, X_val, y_val):
    y_train_enc = y_train.ravel()
    y_val_enc = y_val.ravel()

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32), 
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42, 
        verbose=False,
        early_stopping=True,
        n_iter_no_change=20
    )

    model.fit(X_train, y_train_enc)
    y_val_pred = model.predict(X_val)

    acc = accuracy_score(y_val_enc, y_val_pred)
    f1 = f1_score(y_val_enc, y_val_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_val_enc, y_val_pred)

    return acc, f1, cm


def evaluate_simple_svm(X_train, y_train, X_val, y_val):
    y_train_enc = y_train.ravel()
    y_val_enc = y_val.ravel()

    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        random_state=42,
        max_iter=1000
    )

    model.fit(X_train, y_train_enc)
    y_val_pred = model.predict(X_val)

    acc = accuracy_score(y_val_enc, y_val_pred)
    f1 = f1_score(y_val_enc, y_val_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_val_enc, y_val_pred)

    return acc, f1, cm


def evaluate_simple_rf(X_train, y_train, X_val, y_val):
    y_train_enc = y_train.ravel()
    y_val_enc = y_val.ravel()

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train_enc)
    y_val_pred = model.predict(X_val)

    acc = accuracy_score(y_val_enc, y_val_pred)
    f1 = f1_score(y_val_enc, y_val_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_val_enc, y_val_pred)

    return acc, f1, cm



def find_best_preprocessing(X_train, y_train, X_val, y_val, feature_columns,
                           preprocess_train_func, preprocess_test_func,
                           n_repetitions=10, model_type='mlp', verbose=1):    
 
                           
    model_type = model_type.lower()
    if model_type == 'mlp':
        evaluate_func = evaluate_simple_mlp
        model_name = "MLP (Neural Network)"
    elif model_type == 'svm':
        evaluate_func = evaluate_simple_svm
        model_name = "SVM (Support Vector Machine)"
    elif model_type == 'rf':
        evaluate_func = evaluate_simple_rf
        model_name = "Random Forest"
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Choose 'mlp', 'svm', or 'rf'")
    
    duplicates_options = [0, 1]
    outliers_options = [0, 1, 2]
    new_features_options = [0,1]
    scale_options = [0, 1, 2]
    sampling_options = [0, 1, 2, 3, 4]

    all_combinations = list(itertools.product(
        duplicates_options,
        outliers_options,
        new_features_options,
        scale_options,
        sampling_options
    ))

    best_accuracy_mean = 0
    best_std_acc = 0
    best_combo = None
    best_combo_text = ""
    best_iteration = 0
    best_f1_mean = 0
    results_list = []

    if verbose >= 1:
        print(f"\n{'='*80}")
        print(f"PREPROCESSING OPTIMIZATION FOR: {model_name}")
        print(f"{'='*80}")
        print(f"\nTesting {len(all_combinations)} preprocessing combinations...")
        print(f"Each combination will be evaluated {n_repetitions} times\n")

    # Use tqdm only if verbose >= 1
    iterator = tqdm(all_combinations, desc=f"Optimizing {model_name}", disable=(verbose < 1)) if verbose >= 1 else all_combinations
    
    for i, combo in enumerate(iterator):
        duplicates, outliers_treatment, new_features, scale_type, sampling_method = combo

        combo_text = (
            f"DUP={duplicates}, OUT={outliers_treatment}, NEW_F={new_features}, "
            f"SCALE={scale_type}, SAMPL={sampling_method}"
        )

        try:
            X_train_proc, y_train_proc, limits, scaler, pca_model, \
            idx_removed_features, novas_feature_columns = preprocess_train_func(
                X_train, y_train, feature_columns,
                duplicates, outliers_treatment, new_features, scale_type, sampling_method
            )

            X_val_proc, y_val_proc = preprocess_test_func(
                X_val, y_val,
                outliers_treatment=outliers_treatment,
                new_features_options=new_features,
                limits=limits,
                scaler=scaler,
                idx_removed_features=idx_removed_features
            )

            accuracies = []
            f1_scores = []
            all_cms = []

            for r in range(n_repetitions):
                acc, f1, cm = evaluate_func(
                    X_train_proc, y_train_proc,
                    X_val_proc, y_val_proc
                )
                accuracies.append(acc)
                f1_scores.append(f1)
                all_cms.append(cm)

            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            mean_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            cm_mean = np.mean(all_cms, axis=0)

            if mean_acc > best_accuracy_mean:
                best_accuracy_mean = mean_acc
                best_std_acc = std_acc
                best_f1_mean = mean_f1
                best_combo = combo
                best_combo_text = combo_text
                best_iteration = i + 1
                
                if verbose >= 2:
                    print(f"\n🎯 New best! Iteration {best_iteration}: Acc={best_accuracy_mean:.4f}")

            results_list.append({
                'iteration': i + 1,
                'duplicates': duplicates,
                'outliers_treatment': outliers_treatment,
                'new_features': new_features,
                'scale_type': scale_type,
                'sampling_method': sampling_method,
                'mean_accuracy': mean_acc,
                'std_accuracy': std_acc,
                'mean_f1': mean_f1,
                'std_f1': std_f1
            })

        except Exception as e:
            if verbose >= 2:
                print(f"⚠️  Error with combination {combo_text}: {e}")
            continue

    # Always show final results (even with verbose=0)
    print("\n" + "=" * 80)
    print(f"FINAL RESULTS - {model_name.upper()}")
    print("=" * 80)
    print(f"Total combinations tested: {len(all_combinations)}")
    print(f"\n✅ Best Configuration (Iteration {best_iteration}):")
    print(f"   {best_combo_text}")
    print(f"\n📊 Performance:")
    print(f"   Accuracy: {best_accuracy_mean:.4f} (±{best_std_acc:.4f})")
    print(f"   F1-Score: {best_f1_mean:.4f}")
    print("=" * 80)

    return {
        'model_type': model_type,
        'model_name': model_name,
        'best_config': best_combo,
        'best_config_dict': {
            'duplicates': best_combo[0],
            'outliers_treatment': best_combo[1],
            'new_features': best_combo[2],
            'scale_type': best_combo[3],
            'sampling_method': best_combo[4]
        },
        'best_accuracy': best_accuracy_mean,
        'best_std': best_std_acc,
        'best_f1': best_f1_mean,
        'all_results': results_list
    }