"""
Script para gerar curvas de aprendizagem (Learning Curves) para MLP, SVM e Random Forest.
Usa EXATAMENTE o mesmo pré-processamento que os modelos utilizam no notebook.
"""

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


# ==================== FUNÇÕES DE PRÉ-PROCESSAMENTO DO NOTEBOOK ====================

def remove_duplicates(X, y):
    """Remove linhas duplicadas do dataset."""
    _, unique_indices = np.unique(X, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    X_unique = X[unique_indices]
    y_unique = y[unique_indices]
    return X_unique, y_unique


def compute_outlier_limits(X):
    """Calcula os limites para tratamento de outliers usando IQR."""
    limits = {}
    for feature_index in range(X.shape[1]):
        feature = X[:, feature_index]
        Q1 = np.quantile(feature, 0.25)
        Q3 = np.quantile(feature, 0.75)
        IQR = Q3 - Q1
        limits[feature_index] = {
            'lower': Q1 - 1.5 * IQR,
            'upper': Q3 + 1.5 * IQR
        }
    return limits


def apply_capping(X, capping_limits):
    """Aplica capping aos outliers."""
    X_capped = X.copy()
    for feature_index, limits in capping_limits.items():
        X_capped[:, feature_index] = np.clip(
            X_capped[:, feature_index],
            limits['lower'],
            limits['upper']
        )
    return X_capped


def remove_outliers(X, y, limits):
    """Remove outliers do dataset."""
    mask = np.ones(X.shape[0], dtype=bool)
    for feature_index, l in limits.items():
        mask &= (X[:, feature_index] >= l['lower']) & (X[:, feature_index] <= l['upper'])
    X_filtered = X[mask]
    y_filtered = y[mask]
    return X_filtered, y_filtered


def apply_feature_engineering(X, feature_columns):
    """Cria novas features baseadas nas originais."""
    X_df = pd.DataFrame(X, columns=feature_columns)
    epsilon = 1e-6
    
    X_df['bound_sulfur_dioxide'] = X_df['total sulfur dioxide'] - X_df['free sulfur dioxide']
    X_df['free_sulfur_ratio'] = X_df['free sulfur dioxide'] / (X_df['total sulfur dioxide'] + epsilon)
    X_df['total_acidity'] = X_df['fixed acidity'] + X_df['volatile acidity']
    X_df['sugar_acid_ratio'] = X_df['residual sugar'] / (X_df['fixed acidity'] + epsilon)
    X_df['alcohol_density'] = X_df['alcohol'] * X_df['density']
    X_df['sulphate_chloride_ratio'] = X_df['sulphates'] / (X_df['chlorides'] + epsilon)
    
    return X_df.to_numpy(), list(X_df.columns)


def standardize_data(X):
    """Aplica StandardScaler aos dados."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def normalize_MinMax_data(X):
    """Aplica MinMaxScaler aos dados."""
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def apply_smote(X, y):
    """Aplica SMOTE para balanceamento de classes."""
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    return X_resampled, y_resampled


# ==================== FUNÇÃO PRINCIPAL DE PRÉ-PROCESSAMENTO ====================

def preprocess_train(X_train, y_train, feature_columns, config):
    """
    Aplica o pré-processamento de treino conforme configuração.
    Esta função replica EXATAMENTE o que é feito no notebook.
    """
    X_train_processed = X_train.copy()
    y_train_processed = y_train.ravel()
    scaler = None
    limits = None
    
    # DUPLICATES
    if config.get('duplicates', 0) == 1:
        X_train_processed, y_train_processed = remove_duplicates(X_train_processed, y_train_processed)
    
    # OUTLIERS
    outliers_treatment = config.get('outliers_treatment', 0)
    if outliers_treatment == 1:  # Capping
        limits = compute_outlier_limits(X_train_processed)
        X_train_processed = apply_capping(X_train_processed, limits)
    elif outliers_treatment == 2:  # Remove
        limits = compute_outlier_limits(X_train_processed)
        X_train_processed, y_train_processed = remove_outliers(X_train_processed, y_train_processed, limits)
    
    # NEW FEATURES
    if config.get('new_features', 0) == 1:
        X_train_processed, feature_columns = apply_feature_engineering(X_train_processed, feature_columns)
    
    # SCALE
    scale_type = config.get('scale_type', 0)
    if scale_type == 1:  # Standardization
        X_train_processed, scaler = standardize_data(X_train_processed)
    elif scale_type == 2:  # Normalization
        X_train_processed, scaler = normalize_MinMax_data(X_train_processed)
    
    # SAMPLING (SMOTE)
    if config.get('sampling_method', 0) == 1:
        X_train_processed, y_train_processed = apply_smote(X_train_processed, y_train_processed)
    
    return X_train_processed, y_train_processed, limits, scaler, feature_columns


def preprocess_test(X_test, y_test, feature_columns, config, limits=None, scaler=None):
    """
    Aplica o pré-processamento de teste/validação conforme configuração.
    """
    X_test_processed = X_test.copy()
    y_test_processed = y_test.ravel()
    
    # OUTLIERS
    outliers_treatment = config.get('outliers_treatment', 0)
    if outliers_treatment == 1 and limits is not None:
        X_test_processed = apply_capping(X_test_processed, limits)
    
    # NEW FEATURES
    if config.get('new_features', 0) == 1:
        X_test_processed, _ = apply_feature_engineering(X_test_processed, feature_columns)
    
    # SCALE
    if scaler is not None:
        X_test_processed = scaler.transform(X_test_processed)
    
    return X_test_processed, y_test_processed


# ==================== FUNÇÕES AUXILIARES ====================

def load_best_config(model_name):
    """Carrega a melhor configuração de pré-processamento para um modelo."""
    config_file = f"best_preprocessing_config_{model_name}.json"
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Warning: {config_file} not found. Using default config.")
        return {
            'duplicates': 1,
            'outliers_treatment': 1,
            'new_features': 1,
            'scale_type': 1,
            'sampling_method': 0
        }


def get_model(model_type, best_params=None):
    """Retorna o modelo configurado com os melhores hiperparâmetros."""
    if model_type == 'mlp':
        if best_params:
            return MLPClassifier(
                hidden_layer_sizes=best_params.get('hidden_layer_sizes', (256, 128, 64)),
                activation=best_params.get('activation', 'relu'),
                alpha=best_params.get('alpha', 0.01),
                learning_rate=best_params.get('learning_rate', 'constant'),
                learning_rate_init=best_params.get('learning_rate_init', 0.01),
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
        else:
            return MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                alpha=0.01,
                learning_rate='constant',
                learning_rate_init=0.01,
                max_iter=500,
                random_state=42,
                early_stopping=True
            )
    
    elif model_type == 'svm':
        if best_params:
            return SVC(
                C=best_params.get('C', 10),
                gamma=best_params.get('gamma', 0.01),
                kernel=best_params.get('kernel', 'rbf'),
                random_state=42
            )
        else:
            return SVC(C=10, gamma=0.01, kernel='rbf', random_state=42)
    
    elif model_type == 'rf':
        if best_params:
            return RandomForestClassifier(
                n_estimators=best_params.get('n_estimators', 200),
                max_depth=best_params.get('max_depth', 20),
                min_samples_split=best_params.get('min_samples_split', 5),
                min_samples_leaf=best_params.get('min_samples_leaf', 2),
                random_state=42,
                n_jobs=-1
            )
        else:
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )


def plot_learning_curves(models_data, save_path='learning_curves.png'):
    """
    Gera gráfico com curvas de aprendizagem para os três modelos.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Learning Curves Comparison', fontsize=16, fontweight='bold')
    
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    
    for idx, (ax, model_data, color) in enumerate(zip(axes, models_data, colors)):
        train_sizes = model_data['train_sizes']
        train_scores_mean = model_data['train_scores_mean']
        train_scores_std = model_data['train_scores_std']
        val_scores_mean = model_data['val_scores_mean']
        val_scores_std = model_data['val_scores_std']
        model_name = model_data['name']
        
        # Plot da curva de treino
        ax.plot(train_sizes, train_scores_mean, 'o-', color=color, 
                label='Training Score', linewidth=2, markersize=6)
        ax.fill_between(train_sizes, 
                        train_scores_mean - train_scores_std,
                        train_scores_mean + train_scores_std, 
                        alpha=0.2, color=color)
        
        # Plot da curva de validação
        ax.plot(train_sizes, val_scores_mean, 's--', color=color, 
                label='Validation Score', linewidth=2, markersize=6, alpha=0.7)
        ax.fill_between(train_sizes, 
                        val_scores_mean - val_scores_std,
                        val_scores_mean + val_scores_std, 
                        alpha=0.15, color=color)
        
        # Configurações do gráfico
        ax.set_xlabel('Training Set Size', fontsize=11, fontweight='bold')
        ax.set_ylabel('F1-Score', fontsize=11, fontweight='bold')
        ax.set_title(f'{model_name}', fontsize=13, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([0.5, 1.0])
        
        # Adicionar gap entre treino e validação no final
        final_gap = train_scores_mean[-1] - val_scores_mean[-1]
        ax.text(0.05, 0.95, f'Final Gap: {final_gap:.3f}', 
                transform=ax.transAxes, fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico salvo em: {save_path}")
    plt.show()


def generate_learning_curves_for_models(X, y, feature_columns, model_types=['mlp', 'svm', 'rf'], 
                                        train_sizes=np.linspace(0.1, 1.0, 10),
                                        cv=5):
    """
    Gera curvas de aprendizagem para múltiplos modelos usando o pré-processamento correto.
    """
    models_data = []
    model_names = {
        'mlp': 'MLP (Neural Network)',
        'svm': 'SVM (Support Vector Machine)',
        'rf': 'Random Forest'
    }
    
    for model_type in model_types:
        print(f"\n{'='*80}")
        print(f"Gerando curva de aprendizagem para: {model_names[model_type]}")
        print(f"{'='*80}")
        
        # Carregar melhor configuração
        config = load_best_config(model_type)
        print(f"Configuração de pré-processamento: {config}")
        
        # Pré-processar dados
        X_proc, y_proc, limits, scaler, updated_columns = preprocess_train(
            X, y, feature_columns, config
        )
        
        # Obter modelo
        model = get_model(model_type)
        
        # Calcular learning curve
        print(f"Calculando learning curve com {cv}-fold CV...")
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X_proc, y_proc,
            train_sizes=train_sizes,
            cv=cv,
            scoring='f1_weighted',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        # Calcular médias e desvios padrão
        train_scores_mean = np.mean(train_scores, axis=1)
        train_scores_std = np.std(train_scores, axis=1)
        val_scores_mean = np.mean(val_scores, axis=1)
        val_scores_std = np.std(val_scores, axis=1)
        
        # Armazenar dados
        models_data.append({
            'name': model_names[model_type],
            'train_sizes': train_sizes_abs,
            'train_scores_mean': train_scores_mean,
            'train_scores_std': train_scores_std,
            'val_scores_mean': val_scores_mean,
            'val_scores_std': val_scores_std
        })
        
        # Mostrar resultados
        print(f"\nFinal Results:")
        print(f"  Train: {train_scores_mean[-1]:.4f} (±{train_scores_std[-1]:.4f})")
        print(f"  Validation: {val_scores_mean[-1]:.4f} (±{val_scores_std[-1]:.4f})")
        print(f"  Gap (Overfitting): {train_scores_mean[-1] - val_scores_mean[-1]:.4f}")
    
    return models_data


def main():
    """Função principal."""
    print("="*80)
    print("GERAÇÃO DE CURVAS DE APRENDIZAGEM")
    print("="*80)
    
    # Carregar dados
    print("\nCarregando dados...")
    df = pd.read_csv('wine_quality.csv')
    
    # Separar features e target
    feature_columns = ['fixed acidity', 'volatile acidity', 'citric acid',
                      'residual sugar', 'chlorides', 'free sulfur dioxide',
                      'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']
    
    X = df[feature_columns].values
    y = df['quality'].values.reshape(-1, 1)
    
    print(f"Dataset: {X.shape[0]} amostras, {X.shape[1]} features")
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Treino: {X_train.shape[0]} amostras")
    print(f"Teste: {X_test.shape[0]} amostras")
    
    # Gerar curvas de aprendizagem
    models_data = generate_learning_curves_for_models(
        X_train, y_train, feature_columns,
        model_types=['mlp', 'svm', 'rf'],
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5
    )
    
    # Plotar gráficos
    plot_learning_curves(models_data, save_path='learning_curves_comparison.png')
    
    print("\n" + "="*80)
    print("CONCLUÍDO!")
    print("="*80)


if __name__ == "__main__":
    main()
