"""
Script para gerar curvas de aprendizagem (Learning Curves) para MLP, SVM e Random Forest.
Mostra a evolução da performance de treino vs validação com diferentes tamanhos de conjunto de treino.
"""

import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')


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


def preprocess_data(X, y, config, scaler=None, fit_scaler=True):
    """
    Aplica pré-processamento básico aos dados.
    """
    X_proc = X.copy()
    y_proc = y.copy()
    
    # Remover duplicatas
    if config.get('duplicates', 1) == 1:
        df_temp = pd.concat([pd.DataFrame(X_proc), pd.DataFrame(y_proc, columns=['target'])], axis=1)
        df_temp = df_temp.drop_duplicates()
        X_proc = df_temp.iloc[:, :-1].values
        y_proc = df_temp.iloc[:, -1].values.reshape(-1, 1)
    
    # Tratamento de outliers (simplificado)
    outliers_treatment = config.get('outliers_treatment', 1)
    if outliers_treatment == 1:  # Clip
        Q1 = np.percentile(X_proc, 25, axis=0)
        Q3 = np.percentile(X_proc, 75, axis=0)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        X_proc = np.clip(X_proc, lower_bound, upper_bound)
    elif outliers_treatment == 2:  # Remove
        Q1 = np.percentile(X_proc, 25, axis=0)
        Q3 = np.percentile(X_proc, 75, axis=0)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        mask = np.all((X_proc >= lower_bound) & (X_proc <= upper_bound), axis=1)
        X_proc = X_proc[mask]
        y_proc = y_proc[mask]
    
    # Escalonamento
    scale_type = config.get('scale_type', 1)
    if scale_type > 0:
        if fit_scaler:
            if scale_type == 1:
                scaler = StandardScaler()
            elif scale_type == 2:
                scaler = MinMaxScaler()
            else:
                scaler = RobustScaler()
            X_proc = scaler.fit_transform(X_proc)
        else:
            X_proc = scaler.transform(X_proc)
    
    return X_proc, y_proc, scaler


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
    
    Args:
        models_data: Lista de dicionários com informações de cada modelo
        save_path: Caminho para salvar o gráfico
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


def generate_learning_curves_for_models(X, y, model_types=['mlp', 'svm', 'rf'], 
                                        train_sizes=np.linspace(0.1, 1.0, 10),
                                        cv=5):
    """
    Gera curvas de aprendizagem para múltiplos modelos.
    
    Args:
        X: Features
        y: Target
        model_types: Lista de tipos de modelos ('mlp', 'svm', 'rf')
        train_sizes: Proporções do conjunto de treino a usar
        cv: Número de folds para cross-validation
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
        X_proc, y_proc, scaler = preprocess_data(X, y, config, fit_scaler=True)
        y_proc = y_proc.ravel()
        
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
    X = df.drop('quality', axis=1).values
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
        X_train, y_train,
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
