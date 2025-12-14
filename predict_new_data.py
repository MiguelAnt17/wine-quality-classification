"""
Script para fazer previsões em novos dados CSV usando modelos treinados.

Este script:
1. Carrega as configurações de pré-processamento e hiperparâmetros
2. Treina o modelo com os dados originais (ou carrega um modelo salvo)
3. Aplica o mesmo pré-processamento aos novos dados
4. Faz previsões e salva os resultados

Uso:
    python predict_new_data.py --input novos_dados.csv --model mlp --output predicoes.csv
"""

import pandas as pd
import numpy as np
import json
import argparse
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import pickle
import os


class WineQualityPredictor:
    """Classe para fazer previsões de qualidade de vinho."""
    
    def __init__(self, model_type='mlp', original_data_path='wine_quality.csv'):
        """
        Inicializa o preditor.
        
        Args:
            model_type: Tipo de modelo ('mlp', 'svm', 'rf')
            original_data_path: Caminho para os dados originais de treinamento
        """
        self.model_type = model_type.lower()
        self.original_data_path = original_data_path
        self.model = None
        self.scaler = None
        self.pca = None
        self.preprocessing_config = None
        self.hyperparameters = None
        self.feature_names = None
        
    def load_configs(self):
        """Carrega as configurações de pré-processamento e hiperparâmetros."""
        # Carregar configuração de pré-processamento
        preprocessing_file = f'best_preprocessing_config_{self.model_type}.json'
        if os.path.exists(preprocessing_file):
            with open(preprocessing_file, 'r') as f:
                self.preprocessing_config = json.load(f)
            print(f"✓ Configuração de pré-processamento carregada: {preprocessing_file}")
        else:
            raise FileNotFoundError(f"Arquivo {preprocessing_file} não encontrado!")
        
        # Carregar hiperparâmetros
        params_file = f'best_params_{self.model_type}.json'
        if os.path.exists(params_file):
            with open(params_file, 'r') as f:
                self.hyperparameters = json.load(f)
            print(f"✓ Hiperparâmetros carregados: {params_file}")
        else:
            raise FileNotFoundError(f"Arquivo {params_file} não encontrado!")
    
    def preprocess_data(self, X, y=None, is_training=True):
        """
        Aplica o pré-processamento aos dados.
        
        Args:
            X: Features
            y: Target (opcional, apenas para treino)
            is_training: Se True, ajusta os transformadores; se False, apenas transforma
            
        Returns:
            X_processed, y_processed (se y foi fornecido)
        """
        X_processed = X.copy()
        y_processed = y.copy() if y is not None else None
        
        # 1. Remover duplicatas (apenas no treino)
        if is_training and self.preprocessing_config.get('duplicates') == 1:
            if y is not None:
                combined = pd.concat([X_processed, y_processed], axis=1)
                combined = combined.drop_duplicates()
                X_processed = combined.iloc[:, :-1]
                y_processed = combined.iloc[:, -1]
                print(f"  - Duplicatas removidas: {len(X) - len(X_processed)} linhas")
        
        # 2. Tratamento de outliers (apenas no treino)
        if is_training and self.preprocessing_config.get('outliers_treatment') == 1:
            # IQR method
            Q1 = X_processed.quantile(0.25)
            Q3 = X_processed.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            mask = ~((X_processed < lower_bound) | (X_processed > upper_bound)).any(axis=1)
            X_processed = X_processed[mask]
            if y_processed is not None:
                y_processed = y_processed[mask]
            print(f"  - Outliers removidos: {len(X) - len(X_processed)} linhas")
        
        # 3. Criar novas features
        if self.preprocessing_config.get('new_features') == 1:
            X_processed['total_acidity'] = X_processed['fixed acidity'] + X_processed['volatile acidity']
            X_processed['free_sulfur_ratio'] = X_processed['free sulfur dioxide'] / (X_processed['total sulfur dioxide'] + 1)
            X_processed['alcohol_density'] = X_processed['alcohol'] / X_processed['density']
            print("  - Novas features criadas")
        
        # Salvar nomes das features (apenas no treino)
        if is_training:
            self.feature_names = X_processed.columns.tolist()
        
        # 4. Escalonamento
        scale_type = self.preprocessing_config.get('scale_type', 0)
        if scale_type == 1:  # StandardScaler
            if is_training:
                self.scaler = StandardScaler()
                X_processed = pd.DataFrame(
                    self.scaler.fit_transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
                print("  - StandardScaler aplicado")
            else:
                X_processed = pd.DataFrame(
                    self.scaler.transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
        elif scale_type == 2:  # MinMaxScaler
            if is_training:
                self.scaler = MinMaxScaler()
                X_processed = pd.DataFrame(
                    self.scaler.fit_transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
                print("  - MinMaxScaler aplicado")
            else:
                X_processed = pd.DataFrame(
                    self.scaler.transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
        elif scale_type == 3:  # RobustScaler
            if is_training:
                self.scaler = RobustScaler()
                X_processed = pd.DataFrame(
                    self.scaler.fit_transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
                print("  - RobustScaler aplicado")
            else:
                X_processed = pd.DataFrame(
                    self.scaler.transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
        
        # 5. Sampling (apenas no treino)
        if is_training and y_processed is not None:
            sampling_method = self.preprocessing_config.get('sampling_method', 0)
            if sampling_method == 1:  # SMOTE
                smote = SMOTE(random_state=42)
                X_processed, y_processed = smote.fit_resample(X_processed, y_processed)
                print("  - SMOTE aplicado")
            elif sampling_method == 2:  # RandomOverSampler
                ros = RandomOverSampler(random_state=42)
                X_processed, y_processed = ros.fit_resample(X_processed, y_processed)
                print("  - RandomOverSampler aplicado")
            elif sampling_method == 3:  # RandomUnderSampler
                rus = RandomUnderSampler(random_state=42)
                X_processed, y_processed = rus.fit_resample(X_processed, y_processed)
                print("  - RandomUnderSampler aplicado")
        
        if y_processed is not None:
            return X_processed, y_processed
        return X_processed
    
    def train_model(self):
        """Treina o modelo com os dados originais."""
        print(f"\n{'='*60}")
        print(f"Treinando modelo {self.model_type.upper()}...")
        print(f"{'='*60}")
        
        # Carregar dados originais
        df = pd.read_csv(self.original_data_path)
        print(f"✓ Dados originais carregados: {df.shape}")
        
        # Separar features e target
        X = df.drop('quality', axis=1)
        y = df['quality']
        
        # Aplicar pré-processamento
        print("\nAplicando pré-processamento:")
        X_processed, y_processed = self.preprocess_data(X, y, is_training=True)
        print(f"✓ Dados processados: {X_processed.shape}")
        
        # Criar e treinar modelo
        print(f"\nTreinando modelo com hiperparâmetros otimizados...")
        if self.model_type == 'mlp':
            self.model = MLPClassifier(
                hidden_layer_sizes=tuple(self.hyperparameters['hidden_layer_sizes']),
                activation=self.hyperparameters['activation'],
                alpha=self.hyperparameters['alpha'],
                learning_rate=self.hyperparameters['learning_rate'],
                learning_rate_init=self.hyperparameters['learning_rate_init'],
                random_state=42,
                max_iter=1000
            )
        elif self.model_type == 'svm':
            self.model = SVC(
                **self.hyperparameters,
                random_state=42,
                probability=True  # Para obter probabilidades
            )
        elif self.model_type == 'rf':
            self.model = RandomForestClassifier(
                **self.hyperparameters,
                random_state=42
            )
        else:
            raise ValueError(f"Modelo '{self.model_type}' não suportado!")
        
        self.model.fit(X_processed, y_processed)
        print(f"✓ Modelo treinado com sucesso!")
        
        # Calcular acurácia no conjunto de treino
        train_accuracy = self.model.score(X_processed, y_processed)
        print(f"✓ Acurácia no conjunto de treino: {train_accuracy:.4f}")
    
    def save_model(self, filepath=None):
        """Salva o modelo treinado."""
        if filepath is None:
            filepath = f'trained_model_{self.model_type}.pkl'
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'pca': self.pca,
            'feature_names': self.feature_names,
            'preprocessing_config': self.preprocessing_config,
            'hyperparameters': self.hyperparameters
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\n✓ Modelo salvo em: {filepath}")
    
    def load_model(self, filepath=None):
        """Carrega um modelo treinado."""
        if filepath is None:
            filepath = f'trained_model_{self.model_type}.pkl'
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Modelo não encontrado: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        self.feature_names = model_data['feature_names']
        self.preprocessing_config = model_data['preprocessing_config']
        self.hyperparameters = model_data['hyperparameters']
        
        print(f"✓ Modelo carregado de: {filepath}")
    
    def predict(self, new_data_path, output_path=None):
        """
        Faz previsões em novos dados.
        
        Args:
            new_data_path: Caminho para o CSV com novos dados
            output_path: Caminho para salvar as previsões (opcional)
            
        Returns:
            DataFrame com os dados originais e as previsões
        """
        print(f"\n{'='*60}")
        print(f"Fazendo previsões...")
        print(f"{'='*60}")
        
        # Carregar novos dados
        df_new = pd.read_csv(new_data_path)
        print(f"✓ Novos dados carregados: {df_new.shape}")
        
        # Verificar se as colunas estão corretas
        expected_columns = ['fixed acidity', 'volatile acidity', 'citric acid', 
                          'residual sugar', 'chlorides', 'free sulfur dioxide',
                          'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']
        
        missing_columns = set(expected_columns) - set(df_new.columns)
        if missing_columns:
            raise ValueError(f"Colunas faltando no CSV: {missing_columns}")
        
        # Selecionar apenas as colunas necessárias
        X_new = df_new[expected_columns].copy()
        
        # Aplicar pré-processamento (sem treinar)
        print("\nAplicando pré-processamento:")
        X_processed = self.preprocess_data(X_new, is_training=False)
        print(f"✓ Dados processados: {X_processed.shape}")
        
        # Fazer previsões
        predictions = self.model.predict(X_processed)
        probabilities = self.model.predict_proba(X_processed)
        
        # Criar DataFrame com resultados
        results = df_new.copy()
        results['predicted_quality'] = predictions
        
        # Adicionar probabilidades para cada classe
        classes = self.model.classes_
        for i, cls in enumerate(classes):
            results[f'probability_class_{cls}'] = probabilities[:, i]
        
        # Adicionar confiança (probabilidade máxima)
        results['confidence'] = probabilities.max(axis=1)
        
        print(f"\n✓ Previsões realizadas: {len(predictions)} amostras")
        print(f"\nDistribuição das previsões:")
        print(results['predicted_quality'].value_counts().sort_index())
        
        # Salvar resultados
        if output_path:
            results.to_csv(output_path, index=False)
            print(f"\n✓ Resultados salvos em: {output_path}")
        
        return results


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(
        description='Fazer previsões de qualidade de vinho em novos dados CSV'
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Caminho para o CSV com novos dados'
    )
    parser.add_argument(
        '--model', '-m',
        default='mlp',
        choices=['mlp', 'svm', 'rf'],
        help='Tipo de modelo a usar (mlp, svm, rf)'
    )
    parser.add_argument(
        '--output', '-o',
        help='Caminho para salvar as previsões (opcional)'
    )
    parser.add_argument(
        '--original-data',
        default='wine_quality.csv',
        help='Caminho para os dados originais de treinamento'
    )
    parser.add_argument(
        '--load-model',
        help='Carregar modelo já treinado (arquivo .pkl)'
    )
    parser.add_argument(
        '--save-model',
        help='Salvar modelo treinado (arquivo .pkl)'
    )
    
    args = parser.parse_args()
    
    # Criar preditor
    predictor = WineQualityPredictor(
        model_type=args.model,
        original_data_path=args.original_data
    )
    
    # Carregar configurações
    predictor.load_configs()
    
    # Carregar ou treinar modelo
    if args.load_model:
        predictor.load_model(args.load_model)
    else:
        predictor.train_model()
        if args.save_model:
            predictor.save_model(args.save_model)
    
    # Fazer previsões
    results = predictor.predict(args.input, args.output)
    
    # Mostrar algumas previsões de exemplo
    print("\n" + "="*60)
    print("Exemplos de previsões:")
    print("="*60)
    print(results[['predicted_quality', 'confidence']].head(10))
    
    print("\n✅ Processo concluído com sucesso!")


if __name__ == '__main__':
    main()
