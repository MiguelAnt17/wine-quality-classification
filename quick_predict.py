#!/usr/bin/env python3
"""
Script simplificado para fazer previsões rápidas.
Uso: python quick_predict.py novos_dados.csv
"""

import sys
from predict_new_data import WineQualityPredictor

def main():
    if len(sys.argv) < 2:
        print("❌ Uso: python3 quick_predict.py <arquivo_csv>")
        print("\nExemplo:")
        print("  python3 quick_predict.py novos_dados.csv")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = input_file.replace('.csv', '_predicoes.csv')
    
    print(f"📊 Fazendo previsões com MLP...")
    print(f"   Entrada: {input_file}")
    print(f"   Saída: {output_file}\n")
    
    # Criar e usar preditor
    predictor = WineQualityPredictor(model_type='mlp')
    predictor.load_configs()
    predictor.train_model()
    results = predictor.predict(input_file, output_file)
    
    # Mostrar resumo
    print("\n" + "="*60)
    print("📈 RESUMO DAS PREVISÕES")
    print("="*60)
    print(f"\nTotal de amostras: {len(results)}")
    print(f"\nDistribuição de qualidade prevista:")
    print(results['predicted_quality'].value_counts().sort_index().to_string())
    print(f"\nConfiança média: {results['confidence'].mean():.2%}")
    print(f"Confiança mínima: {results['confidence'].min():.2%}")
    print(f"Confiança máxima: {results['confidence'].max():.2%}")
    
    # Mostrar amostras
    print("\n" + "="*60)
    print("🔍 PRIMEIRAS 10 PREVISÕES")
    print("="*60)
    print(results[['predicted_quality', 'confidence']].head(10).to_string(index=False))
    
    print(f"\n✅ Resultados completos salvos em: {output_file}")

if __name__ == '__main__':
    main()
