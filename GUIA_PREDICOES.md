# 🍷 Guia: Como Fazer Previsões com Novos Dados

Este guia explica como usar o script `predict_new_data.py` para fazer previsões de qualidade de vinho em novos dados CSV.

---

## 📋 Pré-requisitos

Seu CSV de novos dados **DEVE** conter exatamente estas colunas (na ordem que quiser):

- `fixed acidity`
- `volatile acidity`
- `citric acid`
- `residual sugar`
- `chlorides`
- `free sulfur dioxide`
- `total sulfur dioxide`
- `density`
- `pH`
- `sulphates`
- `alcohol`

> ⚠️ **Importante**: Os nomes das colunas devem ser exatamente iguais aos do dataset original!

---

## 🚀 Como Usar

### **Opção 1: Uso Básico (Treina o modelo toda vez)**

```bash
python predict_new_data.py --input novos_dados.csv --model mlp --output predicoes.csv
```

**Parâmetros:**
- `--input` ou `-i`: Caminho para o CSV com novos dados (obrigatório)
- `--model` ou `-m`: Tipo de modelo (`mlp`, `svm`, ou `rf`) - padrão: `mlp`
- `--output` ou `-o`: Caminho para salvar as previsões (opcional)

**O que acontece:**
1. Carrega as configurações de pré-processamento (`best_preprocessing_config_mlp.json`)
2. Carrega os hiperparâmetros otimizados (`best_params_mlp.json`)
3. Treina o modelo com os dados originais (`wine_quality.csv`)
4. Aplica o mesmo pré-processamento aos novos dados
5. Faz as previsões
6. Salva os resultados (se `--output` foi especificado)

---

### **Opção 2: Salvar o Modelo Treinado (Recomendado)**

Se você vai fazer previsões várias vezes, é melhor salvar o modelo treinado:

```bash
# 1. Treinar e salvar o modelo
python predict_new_data.py \
    --input novos_dados.csv \
    --model mlp \
    --save-model modelo_mlp.pkl \
    --output predicoes.csv
```

Depois, você pode reutilizar o modelo salvo:

```bash
# 2. Usar o modelo salvo (muito mais rápido!)
python predict_new_data.py \
    --input outros_novos_dados.csv \
    --load-model modelo_mlp.pkl \
    --output novas_predicoes.csv
```

**Vantagens:**
- ✅ Muito mais rápido (não precisa treinar novamente)
- ✅ Garante que está usando exatamente o mesmo modelo
- ✅ Ideal para produção

---

## 📊 Formato do Resultado

O arquivo de saída conterá:

1. **Todas as colunas originais** do seu CSV de entrada
2. **`predicted_quality`**: A qualidade prevista (3-9)
3. **`probability_class_X`**: Probabilidade para cada classe de qualidade
4. **`confidence`**: Confiança da previsão (0-1)

### Exemplo de saída:

| fixed acidity | volatile acidity | ... | alcohol | **predicted_quality** | **probability_class_5** | **probability_class_6** | **confidence** |
|---------------|------------------|-----|---------|-----------------------|-------------------------|-------------------------|----------------|
| 7.4           | 0.7              | ... | 9.4     | 5                     | 0.65                    | 0.30                    | 0.65           |
| 7.8           | 0.88             | ... | 9.8     | 6                     | 0.25                    | 0.70                    | 0.70           |

---

## 🎯 Exemplos Práticos

### Exemplo 1: Prever com MLP

```bash
python predict_new_data.py \
    --input exemplo_novos_dados.csv \
    --model mlp \
    --output predicoes_mlp.csv
```

### Exemplo 2: Prever com Random Forest

```bash
python predict_new_data.py \
    --input exemplo_novos_dados.csv \
    --model rf \
    --output predicoes_rf.csv
```

### Exemplo 3: Prever com SVM

```bash
python predict_new_data.py \
    --input exemplo_novos_dados.csv \
    --model svm \
    --output predicoes_svm.csv
```

### Exemplo 4: Workflow Completo (Treinar → Salvar → Reutilizar)

```bash
# Passo 1: Treinar e salvar
python predict_new_data.py \
    --input lote1.csv \
    --model mlp \
    --save-model mlp_production.pkl \
    --output predicoes_lote1.csv

# Passo 2: Reutilizar para novos lotes
python predict_new_data.py \
    --input lote2.csv \
    --load-model mlp_production.pkl \
    --output predicoes_lote2.csv

python predict_new_data.py \
    --input lote3.csv \
    --load-model mlp_production.pkl \
    --output predicoes_lote3.csv
```

---

## 🔍 Interpretando os Resultados

### Confiança (Confidence)

- **0.8 - 1.0**: Alta confiança - previsão muito confiável
- **0.6 - 0.8**: Confiança média - previsão razoável
- **< 0.6**: Baixa confiança - previsão incerta

### Qualidade Prevista

- **3-4**: Qualidade baixa
- **5-6**: Qualidade média
- **7-9**: Qualidade alta

---

## ⚙️ Pré-processamento Aplicado

O script aplica **automaticamente** o mesmo pré-processamento usado no treinamento:

1. ✅ **Escalonamento** (StandardScaler, MinMaxScaler, ou RobustScaler)
2. ✅ **Criação de novas features** (se configurado):
   - `total_acidity` = fixed acidity + volatile acidity
   - `free_sulfur_ratio` = free sulfur dioxide / total sulfur dioxide
   - `alcohol_density` = alcohol / density
3. ✅ **Transformações** (PCA, se aplicável)

> 💡 **Nota**: Duplicatas e outliers são tratados apenas nos dados de treino, não nos novos dados.

---

## 🐍 Usando no Python (Programaticamente)

Se preferir usar o script dentro do seu próprio código Python:

```python
from predict_new_data import WineQualityPredictor

# Criar preditor
predictor = WineQualityPredictor(model_type='mlp')

# Carregar configurações
predictor.load_configs()

# Treinar modelo
predictor.train_model()

# Salvar modelo (opcional)
predictor.save_model('meu_modelo.pkl')

# Fazer previsões
results = predictor.predict('novos_dados.csv', 'predicoes.csv')

# Acessar resultados
print(results[['predicted_quality', 'confidence']].head())
```

Ou carregar um modelo já treinado:

```python
from predict_new_data import WineQualityPredictor

# Criar preditor
predictor = WineQualityPredictor(model_type='mlp')

# Carregar modelo salvo
predictor.load_model('meu_modelo.pkl')

# Fazer previsões
results = predictor.predict('novos_dados.csv', 'predicoes.csv')
```

---

## ❓ Troubleshooting

### Erro: "Colunas faltando no CSV"

**Problema**: Seu CSV não tem todas as colunas necessárias.

**Solução**: Verifique se o CSV tem exatamente estas 11 colunas:
- fixed acidity, volatile acidity, citric acid, residual sugar, chlorides
- free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol

### Erro: "Arquivo best_preprocessing_config_X.json não encontrado"

**Problema**: Os arquivos de configuração não estão no diretório.

**Solução**: Execute o script no mesmo diretório onde estão os arquivos:
- `best_preprocessing_config_mlp.json`
- `best_params_mlp.json`
- `wine_quality.csv`

### Erro: "Modelo não encontrado"

**Problema**: Tentou carregar um modelo que não existe.

**Solução**: Primeiro treine e salve o modelo, ou não use `--load-model`.

---

## 📝 Notas Importantes

1. **Consistência**: O script garante que o mesmo pré-processamento usado no treino seja aplicado aos novos dados
2. **Modelos disponíveis**: MLP, SVM, Random Forest
3. **Probabilidades**: Você recebe não só a previsão, mas também a confiança
4. **Reutilização**: Salve o modelo treinado para fazer previsões mais rápidas no futuro

---

## 🎓 Exemplo Completo

Veja o arquivo `exemplo_novos_dados.csv` para um exemplo de formato correto.

Para testar:

```bash
python predict_new_data.py \
    --input exemplo_novos_dados.csv \
    --model mlp \
    --output teste_predicoes.csv
```

---

**Criado para o projeto Wine Quality Classification** 🍷
