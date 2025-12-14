# 🍷 Resumo: Como Fazer Previsões

## ✅ Solução Criada

Criei **3 arquivos** para você fazer previsões com novos dados CSV:

### 1. **`predict_new_data.py`** - Script Principal
   - Script completo e profissional
   - Suporta todos os 3 modelos (MLP, SVM, RF)
   - Permite salvar/carregar modelos treinados
   - Muitas opções de configuração

### 2. **`quick_predict.py`** - Script Rápido ⚡
   - Uso super simples
   - Apenas 1 comando
   - Usa MLP por padrão

### 3. **`GUIA_PREDICOES.md`** - Documentação Completa
   - Guia detalhado em português
   - Exemplos práticos
   - Troubleshooting

---

## 🚀 Uso Rápido (Recomendado)

Para fazer previsões rapidamente:

```bash
python3 quick_predict.py novos_dados.csv
```

Isso vai:
- ✅ Treinar o modelo MLP com suas configurações otimizadas
- ✅ Fazer previsões nos novos dados
- ✅ Salvar em `novos_dados_predicoes.csv`
- ✅ Mostrar um resumo na tela

---

## 🎯 Uso Avançado

### Escolher modelo diferente:

```bash
# MLP (padrão)
python3 predict_new_data.py --input dados.csv --model mlp --output predicoes.csv

# Random Forest
python3 predict_new_data.py --input dados.csv --model rf --output predicoes.csv

# SVM
python3 predict_new_data.py --input dados.csv --model svm --output predicoes.csv
```

### Salvar modelo para reutilizar:

```bash
# 1. Treinar e salvar
python3 predict_new_data.py \
    --input dados.csv \
    --model mlp \
    --save-model modelo.pkl \
    --output predicoes.csv

# 2. Reutilizar (muito mais rápido!)
python3 predict_new_data.py \
    --input novos_dados.csv \
    --load-model modelo.pkl \
    --output novas_predicoes.csv
```

---

## 📋 Formato do CSV de Entrada

Seu CSV **DEVE** ter estas 11 colunas:

```
fixed acidity,volatile acidity,citric acid,residual sugar,chlorides,
free sulfur dioxide,total sulfur dioxide,density,pH,sulphates,alcohol
```

Veja `exemplo_novos_dados.csv` para um exemplo.

---

## 📊 Formato do Resultado

O arquivo de saída terá:

| Coluna | Descrição |
|--------|-----------|
| *(colunas originais)* | Todos os dados de entrada |
| `predicted_quality` | Qualidade prevista (3-9) |
| `probability_class_X` | Probabilidade para cada classe |
| `confidence` | Confiança da previsão (0-1) |

---

## ✅ Teste Realizado

Testei o script com `exemplo_novos_dados.csv`:

```
✓ 5 amostras processadas
✓ Previsões: 4x qualidade 5, 1x qualidade 6
✓ Confiança média: 97%
✓ Resultados salvos em teste_predicoes.csv
```

---

## 🔑 Pontos Importantes

1. **Pré-processamento automático**: O script aplica automaticamente:
   - Escalonamento (StandardScaler)
   - Criação de features (`total_acidity`, `free_sulfur_ratio`, `alcohol_density`)
   - Mesmas transformações do treino

2. **Configurações otimizadas**: Usa os parâmetros dos arquivos JSON:
   - `best_preprocessing_config_mlp.json`
   - `best_params_mlp.json`

3. **Confiança**: Cada previsão vem com um score de confiança (0-1)

---

## 📚 Documentação

Para mais detalhes, veja:
- **`GUIA_PREDICOES.md`** - Guia completo com todos os exemplos

---

## 🎓 Exemplo Completo

```bash
# Fazer previsões rápidas
python3 quick_predict.py exemplo_novos_dados.csv

# Ou com mais controle
python3 predict_new_data.py \
    --input exemplo_novos_dados.csv \
    --model mlp \
    --output minhas_predicoes.csv
```

---

**Pronto para usar! 🎉**
