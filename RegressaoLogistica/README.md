# Regressão Logística do Zero

Implementação do algoritmo de **Regressão Logística** em Python (usando apenas `NumPy` para a modelagem), com suporte a classificação binária e multiclasse (*One-vs-Rest*), regularização L2 e validação cruzada estratificada.

## Funcionalidades

- **Modelo do zero:** Gradiente descendente com função sigmoide e regularização L2.
- **Pré-processamento:** Padronização (Z-score) e tratamento de zeros inválidos pela mediana, ajustados apenas nos dados de treino para evitar vazamento de dados (*data leakage*).
- **Avaliação:** Divisão estratificada (80/20), validação cruzada *5-Fold* estratificada e cálculo de Acurácia, Precisão, Recall, F1-Score e Matriz de Confusão.
- **Visualização:** Geração automática de gráficos de curva de perda (*Log-Loss*) e matriz de confusão salvos na pasta `graficos/`.

## Bases de Dados Utilizadas

O script avalia o modelo em três bases clássicas (esperadas na pasta `dados/`):
1. **Breast Cancer Wisconsin** (`dados/breast_cancer.csv`) — Binária
2. **Pima Indians Diabetes** (`dados/diabetes.csv`) — Binária
3. **Iris** (`dados/iris.csv`) — Multiclasse (OvR)

## Como Executar

1. Instale as dependências necessárias:
```bash
pip install numpy pandas matplotlib
```

2. Certifique-se de que os arquivos CSV estão na pasta `dados/` e execute o script:
```bash
python regressao_logistica.py
```

3. Os resultados das métricas serão exibidos no terminal e os gráficos serão salvos em `graficos/`.
