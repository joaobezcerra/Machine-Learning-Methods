# Métodos de Machine Learning Implementados do Zero

Trabalho de implementação de métodos de Machine Learning do zero, utilizando apenas NumPy, pandas e matplotlib.

## Integrantes

- **João Gabriel de Morais Bezerra** — [@joaobezcerra](https://github.com/joaobezcerra)
- **Gustavo Leão Pontes Nunes** — [@Gustavolpn](https://github.com/Gustavolpn)
- **João Pedro Pedroso Biffe Lopes** — [@JP-Pedroso](https://github.com/JP-Pedroso)
- **Yan Felipe Dutra Martins** — [@YanDutrx](https://github.com/YanDutrx)
- **Nathan Alves da Cruz Silveira** — [@Nathanzao](https://github.com/Nathanzao)
- **Lucas Henrique Gregorio** — [@mrrobot378](https://github.com/mrrobot378)
- **Nicolas da Silva** — [@NicolasDCB](https://github.com/NicolasDCB)
- **Andressa Yida** — [@and-yida](https://github.com/and-yida)


## Objetivo

Implementar em Python os principais métodos de Machine Learning sem o uso de bibliotecas de ML, aplicá-los em bases públicas e apresentar as métricas e as análises dos resultados.

## Restrições

A implementação utiliza apenas as seguintes bibliotecas:

- **NumPy:** operações numéricas e geração de números aleatórios.
- **pandas:** leitura e organização dos dados e dos resultados.
- **matplotlib:** gráficos e visualizações.

## Métodos

| Método | Pasta | Situação |
|--------|-------|----------|
| Árvore de Decisão | [`ArvoreDecisao`](ArvoreDecisao) | Concluído |
| Regressão Logística | [`RegressaoLogistica`](RegressaoLogistica) | Concluído |
| K-Means | [`KMeans`](KMeans) | Concluído |
| KNN Classificador | [`KNNClassificador`](KNNClassificador) | Concluído |
| KNN Regressor | `knn_regressor` | A fazer |
| Redes Neurais | [`redes_neurais`](redes_neurais) | Concluído |

Cada método possui o seu próprio notebook, README e testes dentro da pasta correspondente. As bases de dados ficam na pasta `dados`.

## Bases de dados

| Base | Arquivo | Usada em |
|------|---------|----------|
| Breast Cancer Wisconsin (Diagnostic) | `dados/breast_cancer_wisconsin.csv` | Redes Neurais |
| Iris | `dados/iris.csv` | Redes Neurais, KMeans e KNN Classificador |
| Breast Cancer | `dados/breast_cancer.csv` | Regressão Logística |
| Diabetes | `dados/diabetes.csv` | Regressão Logística |
