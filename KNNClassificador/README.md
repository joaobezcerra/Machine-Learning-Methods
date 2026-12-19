# KNN Classificador

Este projeto usa o algoritmo KNN em linguagem Python para classificar flores da base Iris.

## Base de dados

Foi utilizada a base Iris, disponível no [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris).

Ela possui 150 registros de flores, divididos em três espécies: Iris-setosa, Iris-versicolor e Iris-virginica. Cada registro contém quatro medidas, em centímetros: comprimento e largura da sépala, e comprimento e largura da pétala.

O programa usa essas quatro medidas para prever a espécie da flor.

## Como executar

Deixe os arquivos `knn_iris.py` e `iris_teste.csv` na mesma pasta. No terminal, instale as bibliotecas:

```bash
pip install numpy pandas matplotlib
```

Depois, execute:

```bash
python knn_iris.py
```

O programa separa os dados em 80% para treinamento e 20% para teste. Ele usa os 5 vizinhos mais próximos para fazer cada classificação e apresenta as métricas e a matriz de confusão. Também gera um gráfico e salva as previsões no arquivo `resultado_knn.csv`.

## Arquivos

- `knn_iris.py`: código do classificador.
- `iris_teste.csv`: base de dados Iris.
- `resultado_knn.csv`: resultados gerados pelo programa.
