# K-Means do Zero

Implementação passo a passo do algoritmo de agrupamento **K-Means** (algoritmo de Lloyd) em Python utilizando `NumPy`, apresentada em formato de notebook Jupyter e aplicada à base de dados **Iris**.

## Etapas Implementadas

1. **Inicialização:** Escolha aleatória de $K$ pontos dos dados como centroides iniciais.
2. **Atribuição:** Cálculo da distância euclidiana de cada ponto até os centroides para alocá-lo no cluster mais próximo.
3. **Atualização:** Recálculo de cada centroide com base na média das coordenadas dos pontos do seu grupo.
4. **Convergência:** Repetição das etapas de atribuição e atualização até que os centroides parem de se mover ou atinjam o limite máximo de iterações.

## Aplicação e Visualização

O notebook aplica o modelo na base **Iris** (`iris.csv`) utilizando as variáveis numéricas (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`):

* **Pré-processamento:** Padronização dos dados (média $0$ e desvio padrão $1$).
* **Avaliação:** Exibição da quantidade de pontos por cluster e tabela cruzada (*crosstab*) comparando os clusters encontrados com as espécies reais.
* **Gráfico:** Gráfico de dispersão (*scatter plot*) destacando os grupos formados e a posição final de cada centroide.

## Como Executar

1. Instale as dependências necessárias:
```bash
pip install numpy pandas matplotlib jupyter
```

2. Certifique-se de que o arquivo `iris.csv` está no mesmo diretório do notebook.
3. Abra e execute as células no Jupyter Notebook ou Google Colab.
