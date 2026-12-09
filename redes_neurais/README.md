# Rede Neural (MLP) em Duas Bases de Dados: Câncer de Mama e Iris

Trabalho de implementação de métodos de Machine Learning do zero, utilizando apenas NumPy, pandas e matplotlib.

## Integrantes

- **João Gabriel de Morais Bezerra** — [@joaobezcerra](https://github.com/joaobezcerra)
- **Gustavo** — [@Gustavolpn](https://github.com/Gustavolpn)
- **João Pedro Pedroso** — [@JP-Pedroso](https://github.com/JP-Pedroso)
- **Yan Dutra** — [@YanDutrx](https://github.com/YanDutrx)

## Objetivo

Implementar do zero uma rede neural artificial do tipo Perceptron Multicamadas (MLP), treinada com retropropagação e gradiente descendente em mini-lotes, e aplicá-la a duas bases públicas: diagnóstico de câncer de mama (duas classes) e Iris (três classes). Analisar a influência da taxa de aprendizado e da quantidade de neurônios da camada oculta, considerando diferentes sementes aleatórias, e comparar o comportamento da rede nas duas bases.

## Bases de dados

### Breast Cancer Wisconsin (Diagnostic)

Base do repositório de Machine Learning da UCI. Ela possui 569 amostras e 30 características numéricas calculadas a partir de imagens de núcleos celulares (média, erro padrão e pior valor de 10 medidas).

| Diagnóstico | Quantidade | Classe |
|-------------|------------|--------|
| Benigno | 357 | 0 |
| Maligno | 212 | 1 |

A classe positiva é o diagnóstico maligno. O arquivo `dados/breast_cancer_wisconsin.csv` contém a base sem valores ausentes, com as colunas renomeadas para o português.

### Iris

Base clássica, também disponível no repositório da UCI, com 150 amostras de flores e 4 características numéricas (comprimento e largura da sépala e da pétala, em centímetros). O arquivo `dados/iris.csv` contém a base sem valores ausentes, com as colunas renomeadas para o português.

| Espécie | Quantidade | Classe |
|---------|------------|--------|
| Setosa | 50 | 0 |
| Versicolor | 50 | 1 |
| Virginica | 50 | 2 |

Por ser um problema multiclasse, as métricas da Iris são calculadas pela média macro entre as três espécies, ou seja, a média simples das métricas de cada classe.

## Algoritmo

A rede é totalmente conectada, com a seguinte estrutura:

- Entrada com as características padronizadas por z-score (30 no Breast Cancer e 4 na Iris).
- Uma camada oculta com ativação ReLU.
- Saída com um neurônio por classe (2 no Breast Cancer e 3 na Iris) e ativação softmax.
- Inicialização de He para os pesos e vieses iniciais em zero.
- Entropia cruzada como função de perda.
- Retropropagação para o cálculo dos gradientes.
- Gradiente descendente em mini-lotes de 32 amostras.

A correção da retropropagação é verificada comparando seus gradientes com os gradientes numéricos (diferenças finitas centrais). A diferença relativa obtida é da ordem de `1e-9` nas duas bases.

## Tecnologias

A implementação utiliza Python com as seguintes bibliotecas:

- **NumPy:** operações matriciais e geração de números aleatórios.
- **pandas:** leitura da base e organização dos resultados.
- **matplotlib:** gráficos e visualização.

O notebook deve ser executado em um ambiente compatível com Jupyter. Nenhuma biblioteca de Machine Learning é utilizada.

## Como executar

1. Abra o arquivo `redes_neurais.ipynb` no Jupyter ou no VSCode com suporte a notebooks.
2. Selecione um kernel Python.
3. Execute a célula de instalação das bibliotecas, caso necessário:

   ```python
   %pip install matplotlib numpy pandas
   ```

4. Execute todas as células em ordem, do início ao fim.

O notebook deve ser executado a partir da pasta `redes_neurais`, pois lê as bases em `../dados`. A execução principal repete o procedimento nas duas bases: realiza as comparações de parâmetros, apresenta as tabelas e os gráficos e avalia os modelos finais no teste. Ao final, compara os resultados das duas bases.

## Testes

A pasta `tests` contém testes automatizados, escritos com `pytest`, que validam as funções do notebook sem modificá-lo. As funções são carregadas diretamente do arquivo `redes_neurais.ipynb`, e os parâmetros são lidos da execução principal.

1. Instale as bibliotecas:

   ```bash
   pip install matplotlib numpy pandas pytest
   ```

2. Execute todos os testes dentro da pasta `redes_neurais`:

   ```bash
   python -m pytest
   ```

3. Para pular os testes que reproduzem os experimentos completos, execute:

   ```bash
   python -m pytest -m "not lento"
   ```

Os testes estão organizados em quatro arquivos, cobrindo as duas bases:

- **test_dados.py:** leitura das bases, divisão estratificada sem sobreposição, padronização com as estatísticas do treino e codificação one-hot.
- **test_rede.py:** inicialização, ReLU, softmax, propagação direta, perda, verificação do gradiente, atualização dos parâmetros e treinamento (histórico, reprodutibilidade e comparação com o classificador de referência).
- **test_metricas.py:** matriz de confusão, acurácia, precisão, revocação, especificidade e F1 em casos calculados à mão, média macro para três classes e o classificador de referência.
- **test_experimentos.py:** resumo dos resultados, gráficos e reprodução dos experimentos, comparando os resultados com a saída salva no notebook e com as tabelas deste README.

## Experimentos

Em cada base, foram realizadas duas comparações:

| Comparação | Valores testados | Configuração fixa |
|------------|------------------|-------------------|
| Taxa de aprendizado | 0,001; 0,01; 0,05; 0,1 | 8 neurônios ocultos |
| Quantidade de neurônios | 2; 4; 8; 16 | Alpha = 0,05 |

Configurações comuns:

- Divisão estratificada: 60% treino, 20% validação e 20% teste. Breast Cancer: 343, 113 e 113 amostras. Iris: 90, 30 e 30 amostras.
- Semente da divisão: `42`.
- Épocas: `100`.
- Tamanho do mini-lote: `32`.
- Sementes de treinamento: `42`, `43` e `44`.

As comparações usam apenas o conjunto de validação. Em cada base, a configuração com maior acurácia média de validação é avaliada no teste. Os resultados das duas bases são então comparados por gráficos de acurácia de validação para cada valor de alpha e de neurônios.

## Resultados

### Breast Cancer

#### Comparação de alpha

| Alpha | Acurácia de treino | Acurácia de validação | Revocação | F1 |
|-------|-------------------|----------------------|-----------|----|
| 0,001 | 93,68% | 89,09% ± 1,84 | 85,71% | 85,30% |
| 0,01 | 99,03% | 92,92% ± 0,88 | 90,48% | 90,47% |
| 0,05 | 99,51% | 93,51% ± 1,02 | 92,06% | 91,34% |
| 0,1 | 99,51% | 94,40% ± 1,02 | 93,65% | 92,55% |

#### Comparação de neurônios

| Neurônios | Acurácia de treino | Acurácia de validação | Revocação | F1 |
|-----------|-------------------|----------------------|-----------|----|
| 2 | 99,13% | 94,10% ± 1,35 | 92,06% | 92,05% |
| 4 | 99,42% | 94,10% ± 0,51 | 90,48% | 91,94% |
| 8 | 99,51% | 93,51% ± 1,02 | 92,06% | 91,34% |
| 16 | 99,42% | 94,10% ± 0,51 | 92,06% | 92,06% |

#### Avaliação no teste

A configuração escolhida pela validação foi alpha = `0.1` e 2 neurônios, treinada com as três sementes.

| Métrica | Média | Desvio padrão |
|---------|-------|---------------|
| Acurácia | 96,46% | 0,89 |
| Precisão | 93,21% | 2,12 |
| Revocação | 97,62% | 0,00 |
| Especificidade | 95,77% | 1,41 |
| F1 | 95,36% | 1,11 |

O classificador de referência, que sempre responde "benigno", obtém 62,83% de acurácia no teste. O modelo ilustrado, de semente `42`, obteve a matriz de confusão abaixo, com 109 acertos em 113 amostras.

| Real \ Previsto | Benigno | Maligno |
|-----------------|---------|---------|
| Benigno | 68 | 3 |
| Maligno | 1 | 41 |

### Iris

#### Comparação de alpha

| Alpha | Acurácia de treino | Acurácia de validação | Revocação macro | F1 macro |
|-------|-------------------|----------------------|-----------------|----------|
| 0,001 | 37,41% | 42,22% ± 7,70 | 42,22% | 34,98% |
| 0,01 | 85,19% | 81,11% ± 1,92 | 81,11% | 79,42% |
| 0,05 | 94,07% | 88,89% ± 5,09 | 88,89% | 88,75% |
| 0,1 | 96,30% | 93,33% ± 0,00 | 93,33% | 93,33% |

#### Comparação de neurônios

| Neurônios | Acurácia de treino | Acurácia de validação | Revocação macro | F1 macro |
|-----------|-------------------|----------------------|-----------------|----------|
| 2 | 84,07% | 81,11% ± 12,62 | 81,11% | 77,15% |
| 4 | 92,96% | 86,67% ± 5,77 | 86,67% | 86,39% |
| 8 | 94,07% | 88,89% ± 5,09 | 88,89% | 88,75% |
| 16 | 94,81% | 92,22% ± 1,92 | 92,22% | 92,19% |

#### Avaliação no teste

A configuração escolhida pela validação foi alpha = `0.1` e 16 neurônios, treinada com as três sementes.

| Métrica | Média | Desvio padrão |
|---------|-------|---------------|
| Acurácia | 97,78% | 1,92 |
| Precisão macro | 97,98% | 1,75 |
| Revocação macro | 97,78% | 1,92 |
| Especificidade macro | 98,89% | 0,96 |
| F1 macro | 97,77% | 1,93 |

O classificador de referência, que sempre responde a classe mais frequente, obtém 33,33% de acurácia no teste. O modelo ilustrado, de semente `42`, obteve a matriz de confusão abaixo, com 29 acertos em 30 amostras. O único erro foi uma virginica classificada como versicolor.

| Real \ Previsto | Setosa | Versicolor | Virginica |
|-----------------|--------|------------|-----------|
| Setosa | 10 | 0 | 0 |
| Versicolor | 0 | 10 | 0 |
| Virginica | 0 | 1 | 9 |

### Comparação entre as bases

| Base | Amostras | Classes | Referência | Acurácia no teste | Configuração escolhida |
|------|----------|---------|------------|-------------------|------------------------|
| Breast Cancer | 569 | 2 | 62,83% | 96,46% ± 0,89 | alpha 0,1 e 2 neurônios |
| Iris | 150 | 3 | 33,33% | 97,78% ± 1,92 | alpha 0,1 e 16 neurônios |

A taxa de aprendizado teve efeito muito maior na Iris: entre o menor e o maior alpha, a acurácia de validação variou 51,1 pontos percentuais, contra 5,3 no Breast Cancer. Como o número de épocas é o mesmo, a Iris recebe menos atualizações dos pesos (300 contra 1.100), e com alpha = 0,001 praticamente não aprendeu. A quantidade de neurônios quase não influenciou o Breast Cancer, mas na Iris a rede com 2 neurônios foi pior e mais instável. Os valores absolutos de acurácia não devem ser comparados diretamente, pois as bases têm tamanhos e classificadores de referência diferentes, e o teste da Iris tem apenas 30 amostras.

As médias e os desvios padrão são calculados entre as três sementes. O notebook apresenta os resultados individuais, os gráficos e a discussão dos experimentos.

## Limitações

Os experimentos utilizam uma única divisão dos dados, validações pequenas (113 amostras no Breast Cancer, em que uma amostra equivale a cerca de 0,9 ponto percentual, e 30 na Iris, em que equivale a 3,33), três sementes de treinamento, uma camada oculta, o mesmo número de épocas nas duas bases e uma grade pequena de parâmetros, com o melhor alpha na borda dessa grade. As conclusões se restringem às configurações testadas, sem garantir desempenho em outras bases ou em uso clínico.
