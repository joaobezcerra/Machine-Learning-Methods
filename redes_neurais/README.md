# Rede Neural (MLP) para Diagnóstico de Câncer de Mama

Trabalho de implementação de métodos de Machine Learning do zero, utilizando apenas NumPy, pandas e matplotlib.

## Integrantes

- **João Gabriel de Morais Bezerra** — [@joaobezcerra](https://github.com/joaobezcerra)

## Objetivo

Implementar do zero uma rede neural artificial do tipo Perceptron Multicamadas (MLP), treinada com retropropagação e gradiente descendente em mini-lotes, e aplicá-la a uma base pública de diagnóstico de câncer de mama. Analisar a influência da taxa de aprendizado e da quantidade de neurônios da camada oculta, considerando diferentes sementes aleatórias.

## Base de dados

A base é a *Breast Cancer Wisconsin (Diagnostic)*, do repositório de Machine Learning da UCI. Ela possui 569 amostras e 30 características numéricas calculadas a partir de imagens de núcleos celulares (média, erro padrão e pior valor de 10 medidas).

| Diagnóstico | Quantidade | Classe |
|-------------|------------|--------|
| Benigno | 357 | 0 |
| Maligno | 212 | 1 |

A classe positiva é o diagnóstico maligno. O arquivo `dados/breast_cancer_wisconsin.csv` contém a base sem valores ausentes, com as colunas renomeadas para o português.

## Algoritmo

A rede é totalmente conectada, com a seguinte estrutura:

- Entrada com as 30 características padronizadas por z-score.
- Uma camada oculta com ativação ReLU.
- Saída com 2 neurônios e ativação softmax.
- Inicialização de He para os pesos e vieses iniciais em zero.
- Entropia cruzada como função de perda.
- Retropropagação para o cálculo dos gradientes.
- Gradiente descendente em mini-lotes de 32 amostras.

A correção da retropropagação é verificada comparando seus gradientes com os gradientes numéricos (diferenças finitas centrais). A diferença relativa obtida é da ordem de `1e-9`.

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

O notebook deve ser executado a partir da pasta `redes_neurais`, pois lê a base em `../dados`. A execução principal realiza as comparações de parâmetros, apresenta as tabelas e os gráficos e avalia os modelos finais no teste.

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

Os testes estão organizados em quatro arquivos:

- **test_dados.py:** leitura da base, divisão estratificada sem sobreposição, padronização com as estatísticas do treino e codificação one-hot.
- **test_rede.py:** inicialização, ReLU, softmax, propagação direta, perda, verificação do gradiente, atualização dos parâmetros e treinamento (histórico, reprodutibilidade e comparação com o classificador de referência).
- **test_metricas.py:** matriz de confusão, acurácia, precisão, revocação, especificidade e F1 em casos calculados à mão, e o classificador de referência.
- **test_experimentos.py:** resumo dos resultados, gráficos e reprodução dos experimentos, comparando os resultados com a saída salva no notebook e com as tabelas deste README.

## Experimentos

Foram realizadas duas comparações:

| Comparação | Valores testados | Configuração fixa |
|------------|------------------|-------------------|
| Taxa de aprendizado | 0,001; 0,01; 0,05; 0,1 | 8 neurônios ocultos |
| Quantidade de neurônios | 2; 4; 8; 16 | Alpha = 0,05 |

Configurações comuns:

- Divisão estratificada: 60% treino (343), 20% validação (113) e 20% teste (113).
- Semente da divisão: `42`.
- Épocas: `100`.
- Tamanho do mini-lote: `32`.
- Sementes de treinamento: `42`, `43` e `44`.

As comparações usam apenas o conjunto de validação. A configuração com maior acurácia média de validação é avaliada no teste.

## Resultados

### Comparação de alpha

| Alpha | Acurácia de treino | Acurácia de validação | Revocação | F1 |
|-------|-------------------|----------------------|-----------|----|
| 0,001 | 93,68% | 89,09% ± 1,84 | 85,71% | 85,30% |
| 0,01 | 99,03% | 92,92% ± 0,88 | 90,48% | 90,47% |
| 0,05 | 99,51% | 93,51% ± 1,02 | 92,06% | 91,34% |
| 0,1 | 99,51% | 94,40% ± 1,02 | 93,65% | 92,55% |

### Comparação de neurônios

| Neurônios | Acurácia de treino | Acurácia de validação | Revocação | F1 |
|-----------|-------------------|----------------------|-----------|----|
| 2 | 99,13% | 94,10% ± 1,35 | 92,06% | 92,05% |
| 4 | 99,42% | 94,10% ± 0,51 | 90,48% | 91,94% |
| 8 | 99,51% | 93,51% ± 1,02 | 92,06% | 91,34% |
| 16 | 99,42% | 94,10% ± 0,51 | 92,06% | 92,06% |

### Avaliação no teste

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

As médias e os desvios padrão são calculados entre as três sementes. O notebook apresenta os resultados individuais, os gráficos e a discussão dos experimentos.

## Limitações

Os experimentos utilizam uma única divisão dos dados, uma validação com 113 amostras (em que uma amostra equivale a cerca de 0,9 ponto percentual), três sementes de treinamento, uma camada oculta e uma grade pequena de parâmetros, com o melhor alpha na borda dessa grade. As conclusões se restringem às configurações testadas, sem garantir desempenho em outras bases ou em uso clínico.
