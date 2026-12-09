import numpy as np
import pytest


# Função que verifica a matriz de confusão em um caso conhecido (linhas = real, colunas = previsto).
def test_matriz_de_confusao(nb):

    y_real = np.array([0, 0, 0, 1, 1, 1, 1])
    y_previsto = np.array([0, 0, 1, 1, 1, 1, 0])

    matriz = nb["calcular_matriz_confusao"](y_real, y_previsto, 2)

    assert np.array_equal(matriz, np.array([[2, 1], [1, 3]]))


# Função que verifica que a soma da matriz é a quantidade de amostras.
def test_matriz_de_confusao_soma(nb):

    y_real = np.array([0, 1, 2, 2, 1, 0])
    y_previsto = np.array([0, 2, 2, 1, 1, 0])

    matriz = nb["calcular_matriz_confusao"](y_real, y_previsto, 3)

    assert matriz.shape == (3, 3)
    assert matriz.sum() == 6
    assert np.trace(matriz) == 4


# Função que verifica as métricas calculadas à mão para a matriz [[2, 1], [1, 3]].
def test_metricas_caso_conhecido(nb):

    matriz = np.array([[2, 1], [1, 3]])

    metricas = nb["calcular_metricas"](matriz, 1)

    assert metricas["acuracia"] == pytest.approx(5 / 7)
    assert metricas["precisao"] == pytest.approx(3 / 4)
    assert metricas["revocacao"] == pytest.approx(3 / 4)
    assert metricas["especificidade"] == pytest.approx(2 / 3)
    assert metricas["f1"] == pytest.approx(3 / 4)


# Função que verifica que o F1 é a média harmônica entre precisão e revocação.
def test_f1_media_harmonica(nb):

    matriz = np.array([[50, 10], [30, 10]])

    metricas = nb["calcular_metricas"](matriz, 1)

    precisao = metricas["precisao"]
    revocacao = metricas["revocacao"]

    assert precisao == pytest.approx(10 / 20)
    assert revocacao == pytest.approx(10 / 40)
    assert metricas["f1"] == pytest.approx(2 * precisao * revocacao / (precisao + revocacao))


# Função que verifica que denominadores zero não geram erro.
def test_metricas_com_denominador_zero(nb):

    # Nenhuma previsão positiva e nenhuma amostra positiva.
    matriz = np.array([[5, 0], [0, 0]])

    metricas = nb["calcular_metricas"](matriz, 1)

    assert metricas["precisao"] == 0.0
    assert metricas["revocacao"] == 0.0
    assert metricas["f1"] == 0.0
    assert metricas["acuracia"] == 1.0


# Função que verifica as métricas de um modelo perfeito.
def test_metricas_modelo_perfeito(nb):

    metricas = nb["calcular_metricas"](np.array([[4, 0], [0, 6]]), 1)

    for nome in ["acuracia", "precisao", "revocacao", "especificidade", "f1"]:

        assert metricas[nome] == 1.0


# Função que verifica que o baseline responde a classe mais frequente do treino.
def test_baseline(nb):

    y_treino = np.array([0, 0, 0, 1])
    y_teste = np.array([0, 1, 0, 0])

    assert nb["calcular_baseline"](y_treino, y_teste) == pytest.approx(0.75)


# Função que verifica o baseline da base (cerca de 63% de benignos).
def test_baseline_da_base(nb, dados):

    assert nb["calcular_baseline"](dados["y_treino"], dados["y_teste"]) == pytest.approx(0.6283, abs=0.001)


# Função que verifica que avaliar_modelo é coerente com os dados do notebook.
def test_avaliar_modelo(nb, dados):

    gerador = np.random.default_rng(0)

    pesos, vieses = nb["inicializar_parametros"]([30, 4, 2], gerador)

    matriz, metricas = nb["avaliar_modelo"](pesos, vieses, dados["X_teste"], dados["y_teste"], 2, 1)

    assert matriz.sum() == 113
    assert metricas["acuracia"] == pytest.approx(np.trace(matriz) / 113)
    assert set(metricas) == {"acuracia", "precisao", "revocacao", "especificidade", "f1", "perda"}
    assert metricas["perda"] > 0.0
