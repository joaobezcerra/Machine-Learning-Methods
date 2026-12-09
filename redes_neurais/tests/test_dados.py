import numpy as np
import pytest


# Função que verifica o formato da base carregada e a codificação do diagnóstico.
def test_carregar_base(dados):

    assert dados["X"].shape == (569, 30)
    assert dados["X"].dtype == np.float64
    assert len(dados["nomes"]) == 30
    assert dados["rotulos"] == ["benigno", "maligno"]

    assert set(np.unique(dados["y"])) == {0, 1}
    assert int(np.sum(dados["y"] == 0)) == 357
    assert int(np.sum(dados["y"] == 1)) == 212


# Função que verifica que a base não possui valores ausentes.
def test_base_sem_valores_ausentes(dados):

    assert not np.isnan(dados["X"]).any()


# Função que verifica o tamanho dos três conjuntos e que eles cobrem toda a base.
def test_tamanho_dos_conjuntos(dados):

    qtd_treino = len(dados["y_treino"])
    qtd_validacao = len(dados["y_validacao"])
    qtd_teste = len(dados["y_teste"])

    assert qtd_validacao == 113
    assert qtd_teste == 113
    assert qtd_treino + qtd_validacao + qtd_teste == 569


# Função que verifica que a divisão mantém a proporção de cada classe.
def test_divisao_estratificada(dados):

    proporcao_base = np.mean(dados["y"])

    for conjunto in ["y_treino", "y_validacao", "y_teste"]:

        assert np.mean(dados[conjunto]) == pytest.approx(proporcao_base, abs=0.02)


# Função que verifica que nenhuma amostra aparece em mais de um conjunto.
def test_divisao_sem_sobreposicao(nb):

    X = np.arange(100, dtype=np.float64).reshape(100, 1)
    y = np.array([0] * 60 + [1] * 40)

    gerador = np.random.default_rng(1)

    X_treino, y_treino, X_validacao, y_validacao, X_teste, y_teste = nb["dividir_base"](X, y, 0.2, 0.2, gerador)

    valores_treino = set(X_treino[:, 0])
    valores_validacao = set(X_validacao[:, 0])
    valores_teste = set(X_teste[:, 0])

    assert valores_treino.isdisjoint(valores_validacao)
    assert valores_treino.isdisjoint(valores_teste)
    assert valores_validacao.isdisjoint(valores_teste)

    assert len(valores_treino | valores_validacao | valores_teste) == 100


# Função que verifica que o rótulo continua associado à sua amostra após a divisão.
def test_divisao_preserva_rotulos(nb):

    X = np.arange(100, dtype=np.float64).reshape(100, 1)
    y = (X[:, 0] >= 60).astype(int)

    gerador = np.random.default_rng(3)

    X_treino, y_treino, _, _, _, _ = nb["dividir_base"](X, y, 0.2, 0.2, gerador)

    assert np.array_equal(y_treino, (X_treino[:, 0] >= 60).astype(int))


# Função que verifica que a mesma semente produz a mesma divisão.
def test_divisao_reprodutivel(nb, dados):

    resultado_a = nb["dividir_base"](dados["X"], dados["y"], 0.2, 0.2, np.random.default_rng(7))
    resultado_b = nb["dividir_base"](dados["X"], dados["y"], 0.2, 0.2, np.random.default_rng(7))

    for parte_a, parte_b in zip(resultado_a, resultado_b):

        assert np.array_equal(parte_a, parte_b)


# Função que verifica que o treino padronizado tem média 0 e desvio 1.
def test_padronizar_treino(dados):

    assert np.allclose(dados["X_treino"].mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(dados["X_treino"].std(axis=0), 1.0, atol=1e-9)


# Função que verifica que validação e teste usam a média e o desvio do treino.
def test_padronizar_usa_estatisticas_do_treino(nb):

    X_treino = np.array([[1.0], [3.0]])
    X_validacao = np.array([[5.0]])
    X_teste = np.array([[2.0]])

    treino_p, validacao_p, teste_p = nb["padronizar"](X_treino, X_validacao, X_teste)

    # Média 2 e desvio 1 no treino.
    assert validacao_p[0, 0] == pytest.approx(3.0)
    assert teste_p[0, 0] == pytest.approx(0.0)


# Função que verifica que uma característica constante não gera divisão por zero.
def test_padronizar_caracteristica_constante(nb):

    X_treino = np.array([[4.0, 1.0], [4.0, 3.0]])

    treino_p, validacao_p, teste_p = nb["padronizar"](X_treino, X_treino, X_treino)

    assert np.isfinite(treino_p).all()
    assert np.allclose(treino_p[:, 0], 0.0)


# Função que verifica a codificação one-hot.
def test_codificar_one_hot(nb):

    resultado = nb["codificar_one_hot"](np.array([0, 1, 1, 0]), 2)

    esperado = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])

    assert np.array_equal(resultado, esperado)


# Função que verifica o formato da Iris e a codificação das espécies.
def test_carregar_iris(dados_iris):

    assert dados_iris["X"].shape == (150, 4)
    assert dados_iris["rotulos"] == ["setosa", "versicolor", "virginica"]
    assert dados_iris["qtd_classes"] == 3
    assert dados_iris["classe_positiva"] is None

    for classe in range(3):

        assert int(np.sum(dados_iris["y"] == classe)) == 50


# Função que verifica a divisão estratificada da Iris (cada conjunto tem as três espécies na mesma proporção).
def test_divisao_da_iris(dados_iris):

    assert len(dados_iris["y_treino"]) == 90
    assert len(dados_iris["y_validacao"]) == 30
    assert len(dados_iris["y_teste"]) == 30

    for conjunto, qtd_por_classe in [("y_treino", 30), ("y_validacao", 10), ("y_teste", 10)]:

        for classe in range(3):

            assert int(np.sum(dados_iris[conjunto] == classe)) == qtd_por_classe


# Função que verifica a padronização do treino da Iris.
def test_padronizacao_da_iris(dados_iris):

    assert np.allclose(dados_iris["X_treino"].mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(dados_iris["X_treino"].std(axis=0), 1.0, atol=1e-9)


# Função que verifica a codificação one-hot com três classes.
def test_codificar_one_hot_tres_classes(nb):

    resultado = nb["codificar_one_hot"](np.array([2, 0, 1]), 3)

    assert np.array_equal(resultado, np.eye(3)[[2, 0, 1]])
