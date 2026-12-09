import numpy as np
import pytest


# Função que cria uma rede pequena e um lote de dados aleatórios com semente fixa.
def montar_rede(nb, tamanhos=(4, 3, 2), qtd_amostras=6, seed=0):

    gerador = np.random.default_rng(seed)

    pesos, vieses = nb["inicializar_parametros"](list(tamanhos), gerador)

    X = gerador.normal(size=(qtd_amostras, tamanhos[0]))

    y = gerador.integers(0, tamanhos[-1], size=qtd_amostras)

    y_one_hot = nb["codificar_one_hot"](y, tamanhos[-1])

    return pesos, vieses, X, y, y_one_hot


# Função que verifica o formato dos pesos e vieses e que os vieses começam em zero.
def test_inicializar_parametros(nb):

    pesos, vieses = nb["inicializar_parametros"]([30, 8, 2], np.random.default_rng(0))

    assert [p.shape for p in pesos] == [(30, 8), (8, 2)]
    assert [v.shape for v in vieses] == [(8,), (2,)]

    for vies in vieses:

        assert np.all(vies == 0.0)


# Função que verifica que a inicialização de He tem o desvio esperado.
def test_inicializacao_de_he(nb):

    pesos, _ = nb["inicializar_parametros"]([1000, 500, 2], np.random.default_rng(0))

    assert pesos[0].std() == pytest.approx(np.sqrt(2 / 1000), rel=0.05)
    assert abs(pesos[0].mean()) < 0.01


# Função que verifica que os pesos não são todos iguais (simetria quebrada)
# e que a mesma semente gera os mesmos pesos.
def test_inicializacao_reprodutivel(nb):

    pesos_a, _ = nb["inicializar_parametros"]([5, 4, 2], np.random.default_rng(1))
    pesos_b, _ = nb["inicializar_parametros"]([5, 4, 2], np.random.default_rng(1))
    pesos_c, _ = nb["inicializar_parametros"]([5, 4, 2], np.random.default_rng(2))

    assert len(np.unique(pesos_a[0])) > 1
    assert np.array_equal(pesos_a[0], pesos_b[0])
    assert not np.array_equal(pesos_a[0], pesos_c[0])


# Função que verifica a ReLU e a sua derivada.
def test_relu_e_derivada(nb):

    z = np.array([-2.0, 0.0, 3.5])

    assert np.array_equal(nb["relu"](z), np.array([0.0, 0.0, 3.5]))
    assert np.array_equal(nb["derivada_relu"](z), np.array([0.0, 0.0, 1.0]))


# Função que verifica que cada linha da softmax soma 1 e que a ordem dos valores é mantida.
def test_softmax_soma_um(nb):

    z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])

    resultado = nb["softmax"](z)

    assert np.allclose(resultado.sum(axis=1), 1.0)
    assert resultado[0, 2] > resultado[0, 1] > resultado[0, 0]
    assert np.allclose(resultado[1], 1 / 3)


# Função que verifica que a softmax não estoura com valores muito grandes
# e que somar uma constante não muda o resultado.
def test_softmax_estavel(nb):

    z = np.array([[1000.0, 1001.0]])

    resultado = nb["softmax"](z)

    assert np.isfinite(resultado).all()
    assert np.allclose(resultado, nb["softmax"](np.array([[0.0, 1.0]])))


# Função que verifica o formato das listas devolvidas pela propagação direta.
def test_propagacao_direta_formatos(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    ativacoes, pre_ativacoes = nb["propagacao_direta"](X, pesos, vieses)

    assert len(ativacoes) == 3
    assert len(pre_ativacoes) == 2
    assert ativacoes[0] is X
    assert ativacoes[1].shape == (6, 3)
    assert ativacoes[2].shape == (6, 2)
    assert np.all(ativacoes[1] >= 0.0)
    assert np.allclose(ativacoes[2].sum(axis=1), 1.0)


# Função que verifica que a saída coincide com o cálculo feito manualmente.
def test_propagacao_direta_calculo_manual(nb):

    pesos = [np.array([[1.0, -1.0]]), np.array([[1.0, 0.0], [0.0, 1.0]])]
    vieses = [np.array([0.0, 0.0]), np.array([0.0, 0.0])]

    X = np.array([[2.0]])

    ativacoes, _ = nb["propagacao_direta"](X, pesos, vieses)

    # Camada oculta: relu([2, -2]) = [2, 0]. Saída: softmax([2, 0]).
    assert np.allclose(ativacoes[1], [[2.0, 0.0]])
    assert np.allclose(ativacoes[2], nb["softmax"](np.array([[2.0, 0.0]])))


# Função que verifica a perda em casos conhecidos.
def test_perda(nb):

    y_one_hot = np.array([[1.0, 0.0], [0.0, 1.0]])

    perfeito = np.array([[1.0, 0.0], [0.0, 1.0]])
    uniforme = np.array([[0.5, 0.5], [0.5, 0.5]])
    errado = np.array([[0.0, 1.0], [1.0, 0.0]])

    assert nb["calcular_perda"](y_one_hot, perfeito) == pytest.approx(0.0, abs=1e-9)
    assert nb["calcular_perda"](y_one_hot, uniforme) == pytest.approx(np.log(2))
    assert nb["calcular_perda"](y_one_hot, errado) > 10.0


# Função que verifica que a perda continua finita mesmo com probabilidade zero.
def test_perda_com_probabilidade_zero(nb):

    y_one_hot = np.array([[1.0, 0.0]])

    assert np.isfinite(nb["calcular_perda"](y_one_hot, np.array([[0.0, 1.0]])))


# Função que verifica o formato dos gradientes.
def test_gradientes_formatos(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    ativacoes, pre_ativacoes = nb["propagacao_direta"](X, pesos, vieses)

    gradientes_pesos, gradientes_vieses = nb["propagacao_reversa"](y_one_hot, ativacoes, pre_ativacoes, pesos)

    assert [g.shape for g in gradientes_pesos] == [p.shape for p in pesos]
    assert [g.shape for g in gradientes_vieses] == [v.shape for v in vieses]


# Função que verifica que o gradiente da retropropagação bate com o numérico.
def test_verificacao_de_gradiente(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    assert nb["verificar_gradiente"](pesos, vieses, X, y_one_hot) < 1e-6


# Função que repete a verificação do gradiente com duas camadas ocultas.
def test_verificacao_de_gradiente_duas_camadas_ocultas(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb, tamanhos=(5, 4, 3, 2), qtd_amostras=8, seed=5)

    assert nb["verificar_gradiente"](pesos, vieses, X, y_one_hot) < 1e-6


# Função que verifica que verificar_gradiente devolve os parâmetros como estavam.
def test_verificacao_de_gradiente_nao_altera_parametros(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    copia_pesos = [p.copy() for p in pesos]

    nb["verificar_gradiente"](pesos, vieses, X, y_one_hot)

    for original, copia in zip(pesos, copia_pesos):

        assert np.array_equal(original, copia)


# Função que verifica que alpha igual a zero mantém os parâmetros.
def test_atualizar_parametros_com_alpha_zero(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    gradientes_pesos = [np.ones_like(p) for p in pesos]
    gradientes_vieses = [np.ones_like(v) for v in vieses]

    novos_pesos, novos_vieses = nb["atualizar_parametros"](pesos, vieses, gradientes_pesos, gradientes_vieses, 0.0)

    for antigo, novo in zip(pesos, novos_pesos):

        assert np.array_equal(antigo, novo)


# Função que verifica o passo do gradiente descendente e que as listas originais não são alteradas.
def test_atualizar_parametros_passo(nb):

    pesos = [np.array([[1.0, 2.0]])]
    vieses = [np.array([0.5, 0.5])]

    gradientes_pesos = [np.array([[1.0, -1.0]])]
    gradientes_vieses = [np.array([2.0, 0.0])]

    novos_pesos, novos_vieses = nb["atualizar_parametros"](pesos, vieses, gradientes_pesos, gradientes_vieses, 0.1)

    assert np.allclose(novos_pesos[0], [[0.9, 2.1]])
    assert np.allclose(novos_vieses[0], [0.3, 0.5])

    assert np.array_equal(pesos[0], [[1.0, 2.0]])
    assert np.array_equal(vieses[0], [0.5, 0.5])


# Função que verifica que um passo na direção oposta ao gradiente reduz a perda.
def test_passo_do_gradiente_reduz_a_perda(nb):

    pesos, vieses, X, y, y_one_hot = montar_rede(nb)

    ativacoes, pre_ativacoes = nb["propagacao_direta"](X, pesos, vieses)

    perda_antes = nb["calcular_perda"](y_one_hot, ativacoes[-1])

    gradientes_pesos, gradientes_vieses = nb["propagacao_reversa"](y_one_hot, ativacoes, pre_ativacoes, pesos)

    novos_pesos, novos_vieses = nb["atualizar_parametros"](pesos, vieses, gradientes_pesos, gradientes_vieses, 0.05)

    ativacoes_novas, _ = nb["propagacao_direta"](X, novos_pesos, novos_vieses)

    assert nb["calcular_perda"](y_one_hot, ativacoes_novas[-1]) < perda_antes


# Função que treina a rede com os dados do notebook, permitindo alterar os parâmetros em cada teste.
def treinar(nb, dados, tamanhos=(30, 4, 2), alpha=0.05, qtd_epocas=10, tamanho_lote=32, seed=42):

    return nb["treinar_rede"](dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], list(tamanhos), alpha, qtd_epocas, tamanho_lote, seed)


# Função que verifica o histórico do treinamento.
def test_historico_do_treinamento(nb, dados):

    pesos, vieses, historico = treinar(nb, dados, qtd_epocas=7)

    assert len(historico) == 7
    assert [h["epoca"] for h in historico] == list(range(1, 8))

    for registro in historico:

        assert set(registro) == {"epoca", "perda_treino", "perda_validacao", "acuracia_treino", "acuracia_validacao"}


# Função que verifica que o treinamento reduz a perda de treino.
def test_treinamento_reduz_a_perda(nb, dados):

    pesos, vieses, historico = treinar(nb, dados, qtd_epocas=30)

    assert historico[-1]["perda_treino"] < historico[0]["perda_treino"]
    assert historico[-1]["perda_treino"] < 0.2


# Função que verifica que a rede treinada supera o classificador de referência.
def test_rede_supera_o_baseline(nb, dados):

    pesos, vieses, historico = treinar(nb, dados, qtd_epocas=30)

    y_previsto = nb["prever"](dados["X_validacao"], pesos, vieses)

    acuracia = nb["calcular_acuracia"](dados["y_validacao"], y_previsto)

    assert acuracia > nb["calcular_baseline"](dados["y_treino"], dados["y_validacao"]) + 0.2


# Função que verifica que alpha igual a zero não altera a perda de treino.
def test_treinamento_com_alpha_zero(nb, dados):

    pesos, vieses, historico = treinar(nb, dados, alpha=0.0, qtd_epocas=3)

    assert historico[0]["perda_treino"] == pytest.approx(historico[-1]["perda_treino"])


# Função que verifica que a mesma semente produz exatamente o mesmo treinamento.
def test_treinamento_reprodutivel(nb, dados):

    pesos_a, vieses_a, historico_a = treinar(nb, dados, seed=42)
    pesos_b, vieses_b, historico_b = treinar(nb, dados, seed=42)
    pesos_c, vieses_c, historico_c = treinar(nb, dados, seed=43)

    assert historico_a == historico_b
    assert np.array_equal(pesos_a[0], pesos_b[0])
    assert not np.array_equal(pesos_a[0], pesos_c[0])


# Função que verifica que o último lote, menor que os demais, também é usado.
def test_treinamento_com_lote_que_nao_divide_o_treino(nb, dados):

    assert len(dados["y_treino"]) % 50 != 0

    pesos, vieses, historico = treinar(nb, dados, tamanho_lote=50, qtd_epocas=3)

    assert len(historico) == 3
    assert np.isfinite(historico[-1]["perda_treino"])


# Função que verifica as probabilidades e as previsões.
def test_prever_e_probabilidades(nb, dados):

    pesos, vieses, historico = treinar(nb, dados, qtd_epocas=5)

    probabilidades = nb["calcular_probabilidades"](dados["X_teste"], pesos, vieses)

    assert probabilidades.shape == (113, 2)
    assert np.allclose(probabilidades.sum(axis=1), 1.0)

    previsoes = nb["prever"](dados["X_teste"], pesos, vieses)

    assert np.array_equal(previsoes, np.argmax(probabilidades, axis=1))


# Função que verifica a acurácia em um caso conhecido.
def test_calcular_acuracia(nb):

    assert nb["calcular_acuracia"](np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])) == pytest.approx(0.75)
