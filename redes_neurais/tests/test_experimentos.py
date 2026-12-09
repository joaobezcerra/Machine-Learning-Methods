import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest


# Quantidade de amostras de validação e de teste do Breast Cancer, usada para converter acurácia em acertos.
QTD_AMOSTRAS = 113

# Quantidade de amostras de validação e de teste da Iris.
QTD_AMOSTRAS_IRIS = 30

# Acertos de validação de cada modelo do Breast Cancer (alpha, semente, acertos) registrados na execução do notebook.
ACERTOS_ALPHAS = [
    (0.001, 42, 103), (0.001, 43, 99), (0.001, 44, 100),
    (0.01, 42, 104), (0.01, 43, 105), (0.01, 44, 106),
    (0.05, 42, 105), (0.05, 43, 107), (0.05, 44, 105),
    (0.1, 42, 106), (0.1, 43, 108), (0.1, 44, 106),
]

# Acertos de validação de cada modelo do Breast Cancer (neurônios, semente, acertos) registrados na execução do notebook.
ACERTOS_NEURONIOS = [
    (2, 42, 106), (2, 43, 105), (2, 44, 108),
    (4, 42, 107), (4, 43, 106), (4, 44, 106),
    (8, 42, 105), (8, 43, 107), (8, 44, 105),
    (16, 42, 107), (16, 43, 106), (16, 44, 106),
]

# Acertos de validação de cada modelo da Iris (alpha, semente, acertos) registrados na execução do notebook.
ACERTOS_ALPHAS_IRIS = [
    (0.001, 42, 14), (0.001, 43, 14), (0.001, 44, 10),
    (0.01, 42, 24), (0.01, 43, 24), (0.01, 44, 25),
    (0.05, 42, 25), (0.05, 43, 27), (0.05, 44, 28),
    (0.1, 42, 28), (0.1, 43, 28), (0.1, 44, 28),
]

# Acertos de validação de cada modelo da Iris (neurônios, semente, acertos) registrados na execução do notebook.
ACERTOS_NEURONIOS_IRIS = [
    (2, 42, 20), (2, 43, 27), (2, 44, 26),
    (4, 42, 28), (4, 43, 25), (4, 44, 25),
    (8, 42, 25), (8, 43, 27), (8, 44, 28),
    (16, 42, 28), (16, 43, 28), (16, 44, 27),
]


# Função que converte os resultados em tuplas (parâmetro, semente, acertos de validação).
def para_tuplas(resultados, parametro, qtd_amostras=QTD_AMOSTRAS):

    return [(r[parametro], r["seed"], round(r["acuracia_validacao"] * qtd_amostras)) for r in resultados]


# Função que monta um DataFrame de resultados pequeno para os testes do resumo.
def montar_resultados():

    return pd.DataFrame([
        {"alpha": 0.01, "seed": 42, "acuracia_treino": 0.9, "acuracia_validacao": 0.8, "revocacao_validacao": 0.7, "f1_validacao": 0.6, "perda_validacao": 0.5},
        {"alpha": 0.01, "seed": 43, "acuracia_treino": 1.0, "acuracia_validacao": 1.0, "revocacao_validacao": 0.9, "f1_validacao": 0.8, "perda_validacao": 0.3},
        {"alpha": 0.1, "seed": 42, "acuracia_treino": 1.0, "acuracia_validacao": 0.9, "revocacao_validacao": 0.9, "f1_validacao": 0.9, "perda_validacao": 0.2},
        {"alpha": 0.1, "seed": 43, "acuracia_treino": 1.0, "acuracia_validacao": 0.9, "revocacao_validacao": 0.9, "f1_validacao": 0.9, "perda_validacao": 0.2},
    ])


# Função que verifica as médias, os desvios e a conversão para porcentagem do resumo.
def test_resumir_resultados(nb):

    resumo = nb["resumir_resultados"](montar_resultados(), "alpha")

    assert list(resumo["alpha"]) == [0.01, 0.1]

    linha = resumo.iloc[0]

    assert linha["acuracia_validacao_media"] == pytest.approx(90.0)
    assert linha["acuracia_validacao_desvio"] == pytest.approx(np.std([80.0, 100.0], ddof=1))
    assert linha["acuracia_treino_media"] == pytest.approx(95.0)
    assert linha["revocacao_media"] == pytest.approx(80.0)
    assert linha["f1_medio"] == pytest.approx(70.0)
    assert linha["perda_media"] == pytest.approx(0.4)

    # Sementes com resultados iguais têm desvio zero.
    assert resumo.iloc[1]["acuracia_validacao_desvio"] == pytest.approx(0.0)


# Função que verifica o formato dos registros das comparações, usando poucas épocas.
def test_comparar_alphas_formato(nb, dados):

    resultados = nb["comparar_alphas"]([0.01, 0.1], [1, 2], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], 4, 3, 32, 2, 1)

    assert len(resultados) == 4
    assert [(r["alpha"], r["seed"]) for r in resultados] == [(0.01, 1), (0.01, 2), (0.1, 1), (0.1, 2)]

    for registro in resultados:

        assert registro["neuronios"] == 4
        assert 0.0 <= registro["acuracia_validacao"] <= 1.0
        assert 0.0 <= registro["f1_validacao"] <= 1.0


# Função que verifica o formato dos registros da comparação de neurônios.
def test_comparar_neuronios_formato(nb, dados):

    resultados = nb["comparar_neuronios"]([2, 4], [1, 2], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], 0.05, 3, 32, 2, 1)

    assert len(resultados) == 4
    assert [(r["neuronios"], r["seed"]) for r in resultados] == [(2, 1), (2, 2), (4, 1), (4, 2)]

    for registro in resultados:

        assert registro["alpha"] == 0.05


# Função que verifica que os resultados de validação não dependem do conjunto de teste.
def test_comparacoes_nao_usam_o_teste(nb, dados):

    argumentos = ([0.05], [42], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], 4, 5, 32, 2, 1)

    resultados = nb["comparar_alphas"](*argumentos)

    assert "acuracia_teste" not in resultados[0]
    assert "perda_teste" not in resultados[0]


# Função que verifica os registros da avaliação final no teste.
def test_avaliar_modelos_finais_formato(nb, dados):

    resultados = nb["avaliar_modelos_finais"]([1, 2], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], dados["X_teste"], dados["y_teste"], 4, 0.05, 3, 32, 2, 1)

    assert len(resultados) == 2

    for registro in resultados:

        assert {"acuracia_teste", "precisao_teste", "revocacao_teste", "especificidade_teste", "f1_teste", "perda_teste"} <= set(registro)


# Função que verifica o gráfico de barras da acurácia de validação.
def test_plotar_acuracia_validacao(nb, sem_janela):

    resumo = nb["resumir_resultados"](montar_resultados(), "alpha")

    nb["plotar_acuracia_validacao"](resumo, "alpha", "Título", "Alpha", "#2ca02c")

    ax = plt.gcf().axes[0]

    assert ax.get_title().startswith("Título")
    assert len(ax.patches) == 2
    assert ax.patches[0].get_height() == pytest.approx(90.0)


# Função que verifica as curvas de aprendizado (perda e acurácia).
def test_plotar_curvas_aprendizado(nb, dados, sem_janela):

    pesos, vieses, historico = nb["treinar_rede"](dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], [30, 4, 2], 0.05, 6, 32, 42)

    nb["plotar_curvas_aprendizado"](historico, "Curvas")

    figura = plt.gcf()

    assert len(figura.axes) == 2

    for ax in figura.axes:

        assert len(ax.get_lines()) == 2
        assert len(ax.get_lines()[0].get_xdata()) == 6


# Função que verifica que a matriz de confusão desenhada mostra as contagens.
def test_plotar_matriz_confusao(nb, sem_janela):

    nb["plotar_matriz_confusao"](np.array([[68, 3], [1, 41]]), ["Benigno", "Maligno"], "Matriz")

    ax = plt.gca()

    textos = [texto.get_text() for texto in ax.texts]

    assert textos == ["68", "3", "1", "41"]


# Função que reproduz a comparação dos alphas com a configuração do notebook.
@pytest.mark.lento
def test_reproduz_comparacao_dos_alphas(nb, config, dados):

    resultados = nb["comparar_alphas"](config["valores_alpha"], config["seeds"], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], config["neuronios_referencia"], config["qtd_epocas"], config["tamanho_lote"], dados["qtd_classes"], dados["classe_positiva"])

    assert para_tuplas(resultados, "alpha") == ACERTOS_ALPHAS


# Função que reproduz a comparação dos neurônios com a configuração do notebook.
@pytest.mark.lento
def test_reproduz_comparacao_dos_neuronios(nb, config, dados):

    resultados = nb["comparar_neuronios"](config["lista_neuronios"], config["seeds"], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], config["alpha_referencia"], config["qtd_epocas"], config["tamanho_lote"], dados["qtd_classes"], dados["classe_positiva"])

    assert para_tuplas(resultados, "neuronios") == ACERTOS_NEURONIOS


# Função que reproduz a avaliação final no teste e compara com os valores do README.
@pytest.mark.lento
def test_reproduz_avaliacao_final(nb, config, dados):

    resultados = nb["avaliar_modelos_finais"](config["seeds"], dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], dados["X_teste"], dados["y_teste"], 2, 0.1, config["qtd_epocas"], config["tamanho_lote"], dados["qtd_classes"], dados["classe_positiva"])

    df = pd.DataFrame(resultados)

    assert [round(a * QTD_AMOSTRAS) for a in df["acuracia_teste"]] == [109, 108, 110]

    assert df["acuracia_teste"].mean() * 100 == pytest.approx(96.46, abs=0.01)
    assert df["precisao_teste"].mean() * 100 == pytest.approx(93.21, abs=0.01)
    assert df["revocacao_teste"].mean() * 100 == pytest.approx(97.62, abs=0.01)
    assert df["especificidade_teste"].mean() * 100 == pytest.approx(95.77, abs=0.01)
    assert df["f1_teste"].mean() * 100 == pytest.approx(95.36, abs=0.01)


# Função que reproduz o modelo ilustrado (2 neurônios, alpha 0,1 e semente 42)
# e verifica a matriz de confusão e as figuras geradas.
@pytest.mark.lento
def test_reproduz_modelo_ilustrado(nb, config, dados, sem_janela, capsys):

    nb["ilustrar_modelo"](dados["X_treino"], dados["y_treino"], dados["X_validacao"], dados["y_validacao"], dados["X_teste"], dados["y_teste"], 2, 0.1, config["qtd_epocas"], config["tamanho_lote"], dados["qtd_classes"], dados["classe_positiva"], dados["rotulos_titulo"], 42)

    saida = capsys.readouterr().out

    assert "[[68  3]" in saida
    assert " [ 1 41]]" in saida
    assert "Acurácia: 0.9646" in saida
    assert "Revocação: 0.9762" in saida

    # Curvas de aprendizado e matriz de confusão.
    assert len(plt.get_fignums()) == 2


# Função que verifica o gráfico de comparação entre as bases (uma linha por base).
def test_plotar_comparacao_bases(nb, sem_janela):

    resumo = nb["resumir_resultados"](montar_resultados(), "alpha")

    nb["plotar_comparacao_bases"]({"Base A": resumo, "Base B": resumo}, "alpha", "Comparação", "Alpha")

    ax = plt.gcf().axes[0]

    legenda = [texto.get_text() for texto in ax.get_legend().get_texts()]

    assert legenda == ["Base A", "Base B"]
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["0.01", "0.1"]
    assert ax.get_title().startswith("Comparação")


# Função que reproduz a comparação dos alphas da Iris com a configuração do notebook.
@pytest.mark.lento
def test_reproduz_comparacao_dos_alphas_iris(nb, config, dados_iris):

    resultados = nb["comparar_alphas"](config["valores_alpha"], config["seeds"], dados_iris["X_treino"], dados_iris["y_treino"], dados_iris["X_validacao"], dados_iris["y_validacao"], config["neuronios_referencia"], config["qtd_epocas"], config["tamanho_lote"], dados_iris["qtd_classes"], dados_iris["classe_positiva"])

    assert para_tuplas(resultados, "alpha", QTD_AMOSTRAS_IRIS) == ACERTOS_ALPHAS_IRIS


# Função que reproduz a comparação dos neurônios da Iris com a configuração do notebook.
@pytest.mark.lento
def test_reproduz_comparacao_dos_neuronios_iris(nb, config, dados_iris):

    resultados = nb["comparar_neuronios"](config["lista_neuronios"], config["seeds"], dados_iris["X_treino"], dados_iris["y_treino"], dados_iris["X_validacao"], dados_iris["y_validacao"], config["alpha_referencia"], config["qtd_epocas"], config["tamanho_lote"], dados_iris["qtd_classes"], dados_iris["classe_positiva"])

    assert para_tuplas(resultados, "neuronios", QTD_AMOSTRAS_IRIS) == ACERTOS_NEURONIOS_IRIS


# Função que reproduz a avaliação final da Iris no teste e compara com os valores do README.
@pytest.mark.lento
def test_reproduz_avaliacao_final_iris(nb, config, dados_iris):

    resultados = nb["avaliar_modelos_finais"](config["seeds"], dados_iris["X_treino"], dados_iris["y_treino"], dados_iris["X_validacao"], dados_iris["y_validacao"], dados_iris["X_teste"], dados_iris["y_teste"], 16, 0.1, config["qtd_epocas"], config["tamanho_lote"], dados_iris["qtd_classes"], dados_iris["classe_positiva"])

    df = pd.DataFrame(resultados)

    assert [round(a * QTD_AMOSTRAS_IRIS) for a in df["acuracia_teste"]] == [29, 29, 30]

    assert df["acuracia_teste"].mean() * 100 == pytest.approx(97.78, abs=0.01)
    assert df["precisao_teste"].mean() * 100 == pytest.approx(97.98, abs=0.01)
    assert df["revocacao_teste"].mean() * 100 == pytest.approx(97.78, abs=0.01)
    assert df["f1_teste"].mean() * 100 == pytest.approx(97.77, abs=0.01)


# Função que reproduz o modelo ilustrado da Iris (16 neurônios, alpha 0,1 e semente 42).
@pytest.mark.lento
def test_reproduz_modelo_ilustrado_iris(nb, config, dados_iris, sem_janela, capsys):

    nb["ilustrar_modelo"](dados_iris["X_treino"], dados_iris["y_treino"], dados_iris["X_validacao"], dados_iris["y_validacao"], dados_iris["X_teste"], dados_iris["y_teste"], 16, 0.1, config["qtd_epocas"], config["tamanho_lote"], dados_iris["qtd_classes"], dados_iris["classe_positiva"], dados_iris["rotulos_titulo"], 42)

    saida = capsys.readouterr().out

    assert "[[10  0  0]" in saida
    assert " [ 0 10  0]" in saida
    assert " [ 0  1  9]]" in saida
    assert "Acurácia: 0.9667" in saida

    assert len(plt.get_fignums()) == 2


# Função que verifica as bases e os parâmetros lidos da execução principal do notebook.
def test_configuracao_das_bases(config):

    assert [base["nome"] for base in config["bases"]] == ["Breast Cancer", "Iris"]
    assert config["bases"][0]["classe_positiva"] == 1
    assert config["bases"][1]["classe_positiva"] is None
    assert config["seeds"] == [42, 43, 44]


# Função que verifica que a saída salva no notebook corresponde ao que foi reproduzido.
def test_saida_salva_do_notebook(saida_notebook):

    assert "BASE: Breast Cancer" in saida_notebook
    assert "Treino: 343 | Validação: 113 | Teste: 113" in saida_notebook
    assert "Acurácia do classificador de referência (sempre a classe mais frequente): 0.6283" in saida_notebook
    assert "[[68  3]" in saida_notebook

    assert "BASE: Iris" in saida_notebook
    assert "Treino: 90 | Validação: 30 | Teste: 30" in saida_notebook
    assert "Acurácia do classificador de referência (sempre a classe mais frequente): 0.3333" in saida_notebook
    assert "[[10  0  0]" in saida_notebook

    assert "COMPARAÇÃO FINAL NO TESTE" in saida_notebook
