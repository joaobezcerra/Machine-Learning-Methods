import ast
import json
import os

import matplotlib

# Backend sem janela, para que os gráficos possam ser gerados nos testes.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


CAMINHO_NOTEBOOK = os.path.join(os.path.dirname(__file__), "..", "redes_neurais.ipynb")


# Função que registra o marcador dos testes que reproduzem os experimentos
# completos do notebook, permitindo pulá-los com -m "not lento".
def pytest_configure(config):

    config.addinivalue_line("markers", "lento: reproduz os experimentos completos do notebook")


# Função que lê o notebook e separa as células de código.
def ler_celulas_codigo():

    with open(CAMINHO_NOTEBOOK, encoding="utf-8") as arquivo:

        notebook = json.load(arquivo)

    celulas = []

    for celula in notebook["cells"]:

        if celula["cell_type"] == "code":

            celulas.append(celula)

    return celulas


# Função que verifica se a célula é a execução principal do notebook.
def eh_execucao_principal(codigo):

    return '__name__ == "__main__"' in codigo


# Função que executa as células com as funções do notebook e devolve um
# dicionário com elas. As linhas de instalação (%pip) e a execução principal
# são ignoradas, pois os testes chamam as funções diretamente.
def carregar_funcoes_notebook():

    namespace = {"__name__": "redes_neurais_notebook"}

    for celula in ler_celulas_codigo():

        codigo = "".join(celula["source"])

        if eh_execucao_principal(codigo):

            continue

        linhas = [linha for linha in codigo.splitlines() if not linha.lstrip().startswith(("%", "!"))]

        exec(compile("\n".join(linhas), CAMINHO_NOTEBOOK, "exec"), namespace)

    return namespace


# Função que lê as atribuições da execução principal (parâmetros dos
# experimentos) sem executar os experimentos, garantindo que os testes usem
# exatamente a mesma configuração do notebook.
def carregar_configuracao_notebook():

    for celula in ler_celulas_codigo():

        codigo = "".join(celula["source"])

        if not eh_execucao_principal(codigo):

            continue

        configuracao = {}

        for no in ast.parse(codigo).body:

            if isinstance(no, ast.If):

                for instrucao in no.body:

                    # Apenas atribuições literais; as chamadas dos experimentos são ignoradas.
                    if isinstance(instrucao, ast.Assign) and not isinstance(instrucao.value, ast.Call):

                        nome = instrucao.targets[0].id

                        configuracao[nome] = ast.literal_eval(instrucao.value)

        return configuracao

    raise RuntimeError("Execução principal não encontrada no notebook.")


# Função que devolve as saídas de texto registradas na execução principal.
def ler_saida_execucao_principal():

    for celula in ler_celulas_codigo():

        if eh_execucao_principal("".join(celula["source"])):

            textos = []

            for saida in celula.get("outputs", []):

                if saida["output_type"] == "stream":

                    textos.append("".join(saida["text"]))

            return "".join(textos)

    return ""


@pytest.fixture(scope="session")
def nb():

    return carregar_funcoes_notebook()


@pytest.fixture(scope="session")
def config():

    return carregar_configuracao_notebook()


@pytest.fixture(scope="session")
def saida_notebook():

    return ler_saida_execucao_principal()


# Função que carrega uma das bases do notebook (pelo índice na lista de bases), divide e
# padroniza os dados com a configuração do notebook.
def preparar_dados(nb, config, indice_base):

    import numpy as np

    base = config["bases"][indice_base]

    caminho_base = os.path.join(os.path.dirname(CAMINHO_NOTEBOOK), base["caminho"])

    X, y, nomes, rotulos = nb["carregar_base"](caminho_base, base["coluna_alvo"])

    gerador = np.random.default_rng(config["seed_divisao"])

    X_treino, y_treino, X_validacao, y_validacao, X_teste, y_teste = nb["dividir_base"](X, y, 0.2, 0.2, gerador)

    X_treino, X_validacao, X_teste = nb["padronizar"](X_treino, X_validacao, X_teste)

    return {
        "X": X, "y": y, "nomes": nomes, "rotulos": rotulos,
        "rotulos_titulo": [rotulo.capitalize() for rotulo in rotulos],
        "qtd_classes": len(rotulos),
        "classe_positiva": base["classe_positiva"],
        "X_treino": X_treino, "y_treino": y_treino,
        "X_validacao": X_validacao, "y_validacao": y_validacao,
        "X_teste": X_teste, "y_teste": y_teste,
    }


# Dados do Breast Cancer, calculados uma única vez, pois são usados por vários testes.
@pytest.fixture(scope="session")
def dados(nb, config):

    return preparar_dados(nb, config, 0)


# Dados da Iris, calculados uma única vez.
@pytest.fixture(scope="session")
def dados_iris(nb, config):

    return preparar_dados(nb, config, 1)


@pytest.fixture
def sem_janela(monkeypatch):

    # Evita o aviso do plt.show no backend sem janela.
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def fechar_figuras():

    yield

    plt.close("all")
