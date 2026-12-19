import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

colunas = ["sepala_comp", "sepala_larg", "petala_comp", "petala_larg", "especie"]
dados = pd.read_csv("iris_teste.csv", header=None, names=colunas).dropna()

X = dados.iloc[:, :4].values
y = dados["especie"].values

np.random.seed(42)
indices = np.random.permutation(len(X))
limite = int(len(X) * 0.8)
treino = indices[:limite]
teste = indices[limite:]

X_treino = X[treino]
X_teste = X[teste]
y_treino = y[treino]
y_teste = y[teste]

media = X_treino.mean(axis=0)
desvio = X_treino.std(axis=0)
desvio[desvio == 0] = 1
X_treino = (X_treino - media) / desvio
X_teste = (X_teste - media) / desvio


def knn(X_treino, y_treino, X_teste, k):
    previsoes = []

    for amostra in X_teste:
        distancias = np.linalg.norm(X_treino - amostra, axis=1)
        vizinhos = np.argsort(distancias)[:k]
        classes, quantidades = np.unique(y_treino[vizinhos], return_counts=True)
        previsoes.append(classes[np.argmax(quantidades)])

    return np.array(previsoes)


k = 5
previsoes = knn(X_treino, y_treino, X_teste, k)
acuracia = np.mean(previsoes == y_teste)
matriz = pd.crosstab(
    pd.Series(y_teste, name="Real"),
    pd.Series(previsoes, name="Previsto")
)

print("Amostras para treino:", len(treino))
print("Amostras para teste:", len(teste))
print("Vizinhos (K):", k)
print("Acurácia:", round(acuracia, 4))
print("\nMétricas por espécie:")

for especie in np.unique(y_teste):
    vp = np.sum((previsoes == especie) & (y_teste == especie))
    fp = np.sum((previsoes == especie) & (y_teste != especie))
    fn = np.sum((previsoes != especie) & (y_teste == especie))
    precisao = vp / (vp + fp) if vp + fp > 0 else 0
    recall = vp / (vp + fn) if vp + fn > 0 else 0
    f1 = 2 * precisao * recall / (precisao + recall) if precisao + recall > 0 else 0
    print(especie, "- Precisão:", round(precisao, 4), "Recall:", round(recall, 4), "F1:", round(f1, 4))

print("\nMatriz de confusão:")
print(matriz)

resultado = dados.iloc[teste].copy()
resultado["especie_prevista"] = previsoes
resultado.to_csv("resultado_knn.csv", index=False)

for especie in np.unique(previsoes):
    pontos = X_teste[previsoes == especie] * desvio + media
    plt.scatter(pontos[:, 2], pontos[:, 3], label=especie)

plt.xlabel("Comprimento da pétala")
plt.ylabel("Largura da pétala")
plt.title("Classificação KNN - dados de teste")
plt.legend()
plt.show()

print("\nAnálise:")
print("A acurácia mostra a proporção de previsões corretas no conjunto de teste.")
print("A matriz de confusão mostra quais espécies foram classificadas corretamente ou confundidas.")
