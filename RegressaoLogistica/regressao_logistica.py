import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class RegressaoLogistica:
    def __init__(self, taxa_aprendizado=0.1, epocas=1000, l2=0.01):
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas
        self.l2 = l2
        self.classes = None
        self.pesos = []
        self.vieses = []

    def sigmoide(self, z):
        # clip evita overflow na exponencial
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def _treinar_binario(self, X, y):
        n_amostras, n_atributos = X.shape
        w = np.zeros(n_atributos)
        b = 0.0
        historico_perda = []
        eps = 1e-12

        for _ in range(self.epocas):
            y_hat = self.sigmoide(X @ w + b)
            erro = y_hat - y

            # gradientes com regularizacao L2 e nao regulariza o vies b
            dw = (X.T @ erro) / n_amostras + (self.l2 / n_amostras) * w
            db = np.sum(erro) / n_amostras

            w -= self.taxa_aprendizado * dw
            b -= self.taxa_aprendizado * db

            perda = -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))
            perda += (self.l2 / (2 * n_amostras)) * np.sum(w ** 2)
            historico_perda.append(perda)

        return w, b, historico_perda

    def treinar(self, X, y):
        self.classes = np.unique(y)
        self.pesos, self.vieses, self.perdas = [], [], []

        if len(self.classes) == 2:
            y_bin = (y == self.classes[1]).astype(float)
            w, b, perda = self._treinar_binario(X, y_bin)
            self.pesos.append(w)
            self.vieses.append(b)
            self.perdas.append(perda)
        else:
            # multiclasse usando One-vs-Rest que e um modelo binario por classe
            for c in self.classes:
                y_bin = (y == c).astype(float)
                w, b, perda = self._treinar_binario(X, y_bin)
                self.pesos.append(w)
                self.vieses.append(b)
                self.perdas.append(perda)

    def prever_proba(self, X):
        if len(self.classes) == 2:
            return self.sigmoide(X @ self.pesos[0] + self.vieses[0])
        probs = [self.sigmoide(X @ w + b) for w, b in zip(self.pesos, self.vieses)]
        return np.column_stack(probs)

    def prever(self, X, limiar=0.5):
        probs = self.prever_proba(X)
        if len(self.classes) == 2:
            return np.where(probs >= limiar, self.classes[1], self.classes[0])
        return self.classes[np.argmax(probs, axis=1)]


# normalizacao z-score ajustada apenas no treino para evitar vazamento de dados
def padronizar(X_treino, X_teste):
    media = X_treino.mean(axis=0)
    desvio = X_treino.std(axis=0)
    desvio[desvio == 0] = 1.0
    return (X_treino - media) / desvio, (X_teste - media) / desvio


# substitui zeros ausentes pela mediana calculada so no treino
def substituir_zeros(X_treino, X_teste, cols):
    X_tr = X_treino.copy()
    X_te = X_teste.copy()
    for c in cols:
        mediana = np.median(X_tr[X_tr[:, c] != 0, c])
        X_tr[X_tr[:, c] == 0, c] = mediana
        X_te[X_te[:, c] == 0, c] = mediana
    return X_tr, X_te


# divisao estratificada 80/20 mantendo a proporcao das classes
def separar_treino_teste(X, y, prop_teste=0.2, semente=42):
    rng = np.random.default_rng(semente)
    idx_treino, idx_teste = [], []

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_teste = max(1, int(len(idx) * prop_teste))
        idx_teste.extend(idx[:n_teste])
        idx_treino.extend(idx[n_teste:])

    rng.shuffle(idx_treino)
    rng.shuffle(idx_teste)
    return X[idx_treino], X[idx_teste], y[idx_treino], y[idx_teste]


def matriz_confusao(y_real, y_pred, n_classes):
    mc = np.zeros((n_classes, n_classes), dtype=int)
    for r, p in zip(y_real, y_pred):
        mc[int(r), int(p)] += 1
    return mc


def calcular_metricas(y_real, y_pred, n_classes):
    mc = matriz_confusao(y_real, y_pred, n_classes)
    acuracia = np.trace(mc) / np.sum(mc)

    if n_classes == 2:
        vp, fp, fn = mc[1, 1], mc[0, 1], mc[1, 0]
        precisao = vp / (vp + fp) if (vp + fp) > 0 else 0.0
        recall = vp / (vp + fn) if (vp + fn) > 0 else 0.0
        f1 = 2 * precisao * recall / (precisao + recall) if (precisao + recall) > 0 else 0.0
    else:
        # media macro entre as classes no caso multiclasse
        precisoes, recalls, f1s = [], [], []
        for c in range(n_classes):
            vp = mc[c, c]
            fp = mc[:, c].sum() - vp
            fn = mc[c, :].sum() - vp
            p = vp / (vp + fp) if (vp + fp) > 0 else 0.0
            r = vp / (vp + fn) if (vp + fn) > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            precisoes.append(p)
            recalls.append(r)
            f1s.append(f)
        precisao = np.mean(precisoes)
        recall = np.mean(recalls)
        f1 = np.mean(f1s)

    return {
        "acuracia": acuracia,
        "precisao": precisao,
        "recall": recall,
        "f1": f1,
        "matriz": mc,
    }


# validacao cruzada k-fold estratificada
def validacao_cruzada(X, y, k=5, taxa=0.1, epocas=1000, l2=0.01, cols_zero=None, semente=42):
    rng = np.random.default_rng(semente)
    folds = [[] for _ in range(k)]

    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, parte in enumerate(np.array_split(idx, k)):
            folds[i].extend(parte)

    n_classes = len(np.unique(y))
    acuracias, f1s = [], []

    for i in range(k):
        idx_val = np.array(folds[i])
        idx_tr = np.concatenate([folds[j] for j in range(k) if j != i])

        X_tr, X_val = X[idx_tr], X[idx_val]
        y_tr, y_val = y[idx_tr], y[idx_val]

        if cols_zero:
            X_tr, X_val = substituir_zeros(X_tr, X_val, cols_zero)
        X_tr, X_val = padronizar(X_tr, X_val)

        modelo = RegressaoLogistica(taxa_aprendizado=taxa, epocas=epocas, l2=l2)
        modelo.treinar(X_tr, y_tr)
        y_pred = modelo.prever(X_val)

        m = calcular_metricas(y_val, y_pred, n_classes)
        acuracias.append(m["acuracia"])
        f1s.append(m["f1"])

    return np.mean(acuracias), np.std(acuracias), np.mean(f1s), np.std(f1s)


def salvar_graficos(nome_base, arquivo, perdas, mc, nomes_classes):
    os.makedirs("graficos", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # curva de perda
    if len(perdas) == 1:
        axes[0].plot(perdas[0], color="tab:blue")
    else:
        for i, p in enumerate(perdas):
            axes[0].plot(p, label=f"{nomes_classes[i]} vs resto")
        axes[0].legend()
    axes[0].set_title(f"Curva de Perda - {nome_base}")
    axes[0].set_xlabel("Épocas")
    axes[0].set_ylabel("Perda (Log-Loss)")
    axes[0].grid(True, alpha=0.3)

    # matriz de confusao
    axes[1].imshow(mc, cmap="Blues")
    axes[1].set_title(f"Matriz de Confusão - {nome_base}")
    axes[1].set_xlabel("Previsto")
    axes[1].set_ylabel("Real")
    axes[1].set_xticks(range(len(nomes_classes)))
    axes[1].set_yticks(range(len(nomes_classes)))
    axes[1].set_xticklabels(nomes_classes)
    axes[1].set_yticklabels(nomes_classes)

    limite_cor = mc.max() / 2
    for i in range(mc.shape[0]):
        for j in range(mc.shape[1]):
            cor = "white" if mc[i, j] > limite_cor else "black"
            axes[1].text(j, i, str(mc[i, j]), ha="center", va="center", color=cor, fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join("graficos", arquivo), dpi=150)
    plt.close()


def avaliar_base(nome, arquivo_png, X, y, nomes_classes, taxa=0.1, epocas=1000, l2=0.1, cols_zero=None):
    n_classes = len(nomes_classes)
    X_tr, X_te, y_tr, y_te = separar_treino_teste(X, y, prop_teste=0.2, semente=42)

    if cols_zero:
        X_tr, X_te = substituir_zeros(X_tr, X_te, cols_zero)
    X_tr, X_te = padronizar(X_tr, X_te)

    modelo = RegressaoLogistica(taxa_aprendizado=taxa, epocas=epocas, l2=l2)
    modelo.treinar(X_tr, y_tr)
    y_pred = modelo.prever(X_te)

    m = calcular_metricas(y_te, y_pred, n_classes)
    acc_cv, acc_std, f1_cv, f1_std = validacao_cruzada(
        X, y, k=5, taxa=taxa, epocas=epocas, l2=l2, cols_zero=cols_zero
    )
    acc_sem_l2, _, _, _ = validacao_cruzada(
        X, y, k=5, taxa=taxa, epocas=epocas, l2=0.0, cols_zero=cols_zero
    )

    salvar_graficos(nome, arquivo_png, modelo.perdas, m["matriz"], nomes_classes)

    print(f"\n--- {nome} ({X.shape[0]} amostras, {X.shape[1]} atributos, {n_classes} classes) ---")
    print(f"Split 80/20 -> Acuracia: {m['acuracia']:.4f} | Precisao: {m['precisao']:.4f} | "
          f"Recall: {m['recall']:.4f} | F1: {m['f1']:.4f}")
    print(f"5-Fold (L2={l2}) -> Acuracia: {acc_cv:.4f} +/- {acc_std:.4f} | F1: {f1_cv:.4f} +/- {f1_std:.4f}")
    print(f"5-Fold (sem L2)  -> Acuracia: {acc_sem_l2:.4f}")
    print("Matriz de confusao (linhas=real, colunas=previsto):")
    print(pd.DataFrame(m["matriz"], index=nomes_classes, columns=nomes_classes))

    return {
        "Base": nome,
        "Tipo": "Binaria" if n_classes == 2 else "Multiclasse (OvR)",
        "Acuracia (80/20)": round(m["acuracia"], 4),
        "Precisao": round(m["precisao"], 4),
        "Recall": round(m["recall"], 4),
        "F1": round(m["f1"], 4),
        "5-Fold Acuracia": f"{acc_cv:.4f} +/- {acc_std:.4f}",
    }


def main():
    resultados = []

    # 1. Breast Cancer Wisconsin (binaria)
    df_bc = pd.read_csv("dados/breast_cancer.csv")
    X_bc = df_bc.drop(columns=["id", "diagnostico"]).to_numpy(dtype=float)
    y_bc = (df_bc["diagnostico"] == "M").to_numpy(dtype=int)
    resultados.append(avaliar_base(
        "Breast Cancer", "breast_cancer.png", X_bc, y_bc,
        ["Benigno", "Maligno"], taxa=0.1, epocas=1000, l2=0.1
    ))

    # 2. Pima Indians Diabetes (binaria)
    df_db = pd.read_csv("dados/diabetes.csv")
    X_db = df_db.drop(columns=["resultado"]).to_numpy(dtype=float)
    y_db = df_db["resultado"].to_numpy(dtype=int)
    # colunas com zeros invalidos: glicose, pressao, pele, insulina, imc
    resultados.append(avaliar_base(
        "Pima Diabetes", "diabetes.png", X_db, y_db,
        ["Sem Diabetes", "Com Diabetes"], taxa=0.1, epocas=1000, l2=0.1,
        cols_zero=[1, 2, 3, 4, 5]
    ))

    # 3. Iris (multiclasse)
    df_ir = pd.read_csv("dados/iris.csv")
    mapa_iris = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
    X_ir = df_ir.drop(columns=["especie"]).to_numpy(dtype=float)
    y_ir = df_ir["especie"].map(mapa_iris).to_numpy(dtype=int)
    resultados.append(avaliar_base(
        "Iris", "iris.png", X_ir, y_ir,
        ["Setosa", "Versicolor", "Virginica"], taxa=0.1, epocas=1500, l2=0.05
    ))

    print("\nResumo da comparação
    print(pd.DataFrame(resultados).to_string(index=False))
    print("\nGraficos salvos na pasta 'graficos/'.")


if __name__ == "__main__":
    main()
