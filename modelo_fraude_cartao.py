"""Treina e avalia modelos para detectar fraudes no dataset creditcard.csv.

Uso:
    python modelo_fraude_cartao.py "C:/caminho/creditcard.csv"

Saidas: metricas.csv, melhores_parametros.json, comparacao_metricas.png,
curvas_roc.png, curvas_precision_recall.png e matrizes_confusao.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


def argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deteccao de fraude em cartoes")
    parser.add_argument("csv", type=Path, help="Caminho para creditcard.csv")
    parser.add_argument(
        "--saida", type=Path, default=Path("resultados_fraude"), help="Pasta de resultados"
    )
    parser.add_argument(
        "--oversampling",
        choices=["random", "smote", "nenhum"],
        default="random",
        help="RandomOverSampler e mais rapido; SMOTE cria amostras sinteticas",
    )
    parser.add_argument(
        "--buscar-parametros",
        action="store_true",
        help="Executa RandomizedSearchCV (mais demorado)",
    )
    return parser.parse_args()


def carregar_dados(caminho: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(caminho)
    if "Class" not in df.columns:
        raise ValueError("A coluna alvo 'Class' nao foi encontrada.")
    if df["Class"].nunique() != 2:
        raise ValueError("A coluna 'Class' precisa ter exatamente duas classes.")
    print(f"Dimensoes: {df.shape[0]:,} linhas x {df.shape[1]} colunas")
    print("Distribuicao da classe:\n", df["Class"].value_counts().sort_index())
    print("Percentual de fraudes: {:.4%}".format(df["Class"].mean()))
    return df.drop(columns="Class"), df["Class"].astype(int)


def criar_amostrador(nome: str):
    if nome == "random":
        return RandomOverSampler(random_state=SEED)
    if nome == "smote":
        return SMOTE(random_state=SEED, k_neighbors=5)
    return "passthrough"


def criar_pipeline(modelo, amostrador) -> Pipeline:
    # O oversampling fica dentro do pipeline: ele e aplicado somente ao treino
    # de cada fold, impedindo vazamento de informacao para validacao/teste.
    return Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="median")),
            ("normalizacao", StandardScaler()),
            ("oversampling", amostrador),
            ("modelo", modelo),
        ]
    )


def modelos(amostrador) -> dict[str, Pipeline]:
    return {
        "Regressao Logistica": criar_pipeline(
            LogisticRegression(max_iter=2_000, random_state=SEED), amostrador
        ),
        "Random Forest": criar_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=SEED,
            ),
            amostrador,
        ),
        "Gradient Boosting": criar_pipeline(
            HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.08, max_leaf_nodes=31, random_state=SEED
            ),
            amostrador,
        ),
    }


def otimizar_logistica(pipe: Pipeline, x: pd.DataFrame, y: pd.Series) -> RandomizedSearchCV:
    # Average precision e mais informativa que acuracia em classes raras.
    busca = RandomizedSearchCV(
        pipe,
        param_distributions={"modelo__C": np.logspace(-3, 2, 20)},
        n_iter=10,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        n_jobs=-1,
        random_state=SEED,
        verbose=1,
    )
    busca.fit(x, y)
    return busca


def avaliar(nome: str, modelo: Pipeline, x_teste: pd.DataFrame, y_teste: pd.Series):
    prob = modelo.predict_proba(x_teste)[:, 1]
    pred = (prob >= 0.5).astype(int)
    linha = {
        "modelo": nome,
        "precision": precision_score(y_teste, pred, zero_division=0),
        "recall": recall_score(y_teste, pred, zero_division=0),
        "f1": f1_score(y_teste, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_teste, prob),
        "average_precision_pr_auc": average_precision_score(y_teste, prob),
        "fraudes_teste": int(y_teste.sum()),
        "fraudes_detectadas": int(((pred == 1) & (y_teste.to_numpy() == 1)).sum()),
        "falsos_positivos": int(((pred == 1) & (y_teste.to_numpy() == 0)).sum()),
    }
    print(f"\n--- {nome} ---")
    print(classification_report(y_teste, pred, digits=4, zero_division=0))
    return linha, prob, pred


def gerar_graficos(resultados, y_teste: pd.Series, saida: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    metricas = pd.DataFrame([r["metricas"] for r in resultados])

    long = metricas.melt(
        id_vars="modelo",
        value_vars=["precision", "recall", "f1", "roc_auc", "average_precision_pr_auc"],
        var_name="metrica",
        value_name="valor",
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=long, x="metrica", y="valor", hue="modelo")
    plt.ylim(0, 1.05)
    plt.title("Comparacao das metricas no conjunto de teste")
    plt.tight_layout()
    plt.savefig(saida / "comparacao_metricas.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 7))
    for r in resultados:
        RocCurveDisplay.from_predictions(y_teste, r["prob"], name=r["nome"], ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title("Curvas ROC")
    fig.tight_layout()
    fig.savefig(saida / "curvas_roc.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    for r in resultados:
        PrecisionRecallDisplay.from_predictions(y_teste, r["prob"], name=r["nome"], ax=ax)
    ax.set_title("Curvas Precision-Recall (principal para classe rara)")
    fig.tight_layout()
    fig.savefig(saida / "curvas_precision_recall.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(resultados), figsize=(5 * len(resultados), 4))
    if len(resultados) == 1:
        axes = [axes]
    for ax, r in zip(axes, resultados):
        ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix(y_teste, r["pred"]),
            display_labels=["Legitima", "Fraude"],
        ).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(r["nome"])
    fig.tight_layout()
    fig.savefig(saida / "matrizes_confusao.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = argumentos()
    args.saida.mkdir(parents=True, exist_ok=True)
    x, y = carregar_dados(args.csv)

    x_treino, x_teste, y_treino, y_teste = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    amostrador = criar_amostrador(args.oversampling)
    candidatos = modelos(amostrador)
    parametros = {}

    if args.buscar_parametros:
        print("\nOtimizando Regressao Logistica por Average Precision...")
        busca = otimizar_logistica(candidatos["Regressao Logistica"], x_treino, y_treino)
        candidatos["Regressao Logistica"] = busca.best_estimator_
        parametros["Regressao Logistica"] = busca.best_params_

    resultados = []
    for nome, modelo in candidatos.items():
        print(f"\nTreinando {nome}...")
        modelo.fit(x_treino, y_treino)
        linha, prob, pred = avaliar(nome, modelo, x_teste, y_teste)
        resultados.append({"nome": nome, "metricas": linha, "prob": prob, "pred": pred})

    tabela = pd.DataFrame([r["metricas"] for r in resultados]).sort_values(
        "average_precision_pr_auc", ascending=False
    )
    tabela.to_csv(args.saida / "metricas.csv", index=False, float_format="%.6f")
    (args.saida / "melhores_parametros.json").write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    gerar_graficos(resultados, y_teste, args.saida)
    print("\nResumo (ordenado por PR-AUC):\n", tabela.to_string(index=False))
    print(f"\nResultados salvos em: {args.saida.resolve()}")


if __name__ == "__main__":
    main()
