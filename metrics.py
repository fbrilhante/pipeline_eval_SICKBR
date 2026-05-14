# metrics.py
# Responsabilidade: receber listas de predições e labels gold,
# calcular as métricas e devolver tudo organizado em um dicionário.
#
# Por que não calcular as métricas dentro do benchmark.py?
# Porque as métricas podem ser reutilizadas em outros contextos
# (por exemplo, comparar dois modelos depois) e porque isolar
# o cálculo facilita muito escrever testes unitários.

from sklearn.metrics import (
    accuracy_score,          # proporção de acertos sobre o total
    f1_score,                # harmônica entre precision e recall
    classification_report,   # relatório completo por classe em texto
    confusion_matrix         # matriz de confusão para análise de erros
)


# Labels na ordem que queremos que apareçam nos relatórios
LABEL_ORDER = ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]


def compute_metrics(gold_labels: list[str], predictions: list[str]) -> dict:
    """
    Calcula todas as métricas de avaliação e devolve um dicionário.

    Parâmetros:
        gold_labels:  lista com as labels corretas do dataset
        predictions:  lista com as predições do LLM (mesma ordem)

    Por que devolver um dicionário em vez de printar diretamente?
    Porque o benchmark.py pode querer salvar isso em JSON, printar na tela,
    ou mandar para um leaderboard — a função não precisa se preocupar com isso.
    """

    # Filtra exemplos onde o parser não conseguiu extrair uma label válida.
    # Se incluíssemos UNKNOWNs no cálculo, as métricas seriam enganosas
    # (o modelo não errou — o parser falhou).
    valid_pairs = [
        (g, p) for g, p in zip(gold_labels, predictions)
        if p != "UNKNOWN"
    ]

    # Conta quantos exemplos foram descartados por parse falho
    n_unknown = len(predictions) - len(valid_pairs)

    if not valid_pairs:
        # Caso extremo: nenhuma predição foi parseável
        return {"erro": "Nenhuma predição válida encontrada"}

    # Separa de volta em duas listas após a filtragem
    gold_valid, pred_valid = zip(*valid_pairs)

    # --- Métricas principais ---

    # Accuracy: fração de acertos. Simples mas enganosa se as classes
    # forem muito desbalanceadas (NEUTRAL é maioria no SICK-BR).
    accuracy = accuracy_score(gold_valid, pred_valid)

    # Macro-F1: calcula o F1 para cada classe separadamente e tira a média.
    # "Macro" significa que cada classe pesa igual, independente de quantos
    # exemplos ela tem — mais justo para benchmarks com classes desbalanceadas.
    macro_f1 = f1_score(gold_valid, pred_valid, average="macro", labels=LABEL_ORDER, zero_division=0)

    # F1 por classe: mesma coisa, mas separado — útil para ver se o modelo
    # é bom em ENTAILMENT mas péssimo em CONTRADICTION, por exemplo.
    f1_per_class = f1_score(gold_valid, pred_valid, average=None, labels=LABEL_ORDER, zero_division=0)

    # Relatório detalhado com precision, recall e F1 para cada classe.
    # Esse é o relatório que você vai querer incluir em artigos e apresentações.
    report = classification_report(
        gold_valid,
        pred_valid,
        labels=LABEL_ORDER,
        zero_division=0
    )

    # Matriz de confusão: linhas = label real, colunas = label predita.
    # A diagonal principal são os acertos.
    # Fora da diagonal são os erros — onde o modelo se confundiu com o quê.
    conf_matrix = confusion_matrix(gold_valid, pred_valid, labels=LABEL_ORDER)

    return {
        "n_total":     len(predictions),           # total de exemplos avaliados
        "n_valid":     len(valid_pairs),            # exemplos com parse bem-sucedido
        "n_unknown":   n_unknown,                  # exemplos que o parser falhou
        "accuracy":    round(float(accuracy), 4),  # ex: 0.7823
        "macro_f1":    round(float(macro_f1), 4),  # ex: 0.7501
        "f1_per_class": {                           # F1 separado por label
            label: round(float(score), 4)
            for label, score in zip(LABEL_ORDER, f1_per_class)
        },
        "classification_report": report,            # string formatada para exibição
        "confusion_matrix": {                       # dict para serialização em JSON
            "labels": LABEL_ORDER,
            "matrix": conf_matrix.tolist()          # converte numpy array para lista Python
        }
    }


def print_metrics(metrics: dict) -> None:
    """
    Exibe os resultados no terminal de forma legível.
    Separado do cálculo para que compute_metrics() continue
    devolvendo dados puros (sem efeitos colaterais de I/O).
    """
    print("\n" + "=" * 50)
    print("RESULTADOS DO BENCHMARK")
    print("=" * 50)
    print(f"Exemplos avaliados:  {metrics['n_valid']} / {metrics['n_total']}")
    if metrics['n_unknown'] > 0:
        print(f"Parses falhos:       {metrics['n_unknown']} (respostas não reconhecidas)")
    print(f"\nAccuracy:   {metrics['accuracy']:.2%}")
    print(f"Macro-F1:   {metrics['macro_f1']:.2%}")
    print("\nF1 por classe:")
    for label, score in metrics['f1_per_class'].items():
        print(f"  {label:<15} {score:.2%}")
    print("\nRelatório completo:")
    print(metrics['classification_report'])
    print("Matriz de confusão (linhas = real, colunas = predito):")
    labels = metrics['confusion_matrix']['labels']
    matrix = metrics['confusion_matrix']['matrix']
    header = "               " + "  ".join(f"{l[:4]:>6}" for l in labels)
    print(header)
    for label, row in zip(labels, matrix):
        print(f"  {label:<13}" + "  ".join(f"{v:>6}" for v in row))
    print("=" * 50)