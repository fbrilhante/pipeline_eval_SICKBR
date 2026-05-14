import os 
import json
import argparse #aceitar argumentos na linha de comando sem instalar nada extra
from pathlib import Path
from tqdm import tqdm # barra de progresso no terminal

from datasets import load_dataset #HugginFace datasets - carrega o SICK-BR automaticamente

from prompt import build_prompt #constroi prompt a partir do par de frases
from llm_client import call_llm # envia o prompt para o LLM (com cache)
from parser import parse_response, parse_gold_label # extrai o label da resposta
from metrics import compute_metrics, print_metrics #calcula e exibe as metricas 


RESULTS_DIR = Path("results")



def run_benchmark(model:str, api_key: str, n_examples: int) -> dict:
    """
    Executa o pipeline completo e devolve as métricas
    
    Parâmetros:
    model: nome do modelo (ex: "claude-haiku...etc)
    api_key: chave da API da anthropic
    n_examples: quantos exemplos avaliar (-1 = todos)
    """

    # ----- 1. Carregando dataset -----
    # load_dataset() baixa automaticamente da HugginFace Hub se nao estiver em cache
    print("Carregando SICK-BR...")
    dataset = load_dataset("eduagarcia/sick-br")

    #usamos o split "test" --- nunca "train".
    #para benchmark, queremos avaliar em dados que o modelo nunca "viu" durante o treinamento
    test_split = dataset["test"]

    if n_examples != -1:
        #.select() do HugginFace funciona como slicing mas com lazy evaluation - # nao carrega o dataset inteiro na memória para pegar os 100 exemplos.
        test_split = test_split.select(range(min(n_examples, len(test_split))))
    
    print(f"Avaliando {len(test_split)} exemplos com modelo '{model}'")

    #Lista para acumular resultados ao longo do loop.
    gold_labels = []#labels corretas do dataset
    predictions = []#predições do llm após parse
    raw_responses = []#respostas brutas do LLM (úteis para analisar erros)

    for example in tqdm(test_split, desc="Classificando"):
        #SICK-BR:
        #sentence_A(premissa), sentence_B(hipótese), entailment_label(gold)

        premise = example["sentence_A"]
        hypothesis = example["sentence_B"]
        gold_label = example["entailment_label"]

        #2a construir o promtp
        #isolado em prompt.py
        prompt = build_prompt(premise, hypothesis)

        #2b. Chamar o LLM(com cache automático)
        #Se já tivermos a resposta em cache, não gasta mais tokens nem tempo de API
        raw = call_llm(prompt, model, api_key=api_key)

        #2c. Extrair o label da resposta bruta
        #O LLM pode responder "ENTAILMENT","entailment", etcc
        #O parser normaliza tuddo isso para a forma que deve ter
        prediction = parse_response(raw)

        #2d. Normalizar a gold label do dataset
        #Garante que a gold e predição estão no mesmo formato para comparação
        gold = parse_gold_label(gold_label)

        #Acumula para calcular métricas no final
        gold_labels.append(gold)
        predictions.append(prediction)
        raw_responses.append(raw)

    #3. Calcular métricas
    metrics = compute_metrics(gold_labels, predictions)

    #Adiciona metadados ao relatório para rastreabilidade
    #(qual modelo, quantos exemplos, quando rodou)
    import datetime
    metrics["metadata"] = {
        "model": model,
        "n_examples": len(test_split),
        "timestamp": datetime.datetime.now().isoformat(),
    }

    return metrics, gold_labels, predictions, raw_responses
    

def save_results(metrics:dict, gold_labels:list, predictions: list, raw_response: list, model: str) -> Path:
    """Salva o relatório completo em JSON na pasta results/
    
        Salvar em JSON para posteriormente comparar resultados de diferentes modelos lado a lado
        fazer gráficos e ter um histórico de experimento"""
    
    RESULTS_DIR.mkdir(exist_ok=True)
    import datetime 
    ts= datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    model_safe = model.replace("/", "-").replace(":", "-")
    result_file = RESULTS_DIR / f"{model_safe}_{ts}.json"

    full_report = {
        **metrics,
        "examples": [
            {
                "gold": gold,
                "prediction": pred,
                "raw_response": raw,
                "correct": gold == pred,
            }
            for gold, pred, raw in zip(gold_labels, predictions, raw_response)
        ]
    
    }
    with open(result_file,"w",encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    return result_file

def main():
    #argparse é da biblioteca padrão do Python

    parser_args = argparse.ArgumentParser(
        description="Benchmark de LLMs no SICK-BR(NLI em português)"
    )

    parser_args.add_argument(
        "--model",
        default="claude-haiku-4-5-20251001",   
        help="Nome do modelo a usar (padrão: claude-haiku-4-5-20251001)"
    )
    parser_args.add_argument(
        "--n",
        type=int,
        default=100,    # 100 exemplos para roda de desenvolvimento rápida
        help="Número de exemplos a avaliar. -1 = todos (padrão: 100)"
    )
    args = parser_args.parse_args()
 
    
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "Variável de ambiente ANTHROPIC_API_KEY não definida.\n"
            "Execute: export ANTHROPIC_API_KEY='sua-chave-aqui'"
        )
 
    # Roda o pipeline completo
    metrics, gold_labels, predictions, raw_responses = run_benchmark(
        model=args.model,
        api_key=api_key,
        n_examples=args.n
    )
 
    # Exibe os resultados no terminal
    print_metrics(metrics)
 
    # Salva em arquivo para análise posterior
    result_file = save_results(metrics, gold_labels, predictions, raw_responses, args.model)
    print(f"\nRelatório salvo em: {result_file}")
 
 
# Esse bloco garante que main() só é chamada quando você roda `python benchmark.py`
# diretamente — não quando outro módulo importa este arquivo.
if __name__ == "__main__":
    main()