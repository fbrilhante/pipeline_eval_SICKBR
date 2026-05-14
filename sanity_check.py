# sanity_check.py
# Teste de sanidade: verifica se o LiteLLM produz as mesmas predições
# que o SDK oficial da Anthropic quando recebem o mesmo input.
#
# OBJETIVO: validar que a camada de abstração do LiteLLM não introduz
# viés mensurável nas predições. Se essa validação passar com Claude,
# podemos confiar que vai passar com qualquer outro provedor.
#
# Como rodar:
#   export ANTHROPIC_API_KEY="sua-chave"
#   python sanity_check.py

import os
import json
from datasets import load_dataset

import anthropic                  # SDK oficial da Anthropic
from litellm import completion    # camada de abstração

from prompt import build_prompt
from parser import parse_response


# Parâmetros do teste
# Usamos os mesmos parâmetros nas duas chamadas para garantir
# que a única variável seja a "via" pela qual o modelo é acessado
MODEL_ANTHROPIC = "claude-haiku-4-5-20251001"   # como a SDK chama
MODEL_LITELLM   = "anthropic/claude-haiku-4-5-20251001"  # LiteLLM precisa do prefixo do provedor
N_EXAMPLES = 50                                  # tamanho da amostra
MAX_TOKENS = 16                                  # mesmo limite das duas
TEMPERATURE = 0.0                                # determinístico — crucial


def call_via_sdk(prompt: str, api_key: str) -> str:
    """
    Chama o Claude diretamente via SDK oficial da Anthropic.
    Esta é a versão 'ground truth' — a forma idiomática de chamar o Claude.
    """
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=MODEL_ANTHROPIC,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


def call_via_litellm(prompt: str) -> str:
    """
    Chama o Claude através do LiteLLM.
    LiteLLM lê a key automaticamente da variável ANTHROPIC_API_KEY.
    """
    response = completion(
        model=MODEL_LITELLM,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def run_sanity_check():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Defina ANTHROPIC_API_KEY antes de rodar")

    # Carrega 50 exemplos do split de teste do SICK-BR
    print(f"Carregando {N_EXAMPLES} exemplos do SICK-BR...")
    dataset = load_dataset("eduagarcia/sick-br")
    examples = dataset["test"].select(range(N_EXAMPLES))

    # Estruturas para coletar comparações
    resultados = []
    n_predicoes_iguais   = 0    # SDK e LiteLLM chegaram na mesma label?
    n_respostas_brutas_iguais = 0   # As strings brutas batem exatamente?

    print("Rodando comparação SDK vs LiteLLM...\n")

    for i, example in enumerate(examples):
        prompt = build_prompt(example["sentence_A"], example["sentence_B"])

        # Chama as duas vias com EXATAMENTE o mesmo prompt e parâmetros
        resposta_sdk     = call_via_sdk(prompt, api_key)
        resposta_litellm = call_via_litellm(prompt)

        # Extrai as labels finais usando o mesmo parser
        # (isolamos qualquer variação a APENAS a chamada de API)
        pred_sdk     = parse_response(resposta_sdk)
        pred_litellm = parse_response(resposta_litellm)

        # Contabiliza
        predicoes_iguais        = (pred_sdk == pred_litellm)
        respostas_brutas_iguais = (resposta_sdk.strip() == resposta_litellm.strip())

        if predicoes_iguais:
            n_predicoes_iguais += 1
        if respostas_brutas_iguais:
            n_respostas_brutas_iguais += 1

        resultados.append({
            "idx": i,
            "premise":      example["sentence_A"],
            "hypothesis":   example["sentence_B"],
            "gold":         example["entailment_label"],
            "sdk_raw":      resposta_sdk,
            "litellm_raw":  resposta_litellm,
            "sdk_pred":     pred_sdk,
            "litellm_pred": pred_litellm,
            "predicoes_iguais":        predicoes_iguais,
            "respostas_brutas_iguais": respostas_brutas_iguais,
        })

        # Feedback visual
        status = "✓" if predicoes_iguais else "✗ DIVERGÊNCIA"
        print(f"{i+1:3d}/{N_EXAMPLES}  {status}  SDK={pred_sdk:<14}  LiteLLM={pred_litellm}")

    # --- Sumário ---
    print("\n" + "=" * 60)
    print("RESULTADO DO TESTE DE SANIDADE")
    print("=" * 60)
    print(f"Total de exemplos:                  {N_EXAMPLES}")
    print(f"Mesma label predita:                {n_predicoes_iguais}/{N_EXAMPLES} "
          f"({n_predicoes_iguais/N_EXAMPLES:.1%})")
    print(f"Mesma resposta bruta caractere-por-caractere: "
          f"{n_respostas_brutas_iguais}/{N_EXAMPLES} ({n_respostas_brutas_iguais/N_EXAMPLES:.1%})")

    # Interpretação
    if n_predicoes_iguais == N_EXAMPLES:
        print("\n✓ APROVADO: as duas vias produzem predições idênticas.")
        print("  LiteLLM não introduz viés mensurável no pipeline.")
    elif n_predicoes_iguais / N_EXAMPLES >= 0.95:
        print("\n⚠ APROVADO COM RESSALVAS: divergências mínimas, dentro do ruído esperado.")
        print("  Documentar a taxa de concordância no artigo.")
    else:
        print("\n✗ REPROVADO: divergências significativas. Investigar antes de usar LiteLLM.")

    # Salva resultados detalhados para inspeção
    with open("sanity_check_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_examples": N_EXAMPLES,
            "n_predicoes_iguais":        n_predicoes_iguais,
            "n_respostas_brutas_iguais": n_respostas_brutas_iguais,
            "model": MODEL_ANTHROPIC,
            "temperature": TEMPERATURE,
            "examples": resultados
        }, f, ensure_ascii=False, indent=2)

    print(f"\nResultados detalhados salvos em: sanity_check_results.json")
    print("=" * 60)


if __name__ == "__main__":
    run_sanity_check()
