# prompt.py
# Responsabilidade única: transformar um par de frases em um prompt de texto.
#
# Por que um arquivo separado?
# Porque o prompt é a parte que você vai querer mudar com mais frequência —
# testar zero-shot vs few-shot, adicionar definições, mudar o idioma das instruções.
# Deixar isso isolado significa que você nunca precisa tocar nos outros módulos
# quando experimenta variações de prompt.

# As três labels que o SICK-BR usa. Definidas aqui como constantes
# para evitar strings mágicas espalhadas pelo código.
VALID_LABELS = {"ENTAILMENT", "CONTRADICTION", "NEUTRAL"}


def build_prompt(premise: str, hypothesis: str) -> str:
    """
    Recebe uma premissa e uma hipótese e devolve o prompt completo
    que será enviado ao LLM.

    Por que retornar uma string simples?
    Porque facilita testar e inspecionar o prompt sem precisar chamar a API.
    Você pode printar o resultado aqui e ver exatamente o que o LLM recebe.
    """

    # O prompt tem três partes:
    # 1. Instrução — diz ao modelo o que fazer e qual o formato esperado
    # 2. Definições — evita ambiguidade nas labels (principalmente NEUTRAL)
    # 3. O par de frases — os dados reais do SICK-BR
    #
    # Por que incluir as definições?
    # Modelos tendem a interpretar NEUTRAL de forma diferente sem contexto.
    # Deixar explícito reduz variância na resposta.

    prompt = f"""Classifique a relação lógica entre a premissa e a hipótese abaixo.

Definições:
- ENTAILMENT: a premissa implica necessariamente a hipótese (se a premissa for verdadeira, a hipótese também é)
- CONTRADICTION: a premissa contradiz diretamente a hipótese (as duas não podem ser verdadeiras ao mesmo tempo)
- NEUTRAL: a premissa não implica nem contradiz a hipótese

Premissa: {premise}
Hipótese: {hypothesis}

Responda com exatamente uma palavra: ENTAILMENT, CONTRADICTION ou NEUTRAL."""

    return prompt


# Por que ter esse bloco de teste aqui?
# Permite rodar `python prompt.py` diretamente para ver o prompt gerado
# sem precisar executar o pipeline inteiro. Útil para depuração rápida.
if __name__ == "__main__":
    exemplo_premissa  = "Um cervo selvagem está pulando uma cerca."
    exemplo_hipotese  = "Um cervo está pulando uma cerca."
    print(build_prompt(exemplo_premissa, exemplo_hipotese))