# parser.py
# Responsabilidade: converter o texto bruto devolvido pelo LLM
# em uma das três labels válidas do SICK-BR.
#
# Por que isso merece um módulo próprio?
# LLMs não são máquinas determinísticas. Mesmo pedindo "responda com uma palavra",
# o modelo pode devolver:
#   - "entailment" (minúsculas)
#   - "ENTAILMENT." (com ponto final)
#   - "A resposta é ENTAILMENT."
#   - "Entailment - a premissa implica a hipótese"
#
# Toda essa limpeza e normalização fica aqui, isolada e testável.

from prompt import VALID_LABELS   # importa as labels válidas do módulo de prompt


def parse_response(raw_response: str) -> str:
    """
    Tenta extrair a label NLI da resposta bruta do LLM.

    Estratégia (por ordem de preferência):
    1. Normaliza para maiúsculas e vê se a resposta inteira é uma label válida
    2. Procura se alguma das labels aparece em qualquer parte do texto
    3. Se não encontrar nada reconhecível, devolve "UNKNOWN" para análise posterior

    Por que não lançar uma exceção em vez de retornar "UNKNOWN"?
    Porque em um benchmark de milhares de exemplos, um parse falho não deve
    parar o pipeline inteiro. Melhor registrar o problema e continuar,
    depois analisar os UNKNOWNs na fase de análise de erros.
    """

    # Remove espaços nas bordas e converte para maiúsculas
    # para normalizar variações como "entailment" ou " NEUTRAL "
    normalized = raw_response.strip().upper()

    # Caso 1: resposta exata — o modelo foi obediente e devolveu só a palavra
    if normalized in VALID_LABELS:
        return normalized

    # Caso 2: a label está em algum lugar do texto
    # (ex: "A relação é ENTAILMENT porque...")
    for label in VALID_LABELS:
        if label in normalized:
            return label

    # Caso 3: não reconhecemos a resposta
    # Retornamos "UNKNOWN" para poder analisar esses casos depois
    return "UNKNOWN"


def parse_gold_label(raw_label: str) -> str:
    """
    Normaliza a label gold do dataset para o mesmo formato das predições.

    O SICK-BR usa letras maiúsculas, mas é bom normalizar para garantir
    consistência mesmo que o formato do dataset mude no futuro.
    """
    return raw_label.strip().upper()


# Bloco de testes manuais rápidos — rode `python parser.py` para verificar
if __name__ == "__main__":
    casos_de_teste = [
        ("entailment", "ENTAILMENT"),
        ("CONTRADICTION.", "CONTRADICTION"),
        ("A resposta é NEUTRAL.", "NEUTRAL"),
        ("Não sei.", "UNKNOWN"),
        (" neutral ", "NEUTRAL"),
    ]

    for entrada, esperado in casos_de_teste:
        resultado = parse_response(entrada)
        status = "✓" if resultado == esperado else "✗"
        print(f"{status}  parse_response({entrada!r}) = {resultado!r}  (esperado: {esperado!r})")