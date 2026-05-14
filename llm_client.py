# Responsabilidade: enviar prompts para o LLM e devolver a resposta em texto.
#
# O diferencial aqui é o CACHE:
# O SICK-BR tem ~10 mil exemplos. Se você rodar o benchmark, travar no meio,
# e tiver que recomeçar do zero, pagaria por todas as chamadas novamente.
# O cache salva cada resposta em disco antes de continuar — se o script
# for interrompido, ele retoma de onde parou na próxima execução.

import json         # para serializar o cache em disco como JSON legível
import hashlib      # para gerar uma chave única a partir do prompt
import os           # para criar a pasta de cache se ela não existir
from pathlib import Path  # manipulação de caminhos de forma portável (Windows/Linux/Mac)


# Onde os arquivos de cache ficam guardados.
# Usar uma pasta separada mantém o diretório raiz limpo.
CACHE_DIR = Path("cache")


def _make_cache_key(prompt: str, model: str) -> str:
    """
    Gera um identificador único (hash) para o par (prompt, modelo).

    Por que incluir o modelo na chave?
    Porque o mesmo prompt enviado para modelos diferentes gera respostas diferentes.
    Se você trocar de modelo, o cache antigo não vai contaminar os novos resultados.

    Por que MD5 e não SHA256?
    MD5 é suficiente aqui — não é contexto de segurança, só precisamos de
    uma string curta e única para nome de arquivo.
    """
    content = f"{model}::{prompt}"                        # concatena modelo + prompt
    return hashlib.md5(content.encode()).hexdigest()      # devolve string hexadecimal de 32 chars


def _load_from_cache(cache_key: str) -> str | None:
    """
    Tenta carregar uma resposta já salva do disco.
    Retorna None se não houver cache para essa chave.
    """
    cache_file = CACHE_DIR / f"{cache_key}.json"   # ex: cache/a1b2c3d4...json

    if not cache_file.exists():
        return None  # cache miss — nunca rodamos esse prompt antes

    # Abre e carrega o arquivo JSON com a resposta salva
    with open(cache_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data["response"]  # devolve só o texto da resposta


def _save_to_cache(cache_key: str, prompt: str, response: str) -> None:
    """
    Salva uma resposta nova no disco para uso futuro.
    Guarda também o prompt para facilitar inspeção manual dos arquivos de cache.
    """
    CACHE_DIR.mkdir(exist_ok=True)   # cria a pasta cache/ se ainda não existir

    cache_file = CACHE_DIR / f"{cache_key}.json"

    # Salva um JSON com os três campos: chave, prompt original e resposta
    # indent=2 deixa o arquivo legível se você abrir no editor
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(
            {"key": cache_key, "prompt": prompt, "response": response},
            f,
            ensure_ascii=False,  # preserva caracteres como ã, ç, é no JSON
            indent=2
        )


def call_llm(prompt: str, model: str, api_key: str) -> str:
    """
    Envia o prompt para a API do LLM e devolve a resposta como string.

    Fluxo:
    1. Gera a chave de cache para este prompt + modelo
    2. Verifica se já temos a resposta salva → se sim, devolve do cache
    3. Se não, chama a API, salva no cache e devolve a resposta

    Por que separar a lógica de cache aqui em vez de no benchmark.py?
    Porque o benchmark.py não precisa saber que existe cache — ele só
    pede uma resposta e a recebe. Isso é o princípio de responsabilidade única.
    """
    import anthropic  # importação aqui dentro para não quebrar o arquivo
                      # se o pacote não estiver instalado durante desenvolvimento

    cache_key = _make_cache_key(prompt, model)

    # Tenta o cache primeiro — evita chamada desnecessária à API
    cached = _load_from_cache(cache_key)
    if cached is not None:
        return cached  # cache hit — devolve imediatamente sem gastar tokens

    # Cache miss — precisamos chamar a API de verdade
    client = anthropic.Anthropic(api_key=api_key)

    message = client.messages.create(
        model=model,
        max_tokens=16,
        temperature=0.0,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    # A API da Anthropic devolve uma lista de blocos de conteúdo.
    # O primeiro bloco de tipo "text" tem o texto da resposta.
    response_text = message.content[0].text

    # Salva no cache antes de retornar para garantir que mesmo se
    # der erro logo depois, não perdemos essa chamada
    _save_to_cache(cache_key, prompt, response_text)

    return response_text