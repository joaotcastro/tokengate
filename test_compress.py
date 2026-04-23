#!/usr/bin/env python3
"""Quick test of TokenGate compression without Ollama dependency."""

import sys
sys.path.insert(0, '.')

from main import compress_messages, count_tokens_approx, _rule_compress

async def test():
    # Test rule-based compression directly
    text = ('Olá, estou a tentar resolver um problema com o meu código Python '
            'que está a correr num servidor Ubuntu 22.04. Tenho uma lista de '
            'dicionários com dados de utilizadores, cada dicionário tem as chaves '
            'nome, email, status, data_registo, categoria. Quero filtrar apenas '
            'os registos onde o valor da chave status é exatamente ativo e depois '
            'ordenar por data_registo descendente. Já tentei usar um for loop com '
            'if mas está muito lento quando a lista tem mais de 10000 elementos. '
            'Podes ajudar-me a optimizar isto? Também preciso de exportar o '
            'resultado para CSV com cabeçalhos em português.')

    print("=== Rule-based compression ===")
    print(f"Original: {len(text)} chars, ~{count_tokens_approx(text)} tokens")
    print(f"Text: {text[:100]}...")
    print()

    compressed = _rule_compress(text)
    print(f"Compressed: {len(compressed)} chars, ~{count_tokens_approx(compressed)} tokens")
    print(f"Saved: {count_tokens_approx(text) - count_tokens_approx(compressed)} tokens")
    print(f"Text: {compressed[:100]}...")
    print()

    # Test full pipeline with messages
    msgs = [
        {'role': 'system', 'content': 'You are helpful.'},
        {'role': 'user', 'content': text},
    ]
    comp, stats = await compress_messages('demo', msgs)
    print(f"Full pipeline: {stats['original_tokens']} -> {stats['compressed_tokens']} ({stats['method']})")
    print(f"Saved: {stats['saved']} tokens")

    # Test many messages
    msgs2 = [
        {'role': 'user', 'content': 'Como instalar Docker no Ubuntu? Preciso para um projeto de desenvolvimento.'},
        {'role': 'assistant', 'content': 'Usa: sudo apt update && sudo apt install docker.io -y. Depois adiciona o teu user ao grupo docker: sudo usermod -aG docker $USER'},
        {'role': 'user', 'content': 'Já instalei mas dá erro de permissão quando corro docker ps. O que falta?'},
        {'role': 'assistant', 'content': 'Precisas de fazer logout e login novamente para o grupo docker fazer efeito. Ou corre: newgrp docker'},
        {'role': 'user', 'content': 'Funcionou! Agora quero correr um container nginx. Qual o comando?'},
        {'role': 'assistant', 'content': 'docker run -d -p 80:80 --name my-nginx nginx'},
        {'role': 'user', 'content': 'E se quiser montar um volume para o html?'},
        {'role': 'assistant', 'content': 'docker run -d -p 80:80 -v /caminho/local:/usr/share/nginx/html --name my-nginx nginx'},
        {'role': 'user', 'content': 'Perfeito. E como vejo os logs do container?'},
        {'role': 'assistant', 'content': 'docker logs my-nginx. Para seguir em tempo real: docker logs -f my-nginx'},
        {'role': 'user', 'content': 'Agora quero fazer deploy automático com docker-compose. Tens um exemplo simples?'},
        {'role': 'assistant', 'content': 'version: "3"\nservices:\n  nginx:\n    image: nginx\n    ports:\n      - "80:80"\n    volumes:\n      - ./html:/usr/share/nginx/html'},
    ]
    orig2 = sum(count_tokens_approx(m['content']) for m in msgs2)
    comp2, stats2 = await compress_messages('demo2', msgs2)
    print()
    print(f"=== 12 messages ===")
    print(f"Original: {orig2} tokens, {len(msgs2)} msgs")
    print(f"Compressed: {stats2['compressed_tokens']} tokens, {len(comp2)} msgs")
    print(f"Saved: {stats2['saved']} ({stats2['method']})")
    for i,m in enumerate(comp2):
        tag = ' [SUM]' if m.get('_summarized') else ''
        print(f"  {i}: {m['role']}{tag} {m['content'][:90]}...")

if __name__ == "__main__":
    import asyncio
    asyncio.run(test())
