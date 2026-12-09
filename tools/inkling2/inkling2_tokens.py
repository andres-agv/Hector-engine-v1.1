#!/usr/bin/env python3
"""Casos para comparar el tokenizer del HNF con el de transformers (INK_TOKENS de inkling2_dump).

    inkling2_tokens.py <carpeta del checkpoint> <fichero de salida>

Una línea por caso: el texto en base64, un tabulador y los ids que da transformers, sin tokens
especiales añadidos. Textos en varios idiomas, código, números, espacios raros, emojis y las marcas
de la plantilla escritas tal cual.
"""
import base64
import sys

from transformers import AutoTokenizer

CASOS = [
    'Hello, world!', 'The quick brown fox jumps over the lazy dog.', '  dos espacios  y\ttabulador\n\nlíneas',
    '¿Qué tal estás? Ñandú, pingüino, acción.', 'Größe, Straße, naïve café', 'Привет, мир! Как дела?',
    '日本語のテキストと中文混合', '한국어 문장입니다.', 'مرحبا بالعالم', 'नमस्ते दुनिया',
    'def f(x):\n    return x ** 2  # cuadrado\n', 'for (int i = 0; i < n; ++i) { a[i] = b[i] * 3.14159f; }',
    '1234567890 3.141592653589793 1,000,000 -42 0x1F', 'emoji 🎉🚀👍🏽 y ZWJ 👨‍👩‍👧', "It's we're they'll I'd",
    '<|message_user|><|content_text|>hola<|end_message|>', 'https://example.com/path?a=1&b=2#frag',
    '\n\n\n', ' ', 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'Mixed CASE and camelCaseIdentifiers_with_snake',
]


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    with open(sys.argv[2], 'w') as f:
        for texto in CASOS:
            ids = tok.encode(texto, add_special_tokens=False)
            f.write(base64.b64encode(texto.encode()).decode() + '\t' + ' '.join(map(str, ids)) + '\n')
    print(f'{len(CASOS)} casos en {sys.argv[2]}')


if __name__ == '__main__':
    main()
