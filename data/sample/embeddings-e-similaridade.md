# Embeddings e similaridade semântica

Um embedding é uma lista de números (um vetor) que representa o significado de um texto. Modelos de embedding são treinados para que textos com significados parecidos gerem vetores próximos no espaço, mesmo quando usam palavras diferentes.

Por exemplo, as frases "como cancelar minha assinatura" e "quero encerrar meu plano" quase não compartilham palavras, mas seus embeddings ficam próximos. É isso que permite a busca semântica: encontrar documentos pelo sentido, e não apenas por palavras exatas.

## Medindo a distância entre vetores

A medida mais usada é a similaridade de cosseno, que compara o ângulo entre dois vetores. O valor vai de -1 a 1, e quanto mais perto de 1, mais parecidos são os textos. A distância de cosseno é simplesmente 1 menos a similaridade.

Quando os vetores são normalizados (têm comprimento 1), o produto interno é igual à similaridade de cosseno, o que torna o cálculo mais rápido.

## Escolhendo um modelo de embedding

Alguns critérios importantes:

- **Idioma**: modelos multilíngues, como a família multilingual-e5, funcionam bem em português.
- **Dimensão**: vetores menores (384 dimensões) ocupam menos espaço e são mais rápidos; vetores maiores (1024 ou mais) costumam ser mais precisos.
- **Custo e privacidade**: modelos locais rodam na própria máquina, sem custo por chamada e sem enviar dados para terceiros. Modelos via API costumam ter qualidade maior, mas cobram por token.

## Prefixos de consulta e passagem

Os modelos da família E5 foram treinados com prefixos: o texto dos documentos começa com "passage: " e a pergunta do usuário com "query: ". Esquecer os prefixos piora a qualidade da busca de forma silenciosa, por isso este projeto os adiciona automaticamente.
