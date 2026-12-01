# Busca híbrida e Reciprocal Rank Fusion

A busca semântica é ótima para entender a intenção da pergunta, mas pode falhar em termos exatos: códigos de produto, siglas, nomes próprios e números de versão. Já a busca por palavras-chave (full-text search) acerta esses termos exatos, mas não entende sinônimos.

A busca híbrida executa as duas e combina os resultados, aproveitando o melhor de cada uma.

## Full-text search no PostgreSQL

O PostgreSQL tem busca textual nativa. O texto é convertido em um `tsvector` (lista de termos normalizados) e a pergunta em um `tsquery`. O operador `@@` verifica se há correspondência, e a função `ts_rank_cd` dá uma nota de relevância. Um índice GIN sobre a coluna `tsvector` deixa a busca rápida.

## Reciprocal Rank Fusion (RRF)

O problema de combinar as duas buscas é que as notas estão em escalas diferentes: a similaridade de cosseno vai de -1 a 1, enquanto o `ts_rank_cd` não tem limite fixo. O RRF evita esse problema usando apenas a posição de cada resultado em cada lista.

A fórmula é: para cada documento, some `1 / (k + posição)` em todas as listas em que ele aparece. O valor de `k` costuma ser 60. Um documento que aparece bem colocado nas duas listas recebe a maior nota final.

O RRF é simples, não precisa de ajuste fino e, em vários benchmarks, supera combinações mais sofisticadas baseadas em normalização de notas.
