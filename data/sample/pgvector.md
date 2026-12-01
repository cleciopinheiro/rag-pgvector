# PostgreSQL com pgvector

O pgvector é uma extensão de código aberto que adiciona ao PostgreSQL um tipo de dado `vector` e operadores para busca por similaridade. Com ele, não é preciso manter um banco vetorial separado: os embeddings ficam na mesma base que os dados da aplicação, com transações, backups e controle de acesso que a equipe já conhece.

## Operadores de distância

O pgvector oferece três operadores principais:

- `<->` calcula a distância euclidiana (L2).
- `<#>` calcula o produto interno negativo.
- `<=>` calcula a distância de cosseno.

Uma consulta típica ordena os registros pela distância até o vetor da pergunta e limita o número de resultados, por exemplo `ORDER BY embedding <=> $1 LIMIT 5`.

## Índices: HNSW e IVFFlat

Sem índice, o banco compara a pergunta com todos os vetores, o que é exato mas lento em tabelas grandes. Os índices aproximados resolvem isso.

O **HNSW** (Hierarchical Navigable Small World) constrói um grafo em camadas. Ele tem ótima relação entre velocidade e qualidade de recuperação, pode ser criado com a tabela vazia e não precisa ser reconstruído quando novos dados chegam. A desvantagem é usar mais memória e demorar mais para construir.

O **IVFFlat** divide os vetores em listas (clusters) e busca apenas nas listas mais próximas. Ele constrói mais rápido e usa menos memória, mas deve ser criado depois que a tabela já tem dados, e a qualidade cai se a distribuição dos dados mudar muito.

Para a maioria dos projetos novos, o HNSW é a escolha recomendada. Este projeto usa `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`.

## Parâmetros de busca

O parâmetro `hnsw.ef_search` controla quantos candidatos o HNSW examina por consulta (o padrão é 40). Valores maiores aumentam a precisão e o tempo de resposta.
