# O que é RAG (Retrieval-Augmented Generation)

RAG, ou Geração Aumentada por Recuperação, é uma técnica que combina um mecanismo de busca com um modelo de linguagem. Em vez de responder apenas com o que aprendeu no treinamento, o modelo recebe trechos relevantes de uma base de documentos e responde com base neles.

## Por que usar RAG

Modelos de linguagem têm duas limitações conhecidas. A primeira é o conhecimento congelado: o modelo não sabe nada que aconteceu depois da data de corte do treinamento, nem conhece documentos internos de uma empresa. A segunda é a alucinação: quando não sabe a resposta, o modelo pode inventar algo plausível.

O RAG ataca os dois problemas. Os documentos podem ser atualizados a qualquer momento sem treinar o modelo de novo, e a resposta pode citar exatamente o trecho de onde veio cada afirmação, o que permite verificar a informação.

## Como funciona o fluxo

1. **Ingestão**: os documentos são divididos em pedaços menores, chamados chunks.
2. **Embeddings**: cada chunk é transformado em um vetor numérico que representa o seu significado.
3. **Armazenamento**: os vetores são salvos em um banco com suporte a busca vetorial, como o PostgreSQL com a extensão pgvector.
4. **Recuperação**: quando chega uma pergunta, ela também vira um vetor, e o banco devolve os chunks mais próximos.
5. **Geração**: os chunks recuperados são enviados ao modelo junto com a pergunta, e o modelo escreve a resposta citando as fontes.

## RAG versus fine-tuning

Fine-tuning ajusta os pesos do modelo com novos exemplos. É útil para ensinar um estilo ou um formato de saída, mas é caro, lento para atualizar e não garante que o modelo lembre fatos específicos. RAG é mais barato, atualiza na hora e torna a origem da resposta rastreável. Na prática, a maioria dos sistemas de perguntas e respostas sobre documentos usa RAG.
