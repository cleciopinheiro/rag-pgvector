import pytest

from ragsearch.db import schema_sql
from ragsearch.search import keyword_terms, reciprocal_rank_fusion


def test_rrf_rewards_items_ranked_well_in_both_lists():
    scores = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[0] == 1  # 1st and 2nd beats 3rd and 1st
    assert ranked[-1] in {2, 4}
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_empty():
    assert reciprocal_rank_fusion([[], []]) == {}


def test_keyword_terms_drop_stopwords_and_duplicates():
    assert keyword_terms("O que é o índice HNSW do pgvector? HNSW!") == [
        "índice",
        "hnsw",
        "pgvector",
    ]


def test_keyword_terms_strip_tsquery_syntax():
    # Operators like & | ! ( ) must never reach to_tsquery.
    assert keyword_terms("a & b | !(drop)") == ["drop"]


@pytest.mark.parametrize("dimension,config", [(0, "simple"), (384, "simple; DROP"), (384, "X")])
def test_schema_sql_rejects_unsafe_values(dimension, config):
    with pytest.raises(ValueError):
        schema_sql(dimension, config)
