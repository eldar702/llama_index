import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(text="result"), score=1.0)]


def _node(text: str, score: float = 1.0) -> NodeWithScore:
    return NodeWithScore(node=TextNode(text=text), score=score)


def _rrf_fusion(weights):
    """Build a reciprocal_rerank fusion retriever with the given weights."""
    return QueryFusionRetriever(
        retrievers=[MockRetriever(), MockRetriever()],
        llm=MockLLM(),
        mode="reciprocal_rerank",
        num_queries=1,
        retriever_weights=weights,
    )


def test_reciprocal_rerank_applies_retriever_weights():
    """
    Regression test for #21444.

    ``_reciprocal_rerank_fusion`` must scale each reciprocal-rank
    contribution by the retriever's normalized weight, mirroring how
    ``_relative_score_fusion`` already honors ``retriever_weights``.

    Both docs are at rank 0, so weight is the only differentiator: the
    fused scores must be in the same ratio as the (normalized) weights.
    Before the fix, weights were ignored and both scored ``1/60``, so the
    ratio assertion below fails.
    """
    retriever = _rrf_fusion(weights=[3.0, 1.0])
    results = {("q", 0): [_node("a")], ("q", 1): [_node("b")]}

    fused = {
        nws.node.text: nws.score
        for nws in retriever._reciprocal_rerank_fusion(results)
    }

    # Normalized weights are [0.75, 0.25].
    assert fused["a"] == pytest.approx(0.75 / 60.0)
    assert fused["b"] == pytest.approx(0.25 / 60.0)
    assert fused["a"] == pytest.approx(fused["b"] * 3.0)


def test_reciprocal_rerank_equal_weights_tie():
    """
    With equal weights and a symmetric ranking, the two docs must tie —
    equal weighting must not introduce any ordering artifact.
    """
    results = {
        ("q", 0): [_node("doc_x"), _node("doc_y")],
        ("q", 1): [_node("doc_y"), _node("doc_x")],
    }
    fused = _rrf_fusion(weights=[1.0, 1.0])._reciprocal_rerank_fusion(results)
    scores = {nws.node.text: nws.score for nws in fused}

    assert scores["doc_x"] == pytest.approx(scores["doc_y"])


def test_reciprocal_rerank_zero_weight_suppresses_retriever():
    """
    A retriever weighted 0 must contribute nothing: a doc seen only from
    that retriever scores 0 and ranks behind a doc from a non-zero
    retriever.
    """
    results = {
        ("q", 0): [_node("only_from_r0")],
        ("q", 1): [_node("only_from_r1")],
    }
    fused = _rrf_fusion(weights=[1.0, 0.0])._reciprocal_rerank_fusion(results)
    scores = {nws.node.text: nws.score for nws in fused}

    assert scores["only_from_r0"] > 0
    assert scores["only_from_r1"] == pytest.approx(0.0)
    assert fused[0].node.text == "only_from_r0"


@pytest.mark.asyncio
async def test_aretrieve_uses_async_query_generation():
    async_called = []

    class AsyncTrackingLLM(MockLLM):
        def complete(self, prompt: str, formatted: bool = False, **kwargs):
            raise AssertionError("sync complete() must not be called from _aretrieve")

        async def acomplete(self, prompt: str, formatted: bool = False, **kwargs):
            async_called.append(True)
            return CompletionResponse(text="q1\nq2\nq3")

    retriever = QueryFusionRetriever(
        retrievers=[MockRetriever()],
        llm=AsyncTrackingLLM(),
        num_queries=4,
    )

    await retriever.aretrieve("test query")

    assert async_called
