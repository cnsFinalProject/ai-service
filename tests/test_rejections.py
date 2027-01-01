"""과거 거절 사유 찾기. 시험용 PostgreSQL(TEST_DATABASE_URL)이 있어야 돈다."""

import json

import pytest
from langchain_core.embeddings import Embeddings
from openai import OpenAIError
from sqlalchemy import select

from app.agent.context import AgentContext
from app.agent.loop import build_agent
from app.api.assistant import get_embedder, get_model
from app.clients.fake import TODAY
from app.db.models import Rejection
from app.main import app
from app.services.rejections import search_rejections
from app.services.settings import forget_user, turn_off, turn_on
from tests.test_agent_loop import FakeModel, calls, finish
from tests.test_ask import with_second_contract
from tests.test_run_api import BASE, READ, backend, client, on, run  # noqa: F401 - 픽스처

SEARCH = ("search_past_rejections", {"contract_id": 1, "query": "늦게 갚기"})
WORDS = ["늦게", "나눠", "이유"]


class FakeEmbedder(Embeddings):
    """WORDS가 들어 있으면 그 칸이 1인 벡터. 같은 낱말이 많을수록 가깝다."""

    def __init__(self):
        self.sent = []

    def embed_documents(self, texts):
        self.sent.append(texts)
        return [[float(w in t) for w in WORDS] + [0.1] + [0.0] * 1532 for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class DownEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise OpenAIError("down")


@pytest.fixture
def embedder(sessions):
    with sessions.begin() as session:
        turn_on(session, 7, "v1")
        turn_on(session, 8, "v1")
    return FakeEmbedder()


def rejection(change_id, reason):
    return {
        "changeId": change_id,
        "kind": "SPLIT",
        "answer": "REJECTED",
        "reason": reason,
        "answeredAt": "2027-01-10T10:00:00+09:00",
    }


def search(sessions, embedder, rejections, user_id=7, lender_id=21):
    return search_rejections(sessions, embedder, user_id, lender_id, rejections, "늦게 갚기")


def test_nearest_three_come_first_and_saved_ones_are_not_sent_again(sessions, embedder):
    old = [
        rejection(1, "나눠 주는 건 싫어요"),
        rejection(2, "늦게 주면 나눠 받는 셈이라 싫은 이유예요"),
        rejection(3, "늦게 주는 건 안 돼요"),
        rejection(4, None),
    ]
    first = search(sessions, embedder, old)
    assert first == [old[2]["reason"], old[1]["reason"], old[0]["reason"]]

    again = search(sessions, embedder, [*old, rejection(5, "늦게는 곤란해요")])
    assert len(again) == 3
    assert set(again[:2]) == {old[2]["reason"], "늦게는 곤란해요"}
    assert embedder.sent[1] == ["늦게는 곤란해요", "늦게 갚기"]


def test_only_this_pair_is_searched(sessions, embedder):
    search(sessions, embedder, [rejection(1, "늦게 주면 안 돼요")])
    search(sessions, embedder, [rejection(2, "늦게 싫어요")], lender_id=22)
    search(sessions, embedder, [rejection(3, "늦게 별로예요")], user_id=8)
    assert search(sessions, embedder, []) == ["늦게 주면 안 돼요"]


def test_nothing_to_search_calls_no_embedding(sessions, embedder):
    assert search(sessions, embedder, []) == []
    assert embedder.sent == []


def test_account_number_is_masked_before_sending(sessions, embedder):
    [reason] = search(sessions, embedder, [rejection(1, "11012345678901로 늦게 말고 바로 줘요")])
    assert reason == "***로 늦게 말고 바로 줘요"
    assert embedder.sent[0][0] == reason
    with sessions() as session:
        [saved] = session.scalars(select(Rejection))
        assert (saved.reason, saved.model_name) == (reason, "text-embedding-3-small")


def test_tool_reads_other_contracts_of_the_same_lender_only(sessions, embedder, backend):  # noqa: F811
    with_second_contract(backend)
    first, other = backend.contracts[7]
    same_lender = {**first, "contractId": 3, "rejections": [rejection(1, "늦게 주면 안 돼요")]}
    other["rejections"] = [rejection(2, "늦게 싫어요")]
    backend.contracts[7].append(same_lender)
    backend.installments[3] = []
    backend.balance[7] += 500000
    context = AgentContext(7, TODAY, backend, sessions=sessions, embedder=embedder)
    result = build_agent(FakeModel(messages=iter([calls(SEARCH), *finish()]))).invoke(
        {"messages": [("user", "요청안 만들어 줘요")]}, context=context
    )
    [found] = [m for m in result["messages"] if m.name == "search_past_rejections"]
    assert json.loads(found.content) == {"reasons": ["늦게 주면 안 돼요"]}


@pytest.mark.parametrize("fake", [FakeEmbedder, DownEmbedder])
def test_run_finishes_even_when_embedding_fails(on, sessions, backend, fake):  # noqa: F811
    backend.contracts[7][0]["rejections"] = [rejection(1, "늦게 주면 안 돼요")]
    model = FakeModel(messages=iter([READ, calls(SEARCH), *finish()]))
    app.dependency_overrides |= {get_model: lambda: model, get_embedder: fake}
    run(on)
    assert on.get(f"{BASE}/runs/latest").json()["run"]["status"] == "SUCCEEDED"
    with sessions() as session:
        assert len(session.scalars(select(Rejection)).all()) == (fake is FakeEmbedder)


def test_withdrawal_erases_reasons_on_both_sides_but_turning_off_keeps_them(sessions, embedder):
    search(sessions, embedder, [rejection(1, "빌린 쪽")], user_id=7, lender_id=21)
    search(sessions, embedder, [rejection(2, "빌려준 쪽")], user_id=8, lender_id=7)
    search(sessions, embedder, [rejection(3, "남의 것")], user_id=8, lender_id=21)

    def left():
        with sessions() as session:
            return set(session.scalars(select(Rejection.change_id)))

    with sessions.begin() as session:
        turn_off(session, 7)
    assert left() == {1, 2, 3}
    with sessions.begin() as session:
        forget_user(session, 7)
    assert left() == {3}


def test_reasons_are_not_saved_again_after_withdrawal(sessions, embedder):
    embed = type(embedder).embed_documents

    class Leaving(FakeEmbedder):
        def embed_documents(self, *args, **kwargs):
            with sessions.begin() as session:
                forget_user(session, 7)
            return embed(self, *args, **kwargs)

    search(sessions, Leaving(), [rejection(1, "이유")])
    with sessions() as session:
        assert session.scalars(select(Rejection)).all() == []
