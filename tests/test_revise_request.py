import json

from app.agent.loop import revise_request
from app.db.models import Draft, DraftItem


def test_split_rows_go_back_to_the_label_simulate_takes():
    def row(label, amount):
        return {"label": label, "dueDate": "2026-03-05", "amount": amount}

    item = DraftItem(
        contract_id=1,
        before=[row("2-1", 300), row("3", 100)],
        after=[row("2-1-1", 100), row("2-1-2", 200), row("3", 100)],
    )
    request = revise_request(Draft(items=[item]), "5일로 해 줘")["messages"][0][1]
    sent = json.loads(request.splitlines()[0].removeprefix("지금 요청안: "))
    assert [r["label"] for r in sent[0]["schedule"]] == ["2-1", "2-1", "3"]
    assert [r["amount"] for r in sent[0]["schedule"]] == [100, 200, 100]
