"""루프가 정한 일정을 저장할 요청안으로 바꾼다. 제목 · 종류 · 회차 이름은 LLM이 아니라 여기서 정한다."""

from collections import defaultdict
from datetime import date

from app.db.models import Draft, DraftItem
from app.services.cashflow import remaining

KIND_NAMES = {"SPLIT": "회차 나누기", "POSTPONE": "날짜 미루기", "BOTH": "나누기·미루기"}


def build_draft(user_id: int, saved: dict, contracts: list[dict], chosen: set[int]) -> Draft:
    by_id = {c["contractId"]: c for c in contracts}
    items, kinds, days = [], set(), []
    for item in saved["items"]:
        contract = by_id[item["contractId"]]
        before = _unfinished(item["before"])
        after = _by_no(item["after"])
        for no, rows in before.items():
            if kind := _change(rows, after[no]):
                kinds.add(kind)
                days.append(date.fromisoformat(rows[0]["due"]))
        items.append(
            DraftItem(
                contract_id=contract["contractId"],
                lender_id=contract["lenderId"],
                chosen=contract["contractId"] in chosen,
                before=_labeled(before, before),
                after=_labeled(before, after),
                reason=item["reason"],
                message=item["message"],
            )
        )
    kind = kinds.pop() if len(kinds) == 1 else "BOTH"
    first_day = min(days)
    more = f" 외 {len(items) - 1}개" if len(items) > 1 else ""
    checks = saved["checks"]
    return Draft(
        user_id=user_id,
        title=f"{first_day.month}/{first_day.day} {KIND_NAMES[kind]}{more}",
        kind=kind,
        sum_same=checks["sumSame"],
        last_day_same=checks["lastDaySame"],
        payable=checks["payable"],
        change_requests_left=min(_requests_left(by_id[i.contract_id]["limits"]) for i in items),
        items=items,
    )


def change_request(before: list[dict], after: list[dict]) -> tuple[str, list[dict]]:
    """약속 하나의 바꾼 일정을 contract에 보낼 종류와 회차 줄로 바꾼다."""
    old, new = _unfinished(before), _by_no(after)
    # contract에는 BOTH가 없어, 하나라도 나누면 SPLIT으로 보낸다
    split = any(_change(rows, new[no]) == "SPLIT" for no, rows in old.items())
    return "SPLIT" if split else "POSTPONE", _labeled(old, new)


def _unfinished(installments: list[dict]) -> dict[int, list[dict]]:
    return _by_no([{**i, "amount": remaining(i)} for i in installments if remaining(i) > 0])


def _requests_left(limits: dict) -> int:
    return max(0, limits["requestsMax"] - limits["requestsInCurrent"])


def _change(old: list[dict], new: list[dict]) -> str | None:
    if len(new) != len(old):
        return "SPLIT"
    same = [(r["due"], r["amount"]) for r in old] == [(r["due"], r["amount"]) for r in new]
    return None if same else "POSTPONE"


def _labeled(before: dict[int, list[dict]], rows: dict[int, list[dict]]) -> list[dict]:
    """화면에 보일 회차 이름을 붙인다. 2회차를 나누면 2-1 · 2-2, 안 나눴으면 2."""
    labeled = []
    for no, group in sorted(rows.items()):
        first = before[no][0]["subNo"]
        whole = len(group) == 1 and first == 1
        labeled += [
            {
                "label": str(no) if whole else f"{no}-{first + i}",
                "dueDate": row["due"],
                "amount": row["amount"],
            }
            for i, row in enumerate(group)
        ]
    return labeled


def _by_no(rows: list[dict]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["due"]):
        groups[row["no"]].append(row)
    return groups
