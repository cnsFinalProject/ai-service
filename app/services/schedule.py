"""바꿀 일정이 contract의 변경 요청 규칙에 맞는지 보고, 자동 확인 3개를 계산한다."""

from datetime import date

from app.services.cashflow import remaining

MAX_ROWS = 24


def schedule_errors(installments: list[dict], rows: list[dict], today: date) -> list[str]:
    """틀린 점을 LLM이 읽고 고칠 수 있는 문장으로 돌려준다. rows는 {label, due, amount} 줄.

    합계와 마지막 날은 여기서 막지 않는다. 사용자가 시킨 안은 확인 실패로 표시해 저장해야 해서다.
    """
    unfinished = [i for i in installments if remaining(i) > 0]
    now, new = {i["label"] for i in unfinished}, {row["label"] for row in rows}
    errors = []
    if missing := sorted(now - new):
        errors.append(f"안 끝난 회차가 빠졌다: {missing}")
    if unknown := sorted(new - now):
        errors.append(f"없거나 이미 끝난 회차다: {unknown}")
    if any(row["amount"] <= 0 for row in rows):
        errors.append("금액은 0보다 커야 한다")
    left = {i["label"]: remaining(i) for i in unfinished}
    moved = [
        label
        for label in sorted(now & new)
        if sum(row["amount"] for row in rows if row["label"] == label) != left[label]
    ]
    # 합계까지 달라진 안은 사용자가 시킨 것일 수 있어 자동 확인에 맡긴다
    if moved and sum(row["amount"] for row in rows) == sum(left.values()):
        errors.append(f"회차끼리 금액을 옮길 수 없다. 회차마다 남은 돈을 그대로 둔다: {moved}")
    dues = [row["due"] for row in rows]
    if any(due < today.isoformat() for due in dues):
        errors.append(f"오늘({today})보다 이른 날짜가 있다")
    if dues != sorted(dues):
        errors.append("날짜가 위에서 아래로 늘어나야 한다")
    # 끝난 줄까지 센 24줄은 끝난 회차를 아는 contract가 INT-CTR-04에서 본다
    if len(rows) > MAX_ROWS:
        errors.append(f"{MAX_ROWS}줄을 넘었다")
    if sorted((i["label"], i["due"], remaining(i)) for i in unfinished) == sorted(
        (row["label"], row["due"], row["amount"]) for row in rows
    ):
        errors.append("지금 일정과 같다. 바꿀 약속만 넣는다")
    return errors


def total_and_last_day(installments: list[dict]) -> tuple[int, str]:
    unfinished = [i for i in installments if remaining(i) > 0]
    return sum(remaining(i) for i in unfinished), max(i["due"] for i in unfinished)


def run_checks(before: dict[int, list[dict]], after: dict[int, list[dict]], shortfall) -> dict:
    """tb_asst_drft_t의 sum_same_yn · last_ymd_same_yn · pay_psblty_yn. 약속 모두가 맞아야 true."""
    kept = [
        (total_and_last_day(before[cid]), sum(r["amount"] for r in rows), rows[-1]["due"])
        for cid, rows in after.items()
    ]
    return {
        "sumSame": all(old[0] == total for old, total, _ in kept),
        "lastDaySame": all(old[1] == last for old, _, last in kept),
        "payable": shortfall is None,
    }
