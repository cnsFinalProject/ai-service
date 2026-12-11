from fastapi import APIRouter

# 앱용 API (API-AI-01 ~ 11). 엔드포인트는 명세 확정 후 추가.
router = APIRouter(prefix="/assistant", tags=["assistant"])
