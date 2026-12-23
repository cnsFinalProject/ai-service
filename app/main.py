from fastapi import FastAPI

from app.api.assistant import router as assistant_router
from app.api.errors import add_error_handlers
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(title=settings.app_name)
app.include_router(assistant_router)
add_error_handlers(app)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "UP"}
