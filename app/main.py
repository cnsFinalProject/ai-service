import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.assistant import get_backend, get_today
from app.api.assistant import router as assistant_router
from app.api.errors import add_error_handlers
from app.core.config import get_settings
from app.core.tracing import start_tracing
from app.db.session import create_checkpoint_tables, get_sessions
from app.events.worker import EventWorker

settings = get_settings()
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 없어도 서버는 떠서, 알리지 않으면 사용자가 도우미를 눌러 500을 받을 때에야 안다
    needed = ["openai_api_key", "openai_model"] + ["service_token"] * (not settings.fake_data)
    if missing := [name.upper() for name in needed if not getattr(settings, name)]:
        log.error("설정이 비어 있어 도우미가 돌지 않는다: %s", ", ".join(missing))
    start_tracing(settings.langsmith_api_key, settings.app_name)
    if settings.admin_database_url:
        create_checkpoint_tables(settings.admin_database_url)
    if not settings.kafka_bootstrap_servers:
        yield
        return
    worker = EventWorker(settings.kafka_bootstrap_servers, get_sessions(), get_backend, get_today)
    worker.start()
    yield
    worker.stop()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(assistant_router)
add_error_handlers(app)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "UP"}
