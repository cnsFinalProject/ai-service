from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """환경 변수 → 설정. 로컬은 .env, 배포는 실행 환경에서 주입."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "ai-service"
    database_url: str = "postgresql+psycopg://ai:ai@localhost:5433/ai"
    service_token: str = ""  # contract · trade 내부 API를 부를 때 쓴다
    fake_data: bool = False  # true면 contract · trade 대신 가짜 데이터로 돈다 (로컬 개발용)
    admin_database_url: str = ""  # 켜질 때 도우미 상태 표를 만드는 계정. 비어 있으면 건너뛴다
    openai_api_key: str = ""
    openai_model: str = ""
    openai_fallback_model: str = ""  # 비어 있으면 예비 모델 없이 돈다
    kafka_bootstrap_servers: str = ""  # 비어 있으면 Kafka 없이 뜬다
    langsmith_api_key: str = ""  # 비어 있으면 추적하지 않는다
    contract_base_url: str = "http://localhost:8081"
    trade_base_url: str = "http://localhost:8082"


@lru_cache
def get_settings() -> Settings:
    return Settings()
