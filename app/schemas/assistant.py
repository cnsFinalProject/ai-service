"""앱용 API의 요청 본문."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class _Body(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel)


class SettingsIn(_Body):
    enabled: bool
    consent_version: str | None = Field(None, min_length=1, max_length=20)


class RunIn(_Body):
    contract_ids: list[Annotated[int, Field(gt=0, lt=2**63)]] = Field(min_length=1, max_length=100)
