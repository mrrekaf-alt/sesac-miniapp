from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CauseHypothesis(BaseModel):
    """참고 메모의 단서 하나에 연결된 원인 가설입니다."""

    model_config = ConfigDict(extra="forbid")

    cause: NonBlankText = Field(description="검출된 변동에 대해 가능성으로 표현한 원인 가설")
    memo_evidence: NonBlankText = Field(description="가설과 연결되는 참고 메모의 구체적인 단서")
    verification_data: list[NonBlankText] = Field(
        min_length=1,
        description="이 가설을 확인하거나 반박하기 위해 살펴볼 구체적인 자료",
    )


class CauseAnalysis(BaseModel):
    """가설 목록 또는 근거가 부족할 때의 입력 안내입니다."""

    model_config = ConfigDict(extra="forbid")

    hypotheses: list[CauseHypothesis] = Field(description="근거가 있는 가설 목록. 근거가 부족하면 빈 배열")
    guidance: NonBlankText | None = Field(description="가설이 없을 때 필요한 메모나 자료 안내. 가설이 있으면 null")

    @model_validator(mode="after")
    def check_hypotheses_or_guidance(self) -> Self:
        if bool(self.hypotheses) == bool(self.guidance):
            raise ValueError("가설 목록과 입력 안내 중 하나만 채워야 합니다.")
        return self
