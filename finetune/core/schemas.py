"""模型回答与引用的结构校验。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class VisualAnswerReference(StrictModel):
    source_id: str = Field(pattern=r"^[PT][1-9][0-9]*$")
    quote: str = Field(default="", max_length=1600)


class VisualAnswerClaim(StrictModel):
    text: str = Field(min_length=1, max_length=3000)
    references: list[VisualAnswerReference] = Field(min_length=1, max_length=6)


class VisualAnswerOutput(StrictModel):
    status: Literal["answerable", "insufficient"]
    claims: list[VisualAnswerClaim] = Field(default_factory=list, max_length=10)


class VisualClaimVerdict(StrictModel):
    claim_index: int = Field(ge=0, le=9)
    status: Literal["supported", "partial", "contradicted", "insufficient"]
    reason: str = Field(min_length=1, max_length=2000)


class VisualAnswerReviewOutput(StrictModel):
    verdicts: list[VisualClaimVerdict] = Field(min_length=1, max_length=10)


class EvidenceSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answerable", "insufficient"]
    source_ids: list[Annotated[str, StringConstraints(pattern=r"^[PT][1-9][0-9]*$")]] = Field(max_length=8)
