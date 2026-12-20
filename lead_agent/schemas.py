"""Pydantic models: the LLM's structured-output contract and the pipeline's result types."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TeamMember(BaseModel):
    name: str = Field(description="Full name exactly as written on the site.")
    role: Optional[str] = Field(
        default=None, description="Job title / role, e.g. 'Co-founder & CEO'. Null if unknown."
    )
    linkedin_url: Optional[str] = Field(
        default=None,
        description=(
            "LinkedIn profile URL (linkedin.com/in/...). ONLY a URL that literally appears in "
            "the provided content. Null otherwise - never guess or construct one."
        ),
    )


class CompanyIntel(BaseModel):
    """What the LLM must return (enforced via forced tool-calling + JSON Schema)."""

    company_overview: str = Field(
        description="Concise summary of what the company does, in exactly 2 sentences."
    )
    target_audience: str = Field(
        description=(
            "Ideal customer profile: who the product is built for, "
            "e.g. 'Developers building backend applications'."
        )
    )
    contact_emails: list[str] = Field(
        default_factory=list,
        description=(
            "Generic/public contact emails (contact@, sales@, support@, ...) that literally "
            "appear in the content. Empty list if none."
        ),
    )
    leadership: list[TeamMember] = Field(
        default_factory=list,
        description=(
            "Founders, executives and named team members who work AT this company. "
            "Exclude people quoted as customers/partners (testimonials, case studies)."
        ),
    )
    data_confidence_score: float = Field(
        description=(
            "Estimated quality/completeness of this extraction, from 0.0 to 1.0. "
            "1.0 = every field clearly supported by the content; 0.0 = almost nothing found."
        )
    )

    @field_validator("data_confidence_score", mode="before")
    @classmethod
    def _clamp_score(cls, v):  # models occasionally return 85 or "0.8"
        try:
            v = float(v)
        except (TypeError, ValueError):
            return 0.0
        if v > 1.0 and v <= 100.0:
            v = v / 100.0
        return max(0.0, min(1.0, round(v, 2)))


class UsageStats(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class PageInfo(BaseModel):
    url: str
    http_status: Optional[int] = None
    ok: bool
    clean_chars: int = 0
    error: Optional[str] = None


class DomainResult(BaseModel):
    domain: str
    status: Literal["success", "partial", "failed"]
    data: Optional[CompanyIntel] = None
    pages: list[PageInfo] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    elapsed_seconds: float = 0.0
