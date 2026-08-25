
"""
CivicIntel Data Models - Citizen Input & Civic Issue Schemas
"""

from typing import Literal
from pydantic import BaseModel, Field

UrgencyLevel = Literal["low", "medium", "high", "critical"]


class CitizenSubmission(BaseModel):
    """Raw citizen grievance or suggestion intake payload."""

    text: str = Field(min_length=1, description="Raw input text content.")
    language: str | None = Field(default=None, description="Detected or declared ISO language code.")
    location: str | None = Field(default=None, description="Geographic location tag or ward identifier.")


class CivicIssue(BaseModel):
    """Normalized, extracted civic issue record."""

    issue_id: str = Field(description="Unique issue identifier UUID.")
    original_text: str = Field(description="Raw input text from submission.")
    language: str | None = Field(default=None, description="Detected ISO language code.")
    location: str | None = Field(default=None, description="Resolved geographic location or ward.")
    category: str | None = Field(default=None, description="Primary domain category (Health, Education, Roads, Water, etc.).")
    issue_type: str | None = Field(default=None, description="Subcategory issue classification tag.")
    urgency: UrgencyLevel | None = Field(default=None, description="Assessed urgency level.")
    summary: str | None = Field(default=None, description="Normalized English summary.")
    affected_population: int | None = Field(default=None, ge=0, description="Estimated population impacted.")
    claims: list[str] = Field(default_factory=list, description="Extracted factual claims from raw text.")
    source_submission_id: str | None = Field(default=None, description="Reference to source intake record.")