"""
CivicIntel Data Models - Policy, Evidence, Forecasting & Portfolio Schemas
"""

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """Source provenance and supporting factual evidence item."""

    source: str = Field(description="Origin system, census document, or empirical survey source.")
    claim: str = Field(description="Specific fact, value, or citation assertion.")
    reference: str | None = Field(default=None, description="Document reference link or standard identifier.")


class PolicyProposal(BaseModel):
    """AI-generated or structured policy intervention proposal."""

    proposal_id: str = Field(description="Unique proposal identifier.")
    title: str = Field(description="Short human-readable title.")
    problem: str = Field(description="Underlying root-cause problem statement.")
    intervention: str = Field(description="Proposed development action or scheme.")
    rationale: str = Field(description="Contextual reasoning and justification.")
    expected_outcomes: list[str] = Field(default_factory=list, description="Projected social/economic outcomes.")
    risks: list[str] = Field(default_factory=list, description="Implementation risks and dependencies.")
    evidence: list[Evidence] = Field(default_factory=list, description="Grounding evidence list.")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Overall proposal confidence score.")


class Forecast(BaseModel):
    """ML/statistical impact forecast for a civic development parameter."""

    metric: str = Field(description="Target metric (e.g. employment_rate, footfall, literacy).")
    prediction: float = Field(description="Point estimate prediction value.")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="Model confidence score.")
    assumptions: list[str] = Field(default_factory=list, description="Explicit modeling assumptions.")


class Portfolio(BaseModel):
    """Optimized budget-constrained portfolio selection of development proposals."""

    selected_proposals: list[str] = Field(default_factory=list, description="List of selected proposal IDs.")
    budget: float = Field(ge=0.0, description="Total allocated budget constraint.")
    estimated_cost: float = Field(ge=0.0, description="Total estimated cost of selected proposals.")
    remaining_budget: float = Field(ge=0.0, description="Unallocated remaining budget balance.")
    constraints: list[str] = Field(default_factory=list, description="Applied constraints (e.g. ward spend cap).")