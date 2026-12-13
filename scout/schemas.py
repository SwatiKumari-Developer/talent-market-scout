"""Pydantic models: LLM structured outputs + the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------- LLM outputs ----------
class ParsedRequest(BaseModel):
    role: str = Field("", description="Specific job title/role. Empty if not given.")
    location: str = Field("", description="City/region/country. Empty if not given.")
    country: str = Field("", description="Lowercase 2-letter country code (us, gb, in, au, ca, de...). Empty if unknown.")
    seniority: str = ""
    work_mode: str = Field("", description="remote | on-site | hybrid | empty")
    currency: str = Field("", description="Requested currency code, empty if none")
    is_clear: bool = Field(description="True only if role AND location are specific enough to search")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted clarifying questions if not clear")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made when the request is clear enough but not exact")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-4 job title variants to search")
    max_days_old: int = Field(30, description="Only postings newer than this many days")
    target_postings: int = Field(100, description="How many postings we want")


class PostingSkills(BaseModel):
    id: str
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools/certs requested, canonical names")


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class BriefNarrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    recommended_title: str
    outlook: Outlook
    outlook_reason: str = Field(description="One line")


# ---------- Final brief ----------
class Insight(BaseModel):
    statement: str
    confidence: Confidence
    postings_count: int = Field(description="Number of postings behind this insight")


class SalaryBand(BaseModel):
    low: float
    median: float
    high: float
    currency: str
    period: str = "annual"
    based_on_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: str = ""
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed_for_skills: int = 0
    search_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
