"""Campaign rules (D-17, D-21): the owner's campaign document, read once by the agent and turned
into data. Precedence when sources disagree: campaign document > brief > config.yaml."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from clipforge.brief import Brief
from clipforge.config import Clips
from clipforge.job import Job
from clipforge.llm.client import LlmRequest, load_playbook


class CampaignRules(BaseModel):
    campaign: str = Field("", description="campaign / brand name, e.g. Acme")
    required_mentions: list[str] = Field(default_factory=list, description="@handles or names that must appear")
    required_lines: list[str] = Field(default_factory=list, description="exact lines such as #Ad that must appear")
    max_tags: int | None = Field(None, description="maximum number of hashtags, if stated")
    min_seconds: float | None = Field(None, description="minimum clip length, if stated")
    max_seconds: float | None = Field(None, description="maximum clip length, if stated")
    banned: list[str] = Field(default_factory=list, description="banned elements, e.g. AI voiceover")
    provided_captions: list[str] = Field(default_factory=list, description="captions the document supplies, verbatim")
    caption_style: str = Field("", description="how captions must be written when none are supplied")
    selection_notes: str = Field("", description="what the clips must show or feature, in plain words")


def campaign_request(brief: Brief, doc_text: str) -> LlmRequest:
    user = (
        f"Read this campaign rules/content document for a clipping campaign (platforms: "
        f"{', '.join(brief.platforms)}). Extract the rules as data. Leave a field empty when the document "
        f"does not say; never invent a rule. Copy required lines and provided captions verbatim.\n\n"
        f"DOCUMENT\n{doc_text}")
    return LlmRequest(key="campaign", system=load_playbook(), user=user, schema=CampaignRules)


def apply_to_clips(clips: Clips, rules: CampaignRules | None) -> Clips:
    """Campaign length limits override config. They are made consistent: a minimum above the maximum
    widens the maximum (+30 s), and nothing exceeds hard_max_seconds (the platform ceiling)."""
    if rules is None or (rules.min_seconds is None and rules.max_seconds is None):
        return clips
    hard = clips.hard_max_seconds
    lo = min(rules.min_seconds if rules.min_seconds is not None else clips.min_seconds, hard)
    hi = rules.max_seconds if rules.max_seconds is not None else clips.max_seconds
    if rules.min_seconds is not None and lo >= hi:
        hi = lo + 30
    hi = min(hi, hard)
    return clips.model_copy(update={"min_seconds": lo, "max_seconds": hi,
                                    "story_max_seconds": max(clips.story_max_seconds, hi)})


def load_campaign(job: Job) -> CampaignRules | None:
    path = job.stage_dir("campaign") / "campaign.json"
    if not path.exists():
        return None
    rules = json.loads(path.read_text()).get("rules")
    return CampaignRules.model_validate(rules) if rules else None
