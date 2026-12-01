"""Stage 2b — campaign rules.

Campaign mode: the agent reads the owner's campaign document once (answer cached by the document's
hash under work/_campaign/, shared by every video in the batch) and the result bounds moment
selection. Personal mode or no brief: writes an empty result so downstream stages have one place to look.
"""

from __future__ import annotations

import json
from pathlib import Path

from clipforge.campaign import CampaignRules, campaign_request
from clipforge.job import Job
from clipforge.llm import client as llm
from clipforge.llm.agent import AgentContext, input_hash
from clipforge.log import get_logger
from clipforge.runner import REGISTRY


@REGISTRY.register("campaign", config_sections=("brief", "llm"), version=1)
def run(job: Job, out: Path) -> dict:
    cfg, log = job.config, get_logger(job)
    brief = cfg.brief
    if brief is None or brief.mode != "campaign":
        (out / "campaign.json").write_text(json.dumps({"mode": brief.mode if brief else "none", "rules": None}))
        return {"mode": brief.mode if brief else "none"}

    # One shared question for the whole batch: the agent reads the document once, whichever video asks first.
    # The cache key is the request hash, so a changed document, platform list or playbook asks again.
    request = campaign_request(brief, brief.campaign_doc.read_text(encoding="utf-8", errors="replace"))
    key = input_hash(request)[:16]
    shared_dir = cfg.paths.work_root / "_campaign"
    shared = shared_dir / f"{key}.json"
    if shared.exists():
        rules = CampaignRules.model_validate_json(shared.read_text())
        log.info("campaign.cached", key=key)
    else:
        client = llm.make_client(provider=cfg.llm.provider, cli_model=cfg.llm.cli_model,
                                 agent=AgentContext(shared_dir, "campaign", brief, cfg.llm.agent_bundle))
        rules = llm.complete_many(client, [request])["campaign"]
        shared_dir.mkdir(parents=True, exist_ok=True)
        shared.write_text(rules.model_dump_json(indent=2))
        log.info("campaign.read", key=key, campaign=rules.campaign)
    (out / "campaign.json").write_text(json.dumps({"mode": "campaign", "key": key, "rules": rules.model_dump()}, indent=2))
    return {"mode": "campaign", "campaign": rules.campaign}
