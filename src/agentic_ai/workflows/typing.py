from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class ResearchPlan:
    topic: str
    research_summary: str
    suggested_steps: List[str]

