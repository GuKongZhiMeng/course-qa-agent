"""A bounded tool loop with an offline planner for the initial demo."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

from .tools import CardMatch, calculate, search_cards


@dataclass(frozen=True)
class Action:
    name: Literal["search", "calculate", "finish"]
    argument: str = ""


@dataclass
class Observation:
    name: str
    argument: str
    result: str | list[CardMatch]
    ok: bool = True


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    trace: list[Observation] = field(default_factory=list)


class Planner(Protocol):
    def next_action(self, question: str, observations: list[Observation]) -> Action: ...


class DemoPlanner:
    """Show retrieval, explicit arithmetic and stopping without a model key."""

    def next_action(self, question: str, observations: list[Observation]) -> Action:
        if observations:
            return Action("finish")
        request = question.strip()
        if request.startswith("计算"):
            return Action("calculate", request[2:].strip(" ：:？?"))
        return Action("search", request)


def _finish(trace: list[Observation], limit_hit: bool = False) -> Answer:
    lines = []
    citations = []
    for obs in trace:
        if obs.name == "search" and obs.ok:
            for card in obs.result:
                citations.append(card["id"])
                lines.append(f'[{card["id"]}] {card["text"]}')
        elif obs.name == "calculate":
            lines.append(f"{obs.argument} = {obs.result}" if obs.ok else str(obs.result))
    if limit_hit:
        lines.append("已达到操作上限。")
    return Answer("\n".join(lines) or "证据不足，请补充信息或换一种问法。", citations, trace)


def run_agent(question: str, planner: Planner | None = None, max_tools: int = 3) -> Answer:
    planner = planner if planner is not None else DemoPlanner()
    trace, limit_hit = collect_observations(question, planner, max_tools)
    return _finish(trace, limit_hit)


def collect_observations(
    question: str, planner: Planner, max_tools: int = 3
) -> tuple[list[Observation], bool]:
    """Return actual tool observations and whether the budget stopped a call."""
    if max_tools < 0:
        raise ValueError("max_tools 不能为负数。")
    trace = []
    for step in range(max_tools + 1):
        action = planner.next_action(question, list(trace))
        if action.name == "finish":
            return trace, False
        if step == max_tools:
            return trace, True
        if action.name == "search":
            trace.append(Observation("search", action.argument, search_cards(action.argument)))
        elif action.name == "calculate":
            try:
                trace.append(Observation("calculate", action.argument, calculate(action.argument)))
            except ValueError as exc:
                trace.append(Observation("calculate", action.argument, str(exc), ok=False))
        else:
            raise ValueError(f"未知动作：{action.name}")
    raise AssertionError("tool loop did not terminate")
