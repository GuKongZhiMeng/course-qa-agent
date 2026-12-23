"""Shared entry point for command-line questions and evaluation."""

from typing import Literal

from .agent import Answer, Observation, collect_observations, run_agent
from .model_adapter import ModelAdapter, ModelError
from .tools import search_cards

Mode = Literal["offline", "direct", "retrieval", "agent"]
MODES: tuple[Mode, ...] = ("offline", "direct", "retrieval", "agent")


def answer_question(
    question: str, mode: Mode = "offline", *, model: ModelAdapter | None = None
) -> Answer:
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode}")
    if mode == "offline":
        return run_agent(question)
    if model is None:
        raise ModelError("模型模式需要使用 --model-factory 指定模型工厂。")

    trace: list[Observation] = []
    limit_hit = False
    if mode == "retrieval":
        trace.append(Observation("search", question, search_cards(question)))
    elif mode == "agent":
        trace, limit_hit = collect_observations(question, model)

    draft = model.answer(question, tuple(trace))
    allowed_ids = {
        card["id"]
        for observation in trace
        if observation.name == "search" and observation.ok
        and isinstance(observation.result, list)
        for card in observation.result
    }
    citations = list(dict.fromkeys(card_id for card_id in draft.citations if card_id in allowed_ids))
    text = draft.text
    if limit_hit:
        text += "\n已达到操作上限。"
    return Answer(text, citations, trace)
