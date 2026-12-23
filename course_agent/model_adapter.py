"""Contract for the model backend implemented by the model owner."""

from dataclasses import dataclass, field
from importlib import import_module
from typing import Protocol, Sequence

from .agent import Observation, Planner


@dataclass
class Draft:
    text: str
    citations: list[str] = field(default_factory=list)


class ModelError(RuntimeError):
    """An expected failure such as a timeout or invalid model output."""


class ModelAdapter(Planner, Protocol):
    def answer(self, question: str, observations: Sequence[Observation]) -> Draft:
        """Generate a final answer from the question and actual observations."""
        ...


def load_model(factory_path: str) -> ModelAdapter:
    """Call a zero-argument factory in an installed or local Python module."""
    module_name, separator, factory_name = factory_path.partition(":")
    if not separator or not module_name or not factory_name:
        raise ModelError("模型工厂格式应为 module:function。")
    try:
        factory = getattr(import_module(module_name), factory_name)
    except (ImportError, AttributeError) as exc:
        raise ModelError(f"找不到模型工厂 {factory_path}。") from exc
    if not callable(factory):
        raise ModelError(f"模型工厂不可调用：{factory_path}。")
    model = factory()
    if not all(callable(getattr(model, name, None)) for name in ("next_action", "answer")):
        raise ModelError("模型工厂必须返回包含 next_action 和 answer 的实例。")
    return model
