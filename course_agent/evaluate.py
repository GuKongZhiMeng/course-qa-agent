"""Run questions through each requested mode and export raw JSON Lines."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal, Sequence, TypedDict

from .agent import Answer
from .model_adapter import ModelAdapter, ModelError, load_model
from .modes import MODES, Mode, answer_question

EXAMPLES = Path(__file__).resolve().parents[1] / "eval" / "examples.json"


class Case(TypedDict):
    id: str
    type: Literal["fact", "calculation", "unanswerable"]
    question: str
    evidence: list[str]
    expected: str


@dataclass
class Record:
    case: Case
    mode: Mode
    answer: Answer | None
    error: str | None


def run_suite(
    cases: Sequence[Case], modes: Sequence[Mode], *, model: ModelAdapter | None = None
) -> list[Record]:
    """Run questions independently. Reference answers stay with the evaluator."""
    if model is None and any(mode != "offline" for mode in modes):
        raise ModelError("评测模型模式时需使用 --model-factory 指定模型工厂。")
    records = []
    for case in cases:
        for mode in modes:
            try:
                answer = answer_question(case["question"], mode, model=model)
            except ModelError as exc:
                records.append(Record(case, mode, None, str(exc)))
            else:
                records.append(Record(case, mode, answer, None))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="导出原始评测记录")
    parser.add_argument("--cases", type=Path, default=EXAMPLES)
    parser.add_argument("--mode", choices=MODES, action="append", help="可重复指定")
    parser.add_argument("--model-factory", help="模型工厂，格式为 module:function")
    parser.add_argument("--output", type=Path, help="将 JSONL 写入 UTF-8 文件")
    args = parser.parse_args()
    modes = args.mode or ["offline"]
    try:
        model = None
        if args.model_factory and any(mode != "offline" for mode in modes):
            model = load_model(args.model_factory)
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        records = run_suite(cases, modes, model=model)
        rows = [json.dumps(asdict(record), ensure_ascii=False) for record in records]
        if args.output:
            args.output.write_text("".join(f"{row}\n" for row in rows), encoding="utf-8")
        else:
            for row in rows:
                print(row)
    except (ModelError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
