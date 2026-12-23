"""Local command-line demo."""

import argparse
from dataclasses import asdict
import json

from .model_adapter import ModelError, load_model
from .modes import MODES, answer_question


def main() -> None:
    parser = argparse.ArgumentParser(description="课程问答 Agent")
    parser.add_argument("question", help="要提问的内容")
    parser.add_argument("--trace", action="store_true", help="显示工具记录")
    parser.add_argument("--mode", choices=MODES, default="offline", help="问答模式")
    parser.add_argument("--model-factory", help="模型工厂，格式为 module:function")
    args = parser.parse_args()
    try:
        model = None
        if args.mode != "offline" and args.model_factory:
            model = load_model(args.model_factory)
        result = answer_question(args.question, args.mode, model=model)
    except ModelError as exc:
        parser.exit(1, f"{exc}\n")
    if args.trace:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(result.text)


if __name__ == "__main__":
    main()
