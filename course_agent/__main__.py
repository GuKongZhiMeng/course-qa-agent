"""Local command-line demo."""

import argparse
from dataclasses import asdict
import json

from .agent import run_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="课程问答 Agent 离线演示")
    parser.add_argument("question", help="要提问的内容")
    parser.add_argument("--trace", action="store_true", help="显示工具记录")
    args = parser.parse_args()
    result = run_agent(args.question)
    if args.trace:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(result.text)


if __name__ == "__main__":
    main()
