"""Search local course cards and compute one arithmetic operation."""

import json
import operator
from pathlib import Path
import re
from typing import TypedDict
import unicodedata

CARDS_PATH = Path(__file__).resolve().parents[1] / "data" / "cards.json"
OPERANDS = re.compile(
    r"\s*([+-]?[0-9]{1,8}(?:\.[0-9]{1,6})?)\s*([+*/-])\s*"
    r"([+-]?[0-9]{1,8}(?:\.[0-9]{1,6})?)\s*"
)
OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


class CardMatch(TypedDict):
    id: str
    title: str
    text: str


class Card(CardMatch):
    keywords: list[str]


def _fold(text: str) -> str:
    """Normalize text before keyword matching.

    Full-width characters and letter case should not decide whether a card is
    found, and spaces inside a query should not split a keyword.
    """
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def search_cards(query: str, limit: int = 2) -> list[CardMatch]:
    """Return short matches ranked by the number of matching keywords.

    Matching ignores case, character width and whitespace. A card without a
    matching keyword is omitted; equal scores are ordered by card ID.
    """
    folded = _fold(query)
    if not folded or limit <= 0:
        return []
    cards: list[Card] = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    ranked = sorted(
        ((sum(bool(needle) and needle in folded for needle in map(_fold, card["keywords"])), card)
         for card in cards),
        key=lambda pair: (-pair[0], pair[1]["id"]),
    )
    return [
        CardMatch(id=card["id"], title=card["title"], text=card["text"])
        for score, card in ranked if score
    ][:limit]


def calculate(expression: str) -> str:
    match = OPERANDS.fullmatch(expression)
    if not match:
        raise ValueError("计算器只接受两个数字和一个 +、-、* 或 /。")
    left, symbol, right = match.groups()
    try:
        result = OPERATIONS[symbol](float(left), float(right))
    except ZeroDivisionError as exc:
        raise ValueError("除数不能为 0。") from exc
    return format(result, ".15g")
