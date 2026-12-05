from orbitdocs.generation.prompts import INSUFFICIENT, SYSTEM_PROMPT, build_messages, select_context
from orbitdocs.types import Hit
from tests.helpers import make_chunk


def hits(*texts: str) -> list[Hit]:
    return [Hit(make_chunk(i, t, pages=(i,)), 1.0 / i, i, "rerank") for i, t in enumerate(texts, 1)]


def test_context_is_cut_at_the_character_budget_in_rank_order():
    chosen = select_context(hits("a" * 40, "b" * 40, "c" * 40), max_chars=100)
    assert [h.rank for h in chosen] == [1, 2]


def test_the_first_passage_is_always_kept():
    assert len(select_context(hits("x" * 500), max_chars=10)) == 1


def test_messages_number_passages_and_name_the_source():
    system, user = build_messages("What mass?", hits("first passage", "second passage"))
    assert system.role == "system" and system.content == SYSTEM_PROMPT
    assert "[C1] CDS > 2. Specification (p. 1)\nfirst passage" in user.content
    assert "[C2]" in user.content
    assert user.content.rstrip().endswith("Question: What mass?")


def test_system_prompt_defines_the_abstention_token():
    assert INSUFFICIENT in SYSTEM_PROMPT
