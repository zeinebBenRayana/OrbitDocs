from orbitdocs.generation.citations import (
    claims_by_marker,
    extract_markers,
    strip_markers,
    validate_answer,
)
from tests.helpers import make_chunk

CONTEXT = {
    "C1": make_chunk(
        1, "A 3U CubeSat shall not exceed a mass of 6.00 kg. The envelope is 10 x 10 x 34 cm."
    ),
    "C2": make_chunk(2, "The RBF pin shall be removed after integration into the dispenser."),
}


def test_extracts_single_and_grouped_markers_in_order():
    assert extract_markers("a [C2] b [C1, C3] c [C2]") == ["C2", "C1", "C3", "C2"]
    assert extract_markers("no markers here [1] (C1)") == []


def test_strip_markers():
    assert strip_markers("Mass is 6 kg [C1][C2].") == "Mass is 6 kg ."


def test_clean_answer_has_no_warnings():
    v = validate_answer("A 3U CubeSat shall not exceed a mass of 6.00 kg [C1].", CONTEXT)
    assert v.clean and v.cited_markers == ["C1"] and v.warnings() == []


def test_a_marker_after_the_full_stop_still_cites_its_sentence():
    v = validate_answer("A 3U CubeSat shall not exceed a mass of 6.00 kg. [C1]", CONTEXT)
    assert v.clean


def test_a_trailing_marker_does_not_leak_onto_the_next_sentence():
    v = validate_answer(
        "A 3U CubeSat shall not exceed a mass of 6.00 kg. [C1] It also needs a deployable antenna.",
        CONTEXT,
    )
    assert v.uncited_sentences == ["It also needs a deployable antenna."]


def test_unknown_marker_is_reported():
    v = validate_answer("The pin is removed after integration [C7].", CONTEXT)
    assert v.invalid_markers == ["C7"]
    assert any("not provided" in w for w in v.warnings())


def test_uncited_sentence_is_flagged():
    v = validate_answer(
        "A 3U CubeSat shall not exceed a mass of 6.00 kg [C1]. It also needs a deployable antenna.",
        CONTEXT,
    )
    assert v.uncited_sentences == ["It also needs a deployable antenna."]


def test_number_not_in_cited_passage_is_flagged():
    v = validate_answer("A 3U CubeSat shall not exceed a mass of 7.50 kg [C1].", CONTEXT)
    assert v.unsupported_numbers and v.unsupported_numbers[0][1] == 7.5


def test_citing_the_wrong_passage_is_weak_support():
    v = validate_answer("A 3U CubeSat shall not exceed a mass of 6.00 kg [C2].", CONTEXT)
    assert v.weak_sentences


def test_a_statement_of_absence_needs_no_citation():
    v = validate_answer(
        "A 3U CubeSat shall not exceed a mass of 6.00 kg [C1]. "
        "The passages do not specify the thermal limits.",
        CONTEXT,
    )
    assert not v.uncited_sentences


def test_answer_without_any_citation_is_not_clean():
    v = validate_answer("The limit is six kilograms for a three unit satellite.", CONTEXT)
    assert not v.clean
    assert "The answer cites no source passage." in v.warnings()


NAMED = {
    "C1": make_chunk(
        1,
        "The CubeSat shall be designed with three independent inhibits to RF transmission.",
        title="CDS Rev 14.1",
    ),
    "C2": make_chunk(2, "Rails shall have a minimum width of 8.5mm on each face.", title="CDS"),
}


def test_a_number_in_the_document_name_is_not_invented():
    v = validate_answer(
        "Rev 14.1 requires three independent inhibits to RF transmission [C1].", NAMED
    )
    assert v.clean, v.warnings()


def test_a_number_written_with_its_unit_is_found():
    v = validate_answer("Rails shall have a minimum width of 8.5 mm on each face [C2].", NAMED)
    assert not v.unsupported_numbers


def test_an_ordinal_is_not_mistaken_for_a_number():
    v = validate_answer("Rails shall have a minimum width on the 2nd face [C2].", NAMED)
    assert not v.unsupported_numbers


def test_list_numbering_is_not_a_claim():
    v = validate_answer(
        "Rails shall meet two requirements: 1) a minimum width of 8.5 mm on each face [C2].\n"
        "2) Rails shall have a minimum width on each face [C2].",
        NAMED,
    )
    assert not v.unsupported_numbers


def test_a_real_number_after_a_list_marker_is_still_checked():
    v = validate_answer(
        "Rails shall meet two requirements: 1) a width of 9 mm on each face [C2].", NAMED
    )
    assert [n for _, n in v.unsupported_numbers] == [9.0]


def test_a_lead_in_ending_in_a_colon_needs_no_citation():
    v = validate_answer(
        "The rails must satisfy the following requirements:\n"
        "Rails shall have a minimum width of 8.5 mm on each face [C2].",
        NAMED,
    )
    assert not v.uncited_sentences


def test_a_statement_that_something_is_not_covered_needs_no_citation():
    v = validate_answer(
        "Rails shall have a minimum width of 8.5 mm on each face [C2]. "
        "The passages do not cover other mechanical interfaces.",
        NAMED,
    )
    assert not v.uncited_sentences


def test_claims_are_grouped_by_the_passage_that_cites_them():
    answer = (
        "A 3U CubeSat shall not exceed a mass of 6.00 kg [C1]. "
        "The RBF pin is removed after integration into the dispenser [C2][C1]. "
        "The passages do not describe the antenna design."
    )
    claims = claims_by_marker(answer)
    assert claims["C1"] == [
        "A 3U CubeSat shall not exceed a mass of 6.00 kg.",
        "The RBF pin is removed after integration into the dispenser.",
    ]
    assert claims["C2"] == ["The RBF pin is removed after integration into the dispenser."]
    assert set(claims) == {"C1", "C2"}  # the statement of absence points at nothing


def test_claims_skip_lead_ins_and_drop_list_numbers():
    answer = (
        "The deployables must wait as follows:\n"
        "1) Wait at least 30 minutes after the deployment switches are activated [C1]."
    )
    assert claims_by_marker(answer) == {
        "C1": ["Wait at least 30 minutes after the deployment switches are activated."]
    }
