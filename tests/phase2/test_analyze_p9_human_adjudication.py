from phase2.analyze_p9_human_adjudication import parse_label_set


def test_parse_label_set_accepts_bracketed_and_plain_multi_selects():
    assert parse_label_set("[A, B, C, D]") == {"A", "B", "C", "D"}
    assert parse_label_set("A, D") == {"A", "D"}


def test_parse_label_set_treats_none_as_empty():
    assert parse_label_set("[None]") == set()
    assert parse_label_set("None") == set()
    assert parse_label_set(None) == set()
