"""Property-based tests: any input either works or raises TypeError/ValueError."""
from hypothesis import given
from hypothesis import strategies as st

from evaluator import ROLES, EndpointContract, Message, evaluate

json_scalars = st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text()
json_values = st.recursive(
    json_scalars,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=5), inner, max_size=4),
    max_leaves=20,
)
anything = json_values | st.tuples(json_values) | st.sets(st.integers())
messages = st.builds(Message, st.sampled_from(sorted(ROLES)), st.text())
keys = st.text(min_size=1, max_size=8).filter(str.strip)


@given(st.text(max_size=8), st.text(max_size=8), st.text(max_size=8), anything)
def test_contract_construction_never_crashes(m, h, at, path):
    try:
        EndpointContract(m, h, at, path)
    except (TypeError, ValueError):
        pass


@given(anything)
def test_message_construction_never_crashes(value):
    for args in ((value, "x"), ("user", value)):
        try:
            Message(*args)
        except (TypeError, ValueError):
            pass


@given(st.lists(keys, min_size=1, max_size=4), json_values)
def test_parse_returns_text_or_value_error(path, payload):
    contract = EndpointContract(response_path=tuple(path))
    try:
        assert isinstance(contract.parse(payload), str)
    except ValueError:
        pass


@given(st.lists(keys, min_size=1, max_size=4), st.text())
def test_parse_roundtrip(path, answer):
    payload = answer
    for key in reversed(path):
        payload = {key: payload}
    assert EndpointContract(response_path=tuple(path)).parse(payload) == answer


@given(st.text(), st.lists(messages, max_size=5), st.dictionaries(st.text(), json_values, max_size=4))
def test_build_does_not_alias_inputs(message, history, attrs):
    req = EndpointContract().build(message, history, attrs)
    assert req["message"] == message
    assert req["history"] == [{"role": m.role, "content": m.content} for m in history]
    assert req["attributes"] == attrs
    for key, value in attrs.items():
        if isinstance(value, (list, dict)):
            assert req["attributes"][key] is not value


@given(st.lists(messages, max_size=6), st.lists(st.text(min_size=1).filter(str.strip), max_size=5))
def test_evaluate_ratios_bounded(history, terms):
    result = evaluate(history, terms)
    assert result["assistant_turns"] == sum(m.role == "assistant" for m in history)
    for key in ("nonempty_ratio", "required_term_ratio"):
        assert result[key] is None or 0.0 <= result[key] <= 1.0


@given(st.lists(messages, max_size=6), st.lists(st.text(min_size=1).filter(str.strip), max_size=5))
def test_evaluate_order_and_case_invariant(history, terms):
    base = evaluate(history, terms)["required_term_ratio"]
    assert evaluate(history, list(reversed(terms)))["required_term_ratio"] == base
    assert evaluate(history, [t.upper() for t in terms] + terms)["required_term_ratio"] == base


@given(st.text(min_size=1).filter(str.strip))
def test_reply_containing_only_term_matches(term):
    assert evaluate([Message("assistant", term)], [term])["required_term_ratio"] == 1.0
