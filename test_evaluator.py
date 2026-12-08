import pytest

from evaluator import EndpointContract, Message, evaluate


def a(text):
    return Message("assistant", text)


# --- Existing behaviour ---

def test_custom_contract():
    c = EndpointContract("input", "previous", "profile", ("data", "answer"))
    assert c.build("hi", [Message("user", "hello")], {"tier": "basic"}) == {
        "input": "hi", "previous": [{"role": "user", "content": "hello"}], "profile": {"tier": "basic"}}
    assert c.parse({"data": {"answer": "ok"}}) == "ok"


def test_invalid_response():
    with pytest.raises(ValueError):
        EndpointContract().parse({"response": 1})


def test_metrics():
    assert evaluate([a("HELLO"), a("")], ("hello", "bye")) == {
        "assistant_turns": 2, "nonempty_ratio": 0.5, "required_term_ratio": 0.5}


# --- Term matching (#1-#5) ---

@pytest.mark.parametrize("text,term,expected", [
    ("this", "hi", 0.0),                 # 1: no substring match
    ("say hi!", "hi", 1.0),
    ("I use C++ daily", "c++", 1.0),     # punctuation edge
    ("I use C daily", "c++", 0.0),
    ("Built on .NET.", ".net", 1.0),
    ("STRASSE", "straße", 1.0),          # Unicode casefold
    ("ﬁle", "file", 1.0),                # NFKC
    ("我说中文很好", "中文", 1.0),          # unspaced script
    ("آپ کیسے ہیں", "کیسے", 1.0),          # Urdu
    ("well-known", "known", 1.0),
    ("snake_case", "case", 0.0),
])
def test_term_matching(text, term, expected):
    assert evaluate([a(text)], (term,))["required_term_ratio"] == expected


@pytest.mark.parametrize("term", ["", "   "])
def test_empty_term_rejected(term):  # 2
    with pytest.raises(ValueError):
        evaluate([a("x")], (term,))


def test_term_not_matched_across_replies():  # 3
    assert evaluate([a("good"), a("bye")], ("good bye",))["required_term_ratio"] == 0.0
    assert evaluate([a("good"), a("bye")], ("good", "bye"))["required_term_ratio"] == 1.0


def test_string_terms_rejected():  # 4
    with pytest.raises(TypeError):
        evaluate([a("abc")], "abc")


def test_duplicate_terms_counted_once():  # 5
    assert evaluate([a("a")], ("a", "A", "a", "b"))["required_term_ratio"] == 0.5


# --- Contract (#6-#11) ---

def test_empty_response_path_rejected():  # 6
    with pytest.raises(ValueError):
        EndpointContract(response_path=())


def test_string_response_path_rejected():  # 7
    with pytest.raises(TypeError):
        EndpointContract(response_path="response")


def test_list_response_path_normalized():
    c = EndpointContract(response_path=["a", "b"])
    assert c.response_path == ("a", "b")
    assert hash(c)


def test_nonmapping_payload_rejected():
    with pytest.raises(ValueError):
        EndpointContract().parse("hi")


def test_attributes_deep_copied():  # 8
    attrs = {"n": {"k": 1}}
    req = EndpointContract().build("m", [], attrs)
    req["attributes"]["n"]["k"] = 2
    assert attrs == {"n": {"k": 1}}


def test_non_text_message_rejected():  # 9
    with pytest.raises(TypeError):
        EndpointContract().build(123, [], {})


@pytest.mark.parametrize("history,attrs", [
    ([{"role": "user"}], {}),
    ("hello", {}),
    ([], None),
    ([], ["x"]),
])
def test_bad_build_input_raises_type_error(history, attrs):  # 10
    with pytest.raises(TypeError):
        EndpointContract().build("m", history, attrs)


def test_bad_role_type_raises_type_error():  # 10
    with pytest.raises(TypeError):
        Message(["user"], "x")


@pytest.mark.parametrize("keys", [("history", "history", "x"), ("", "a", "b"), (" ", "a", "b")])
def test_invalid_contract_rejected_at_construction(keys):  # 11
    with pytest.raises(ValueError):
        EndpointContract(*keys)


# --- Empty-input semantics (#12) ---

def test_not_applicable_vs_failed():
    empty = evaluate([])
    assert empty["nonempty_ratio"] is None and empty["required_term_ratio"] is None
    assert evaluate([], ("x",))["required_term_ratio"] == 0.0   # asked, never said: failed
    assert evaluate([a("x")])["required_term_ratio"] is None     # not asked: not applicable


def test_bad_history_rejected():
    with pytest.raises(TypeError):
        evaluate([{"role": "assistant", "content": "x"}])
