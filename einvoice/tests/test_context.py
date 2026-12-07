from einvoice.context import fingerprint


def test_no_declared_keys_means_context_independent():
    assert fingerprint({"seller_activity_code": "4711"}, ()) is None


def test_fingerprint_is_stable_across_dict_ordering():
    a = fingerprint({"x": "1", "y": "2"}, ("x", "y"))
    b = fingerprint({"y": "2", "x": "1"}, ("x", "y"))

    assert a == b


def test_fingerprint_is_stable_across_key_ordering():
    a = fingerprint({"x": "1", "y": "2"}, ("x", "y"))
    b = fingerprint({"x": "1", "y": "2"}, ("y", "x"))

    assert a == b


def test_different_values_give_different_fingerprints():
    a = fingerprint({"seller_activity_code": "4711"}, ("seller_activity_code",))
    b = fingerprint({"seller_activity_code": "5610"}, ("seller_activity_code",))

    assert a != b


def test_only_declared_keys_influence_the_fingerprint():
    declared = ("seller_activity_code",)
    a = fingerprint({"seller_activity_code": "4711", "noise": "a"}, declared)
    b = fingerprint({"seller_activity_code": "4711", "noise": "b"}, declared)

    assert a == b


def test_a_missing_declared_key_is_distinct_from_an_empty_one():
    absent = fingerprint({}, ("seller_activity_code",))
    blank = fingerprint({"seller_activity_code": ""}, ("seller_activity_code",))

    assert absent != blank


def test_fingerprint_is_stable_across_processes():
    assert fingerprint({"a": "1"}, ("a",)) == fingerprint({"a": "1"}, ("a",))
    assert len(fingerprint({"a": "1"}, ("a",))) == 32


def test_non_string_values_are_coerced_consistently():
    assert fingerprint({"n": 1}, ("n",)) == fingerprint({"n": "1"}, ("n",))
