"""Unit, negative, and Hypothesis property/fuzz tests for KV commands and codec.

Why test command encoding/decoding so thoroughly?
-------------------------------------------------
In a Raft cluster, every client write is serialized to raw `bytes`, stored in
every node's write-ahead log (WAL), sent over TCP to followers, and decoded by
every replica's `KVStateMachine`. A subtle codec bug -- such as accepting `True`
where an `int` is expected (`isinstance(True, int)` is True in Python!), losing
binary bytes in UTF-8/base64, or crashing with an unhandled exception on corrupt
bytes -- can either corrupt replicated state or crash the entire cluster.

This suite combines:
- **Boundary unit tests**: exact max UTF-8 key size and max binary value size.
- **Negative validation & codec tests**: malformed JSON, extra/missing fields,
  booleans disguised as ints, invalid base64, and oversized values.
- **Hypothesis property & fuzz tests**: auto-generated valid commands/results
  must round-trip losslessly, and arbitrary random byte strings must never raise
  anything other than `CodecError`.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from kv_app.commands import (
    MAX_KEY_BYTES,
    MAX_VALUE_BYTES,
    CasCommand,
    CasResult,
    DeleteCommand,
    DeleteResult,
    KVCommand,
    KVResult,
    PutCommand,
    PutResult,
    StaleRequestResult,
    VersionedValue,
    decode_command,
    decode_result,
    encode_command,
    encode_result,
    validate_expected_version,
    validate_key,
    validate_session,
    validate_value,
    validate_version,
)
from kv_app.errors import CodecError, InvalidKeyError, InvalidValueError

# --- Strategies ---
# Hypothesis generators that build random valid inputs respecting all KV limits
# (UTF-8 key byte budget, arbitrary binary values, positive seq/version numbers).

valid_keys = st.text(
    alphabet=st.characters(blacklist_categories=["Cs"], blacklist_characters="\x00"),
    min_size=1,
    max_size=100,
).filter(lambda s: len(s.encode("utf-8")) <= MAX_KEY_BYTES)
valid_values = st.binary(min_size=0, max_size=512)
valid_client_ids = st.text(min_size=1, max_size=32)
valid_seq_nums = st.integers(min_value=1, max_value=10_000_000)
valid_versions = st.integers(min_value=1, max_value=10_000_000)

valid_versioned_values = st.builds(VersionedValue, value=valid_values, version=valid_versions)

valid_commands: st.SearchStrategy[KVCommand] = st.one_of(
    st.builds(
        PutCommand,
        key=valid_keys,
        value=valid_values,
        client_id=valid_client_ids,
        seq_num=valid_seq_nums,
    ),
    st.builds(
        DeleteCommand,
        key=valid_keys,
        client_id=valid_client_ids,
        seq_num=valid_seq_nums,
    ),
    st.builds(
        CasCommand,
        key=valid_keys,
        expected_version=st.one_of(st.none(), valid_versions),
        new_value=valid_values,
        client_id=valid_client_ids,
        seq_num=valid_seq_nums,
    ),
)


@st.composite
def valid_stale_results(draw: st.DrawFn) -> StaleRequestResult:
    """Generate a valid StaleRequestResult where last_applied_seq >= seq_num."""
    client_id = draw(valid_client_ids)
    seq_num = draw(valid_seq_nums)
    last_applied_seq = draw(st.integers(min_value=seq_num, max_value=seq_num + 1_000))
    return StaleRequestResult(
        client_id=client_id, seq_num=seq_num, last_applied_seq=last_applied_seq
    )


valid_results: st.SearchStrategy[KVResult] = st.one_of(
    st.builds(
        PutResult,
        previous=st.one_of(st.none(), valid_versioned_values),
        version=valid_versions,
    ),
    st.builds(
        DeleteResult,
        existed=st.booleans(),
        previous=st.one_of(st.none(), valid_versioned_values),
    ),
    st.builds(
        CasResult,
        swapped=st.booleans(),
        current=st.one_of(st.none(), valid_versioned_values),
    ),
    valid_stale_results(),
)


def _json_bytes(obj: Any) -> bytes:
    """Serialize a Python dict/list to UTF-8 JSON bytes for negative codec test cases."""
    return json.dumps(obj).encode("utf-8")


# --- Positive unit tests ---


def test_command_round_trips_edge_boundaries() -> None:
    """Verify exact byte-limit keys/values and all command variants encode and decode losslessly."""
    max_utf8_key = "é" * (MAX_KEY_BYTES // 2)  # 2 bytes per char -> exact limit
    assert len(max_utf8_key.encode("utf-8")) == MAX_KEY_BYTES
    max_val = b"\x00\xff" * (MAX_VALUE_BYTES // 2)
    assert len(max_val) == MAX_VALUE_BYTES

    cmds: list[KVCommand] = [
        PutCommand(key=max_utf8_key, value=b"", client_id="c1", seq_num=1),
        PutCommand(key="k", value=max_val, client_id="c1", seq_num=2),
        DeleteCommand(key="k", client_id="c1", seq_num=3),
        CasCommand(
            key="k", expected_version=None, new_value=b"\x01\x02", client_id="c1", seq_num=4
        ),
        CasCommand(key="k", expected_version=42, new_value=b"abc", client_id="c1", seq_num=5),
    ]
    for cmd in cmds:
        assert decode_command(encode_command(cmd)) == cmd


def test_result_round_trips_all_variants() -> None:
    """Verify every KVResult variant (with and without previous values) round-trips cleanly."""
    vv = VersionedValue(value=b"\xde\xad\xbe\xef", version=7)
    results: list[KVResult] = [
        PutResult(previous=None, version=1),
        PutResult(previous=vv, version=8),
        DeleteResult(existed=False, previous=None),
        DeleteResult(existed=True, previous=vv),
        CasResult(swapped=True, current=vv),
        CasResult(swapped=False, current=None),
        StaleRequestResult(client_id="c1", seq_num=2, last_applied_seq=5),
    ]
    for res in results:
        assert decode_result(encode_result(res)) == res


# --- Negative validation tests ---


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "abc\x00def",
        "a" * (MAX_KEY_BYTES + 1),
        "é" * (MAX_KEY_BYTES // 2 + 1),
        "\ud800",  # unpaired surrogate -> UnicodeEncodeError
        123,
    ],
)
def test_validate_key_rejects_invalid(bad_key: Any) -> None:
    """Ensure empty, NUL-containing, over-byte-limit, surrogate, and non-str keys are rejected."""
    with pytest.raises(InvalidKeyError):
        validate_key(bad_key)


@pytest.mark.parametrize("bad_val", [b"x" * (MAX_VALUE_BYTES + 1), "not-bytes", 123, None])
def test_validate_value_rejects_invalid(bad_val: Any) -> None:
    """Ensure oversized binary payloads and non-bytes values are rejected up front."""
    with pytest.raises(InvalidValueError):
        validate_value(bad_val)


@pytest.mark.parametrize(
    ("client_id", "seq_num"),
    [("", 1), (123, 1), ("c1", 0), ("c1", -5), ("c1", True), ("c1", False), ("c1", "1")],
)
def test_validate_session_rejects_invalid(client_id: Any, seq_num: Any) -> None:
    """Ensure session IDs are non-empty strings and seq_nums are positive ints (not bools)."""
    with pytest.raises(ValueError):
        validate_session(client_id, seq_num)


@pytest.mark.parametrize("bad_ver", [0, -1, True, False, "1", 1.5])
def test_validate_versions_reject_invalid(bad_ver: Any) -> None:
    """Ensure versions reject zero, negatives, floats, strings, and Python bools."""
    with pytest.raises(ValueError):
        validate_expected_version(bad_ver)
    with pytest.raises(ValueError):
        validate_version(bad_ver)


def test_stale_request_result_rejects_inverted_seq() -> None:
    """A request can only be stale if the server has already applied a seq_num >= it."""
    with pytest.raises(ValueError):
        StaleRequestResult(client_id="c1", seq_num=5, last_applied_seq=4)


# --- Negative codec tests ---


@pytest.mark.parametrize(
    "bad_payload",
    [
        "not-bytes",
        b"\xff\xfe",  # invalid UTF-8
        b"{not json",
        b"[]",  # non-object JSON
        b'{"op": "unknown"}',
        # put missing / extra / bad types
        _json_bytes({"op": "put", "key": "k", "value": "AA==", "client_id": "c"}),
        _json_bytes(
            {"op": "put", "key": "k", "value": "AA==", "client_id": "c", "seq_num": 1, "x": 1}
        ),
        _json_bytes(
            {"op": "put", "key": "k", "value": "!!!bad-b64!!!", "client_id": "c", "seq_num": 1}
        ),
        _json_bytes({"op": "put", "key": "k", "value": "é", "client_id": "c", "seq_num": 1}),
        _json_bytes({"op": "put", "key": "k", "value": 123, "client_id": "c", "seq_num": 1}),
        _json_bytes({"op": "put", "key": 123, "value": "", "client_id": "c", "seq_num": 1}),
        _json_bytes({"op": "put", "key": "", "value": "", "client_id": "c", "seq_num": 1}),
        _json_bytes({"op": "put", "key": "k", "value": "", "client_id": "c", "seq_num": True}),
        _json_bytes({"op": "put", "key": "k", "value": "", "client_id": "c", "seq_num": 0}),
        # delete / cas bad fields
        _json_bytes({"op": "delete", "key": "k", "client_id": "c", "seq_num": "1"}),
        _json_bytes(
            {
                "op": "cas",
                "key": "k",
                "expected_version": True,
                "new_value": "",
                "client_id": "c",
                "seq_num": 1,
            }
        ),
    ],
)
def test_decode_command_rejects_malformed(bad_payload: Any) -> None:
    """Ensure corrupt, unknown-op, extra-field, or wrong-typed command bytes raise CodecError."""
    with pytest.raises(CodecError):
        decode_command(bad_payload)


@pytest.mark.parametrize(
    "bad_payload",
    [
        b'{"type": "unknown"}',
        _json_bytes({"type": "put", "previous": None, "version": True}),
        _json_bytes({"type": "put", "previous": "bad", "version": 1}),
        _json_bytes({"type": "put", "previous": {"value": "", "version": 0}, "version": 1}),
        _json_bytes({"type": "put", "previous": {"value": "", "version": True}, "version": 1}),
        _json_bytes(
            {"type": "put", "previous": {"value": "", "version": 1, "extra": 1}, "version": 1}
        ),
        _json_bytes({"type": "delete", "existed": 1, "previous": None}),
        _json_bytes({"type": "cas", "swapped": "yes", "current": None}),
        _json_bytes({"type": "stale", "client_id": "c1", "seq_num": 5, "last_applied_seq": 3}),
    ],
)
def test_decode_result_rejects_malformed(bad_payload: Any) -> None:
    """Ensure corrupt or type-confused encoded result payloads raise CodecError."""
    with pytest.raises(CodecError):
        decode_result(bad_payload)


def test_decode_result_rejects_oversized_value() -> None:
    """Verify result decoding enforces MAX_VALUE_BYTES even after base64 decoding."""
    import base64

    oversized_b64 = base64.b64encode(b"a" * (MAX_VALUE_BYTES + 1)).decode("ascii")
    payload = _json_bytes(
        {"type": "put", "previous": {"value": oversized_b64, "version": 1}, "version": 2}
    )
    with pytest.raises(CodecError):
        decode_result(payload)


# --- Hypothesis property & fuzz tests ---


@given(valid_commands)
def test_hypothesis_command_round_trip(cmd: KVCommand) -> None:
    """Property: decode_command(encode_command(cmd)) == cmd for all valid KVCommands."""
    assert decode_command(encode_command(cmd)) == cmd


@given(valid_results)
def test_hypothesis_result_round_trip(res: KVResult) -> None:
    """Property: decode_result(encode_result(res)) == res for all valid KVResults."""
    assert decode_result(encode_result(res)) == res


@given(st.binary(max_size=256))
def test_hypothesis_fuzz_decode_command(raw: bytes) -> None:
    """Fuzz: arbitrary bytes must either raise CodecError or decode to a valid KVCommand."""
    try:
        decoded = decode_command(raw)
    except CodecError:
        return
    assert isinstance(decoded, (PutCommand, DeleteCommand, CasCommand))


@given(st.binary(max_size=256))
def test_hypothesis_fuzz_decode_result(raw: bytes) -> None:
    """Fuzz: arbitrary bytes must either raise CodecError or decode to a valid KVResult."""
    try:
        decoded = decode_result(raw)
    except CodecError:
        return
    assert isinstance(decoded, (PutResult, DeleteResult, CasResult, StaleRequestResult))
