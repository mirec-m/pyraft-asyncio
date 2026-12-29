"""Typed exceptions for the linearizable KV store application.

Keeping application-level errors separate from Raft transport/consensus errors
(like ``NotLeaderError`` or ``LeadershipLostError``) makes it clear which
failures are caller mistakes (invalid key/value), serialization bugs, or
cluster-level availability problems.
"""


class KVError(Exception):
    """Base class for all KV store errors."""


class InvalidKeyError(KVError):
    """Raised when a key violates validation constraints.

    Keys must be non-empty valid UTF-8 strings without NUL bytes and within
    ``MAX_KEY_BYTES``. Failing fast before submitting to Raft keeps invalid
    operations out of the replicated log.
    """


class InvalidValueError(KVError):
    """Raised when a value violates validation constraints.

    Values must be raw ``bytes`` within ``MAX_VALUE_BYTES``.
    """


class CodecError(KVError):
    """Raised when encoding or decoding a KV command, result, or snapshot fails.

    This signals corrupted or malformed payloads rather than a transient
    network or leadership issue, so clients should not blindly retry it.
    """


class ClusterUnavailableError(KVError):
    """Raised when a KVClient exhausts retries without reaching a healthy leader.

    Common causes include a network partition that prevents forming a quorum,
    too many stopped nodes, or an election taking longer than the configured
    retry budget.
    """


class KVTimeoutError(KVError):
    """Raised when a KV operation exceeds its timeout."""


class StaleSequenceError(KVError):
    """Raised when a mutation sequence number is older than the client's last applied seq.

    The state machine only retains the response for each client's most recent
    sequence number (``last_applied_seq``). Receiving a smaller ``seq_num``
    means the client already moved on to a newer request, so the server can no
    longer replay the older result safely.
    """

    def __init__(self, client_id: str, seq_num: int, last_applied_seq: int) -> None:
        self.client_id = client_id
        self.seq_num = seq_num
        self.last_applied_seq = last_applied_seq
        super().__init__(
            f"Stale seq_num {seq_num} for client {client_id!r} (last applied: {last_applied_seq})"
        )
