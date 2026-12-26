"""Typed exceptions for the linearizable KV store application."""


class KVError(Exception):
    """Base class for all KV store errors."""


class InvalidKeyError(KVError):
    """Raised when a key violates validation constraints."""


class InvalidValueError(KVError):
    """Raised when a value violates validation constraints."""


class CodecError(KVError):
    """Raised when encoding or decoding a KV command/result fails."""


class ClusterUnavailableError(KVError):
    """Raised when a KVClient exhausts retries without reaching a healthy leader."""


class KVTimeoutError(KVError):
    """Raised when a KV operation exceeds its timeout."""


class StaleSequenceError(KVError):
    """Raised when a mutation sequence number is older than the client's last applied seq."""

    def __init__(self, client_id: str, seq_num: int, last_applied_seq: int) -> None:
        self.client_id = client_id
        self.seq_num = seq_num
        self.last_applied_seq = last_applied_seq
        super().__init__(
            f"Stale seq_num {seq_num} for client {client_id!r} (last applied: {last_applied_seq})"
        )
