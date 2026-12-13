"""Pure-Python Bloom filter using SHA-256/MD5 double hashing and bytearray bitmasks."""

from __future__ import annotations

import hashlib
import math
import struct

_HEADER_STRUCT = struct.Struct("!4sQIdQ")
_MAGIC = b"BLF1"


class BloomFilter:
    """Space-efficient probabilistic set membership filter with zero false negatives."""

    def __init__(self, expected_items: int = 50000, false_positive_rate: float = 0.01) -> None:
        if expected_items <= 0:
            raise ValueError(f"expected_items must be positive, got {expected_items}")
        if not (0.0 < false_positive_rate < 1.0):
            raise ValueError(
                f"false_positive_rate must be between 0 and 1 (exclusive), got {false_positive_rate}"
            )

        self.expected_items = int(expected_items)
        self.false_positive_rate = float(false_positive_rate)

        ln2 = math.log(2.0)
        self.m = max(
            1,
            math.ceil(-(self.expected_items * math.log(self.false_positive_rate)) / (ln2 * ln2)),
        )
        self.k = max(1, round((self.m / self.expected_items) * ln2))
        self.bit_array = bytearray((self.m + 7) // 8)

    def _hashes(self, item: str | int) -> tuple[int, int]:
        """Compute double-hash components (h1, h2) using SHA-256 and MD5."""
        raw = str(item).encode("utf-8")
        h1 = int.from_bytes(hashlib.sha256(raw).digest(), "big")
        h2 = int.from_bytes(hashlib.md5(raw).digest(), "big")
        if h2 % self.m == 0:
            h2 = 1
        return h1, h2

    def add(self, item: str | int) -> None:
        """Insert an item into the Bloom filter."""
        h1, h2 = self._hashes(item)
        m = self.m
        bit_array = self.bit_array
        for i in range(self.k):
            bit_idx = (h1 + i * h2) % m
            bit_array[bit_idx >> 3] |= 1 << (bit_idx & 7)

    def might_contain(self, item: str | int) -> bool:
        """Return True if item might be in the set, or False if definitely absent."""
        h1, h2 = self._hashes(item)
        m = self.m
        bit_array = self.bit_array
        for i in range(self.k):
            bit_idx = (h1 + i * h2) % m
            if not (bit_array[bit_idx >> 3] & (1 << (bit_idx & 7))):
                return False
        return True

    def __contains__(self, item: str | int) -> bool:
        return self.might_contain(item)

    def to_bytes(self) -> bytes:
        """Serialize the Bloom filter parameters and bit array into bytes."""
        header = _HEADER_STRUCT.pack(
            _MAGIC,
            self.expected_items,
            self.k,
            self.false_positive_rate,
            self.m,
        )
        return header + bytes(self.bit_array)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        """Reconstruct a BloomFilter instance from serialized bytes."""
        if len(data) < _HEADER_STRUCT.size:
            raise ValueError("Serialized BloomFilter data is truncated.")

        magic, expected_items, k, false_positive_rate, m = _HEADER_STRUCT.unpack_from(data, 0)
        if magic != _MAGIC:
            raise ValueError(f"Invalid BloomFilter magic header: {magic!r}")
        if m <= 0 or k <= 0 or expected_items <= 0 or not (0.0 < false_positive_rate < 1.0):
            raise ValueError("Invalid BloomFilter header parameters.")

        payload = data[_HEADER_STRUCT.size :]
        expected_bytes = (m + 7) // 8
        if len(payload) != expected_bytes:
            raise ValueError(
                f"Corrupted BloomFilter payload size: expected {expected_bytes} bytes, got {len(payload)}"
            )

        instance = cls.__new__(cls)
        instance.expected_items = expected_items
        instance.false_positive_rate = false_positive_rate
        instance.m = m
        instance.k = k
        instance.bit_array = bytearray(payload)
        return instance
