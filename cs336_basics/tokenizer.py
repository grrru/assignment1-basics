from collections.abc import Iterable, Iterator
import json
import re

import regex

from cs336_basics import common
from cs336_basics.common import CHAR_TO_BYTE


class Tokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ) -> None:

        self.vocab = vocab
        self.merges = merges
        self.reverse_vocab: dict[bytes, int] = {v: k for k, v in vocab.items()}
        self.merges_dict: dict[tuple[bytes, bytes], int] = {merges[i]: i for i in range(len(merges))}

        if special_tokens is None:
            special_tokens = []

        # special_token validation
        del_st: list[int] = [
            i
            for i in range(len(special_tokens) - 1, -1, -1)
            if special_tokens[i].encode("utf-8") not in self.reverse_vocab
        ]
        for del_i in del_st:
            del special_tokens[del_i]

        special_tokens.sort(key=len, reverse=True)
        self.special_tokens = special_tokens

        if self.special_tokens:
            self.special_tokens_re = re.compile(f"({'|'.join(map(re.escape, self.special_tokens))})")
        else:
            self.special_tokens_re = None

        self.token_cache: dict[bytes, list[int]] = {}

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        # 1. vocab
        vocab: dict[int, bytes] = {}
        with open(file=vocab_filepath, encoding="utf-8") as f:
            raw_vocab: dict[str, int] = json.load(f)

        for k, id in raw_vocab.items():
            vocab[id] = b"".join([CHAR_TO_BYTE[s].to_bytes() for s in k])

        # 2. merges
        merges: list[tuple[bytes, bytes]] = []
        with open(file=merges_filepath, encoding="utf-8") as f:
            for line in f:
                raws: list[str] = line.rstrip().split(" ")
                if len(raws) != 2:
                    print(f"merge must be a pair: {len(raws)}")
                    continue

                merges.append(
                    (
                        b"".join([CHAR_TO_BYTE[s].to_bytes() for s in raws[0]]),
                        b"".join([CHAR_TO_BYTE[s].to_bytes() for s in raws[1]]),
                    )
                )

        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Enocde an input text into a sequence of token IDs.
        """
        tli: list[str] = []
        if self.special_tokens_re is None:
            tli.append(text)
        else:
            tli = self.special_tokens_re.split(text)

        res: list[int] = []
        for tli_i in range(len(tli)):
            seq = tli[tli_i]
            if tli_i % 2 == 1:
                # special_tokens
                res.append(self.reverse_vocab[seq.encode("utf-8")])
                continue

            for match in regex.finditer(pattern=common.PRE_TOKENIZATION_PATTERN, string=seq):
                tokens = match.group().encode("utf-8")
                if tokens in self.token_cache:
                    res.extend(self.token_cache.get(tokens))
                    continue

                token_bytes = [tokens[i : i + 1] for i in range(len(tokens))]

                # find merges
                while True:
                    merge_bytes: list[bytes] = []
                    merge_idx = len(self.merges)
                    i = 0
                    for i in range(len(token_bytes) - 1):
                        if (token_bytes[i], token_bytes[i + 1]) in self.merges_dict:
                            merge_idx = min(merge_idx, self.merges_dict.get((token_bytes[i], token_bytes[i + 1])))

                    if merge_idx == len(self.merges):
                        break

                    i = 0
                    while i < len(token_bytes):
                        if (
                            i != len(token_bytes) - 1
                            and self.merges_dict.get((token_bytes[i], token_bytes[i + 1]), merge_idx + 1) <= merge_idx
                        ):
                            merge_bytes.append(b"".join((token_bytes[i], token_bytes[i + 1])))
                            i += 2
                        else:
                            merge_bytes.append(token_bytes[i])
                            i += 1

                    token_bytes = merge_bytes

                ids: list[int] = []
                for b in token_bytes:
                    ids.append(self.reverse_vocab.get(b))

                self.token_cache[tokens] = ids
                res.extend(ids)

        return res

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of strings (e.g., a Python file handle),
        return a generator that lazily yields token IDs.
        This is required for memory-efficient tokenization of large files
        that we cannot directly load into memory.
        """
        for line in iterable:
            for id in self.encode(line):
                yield id

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of token IDs into text."""
        res: list[bytes] = []
        for id in ids:
            d_id = id
            if id not in self.vocab:
                print(f"Invalid id: {id}")
                d_id = 0

            res.append(self.vocab[id])

        return b"".join(res).decode(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    tokenizer = Tokenizer.from_files(
        "artifacts/owt_vocab.json",
        "artifacts/owt_merges.txt",
        ["<|endoftext|>"],
    )

    test_string = "Hello, how are you?"
    ids = tokenizer.encode(test_string)
    print([tokenizer.decode([x]) for x in ids])
