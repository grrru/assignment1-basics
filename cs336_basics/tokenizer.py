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
        self.reverse_vocab: dict[bytes, int] = {}
        for k, v in vocab.items():
            self.reverse_vocab[v] = k

        if special_tokens is None:
            special_tokens = []

        # special_token validation
        del_st: list[int] = []
        for i in range(len(special_tokens) - 1, -1, -1):
            st = special_tokens[i]
            if st.encode("utf-8") not in self.reverse_vocab:
                del_st.append(i)

        for i in del_st:
            del special_tokens[i]

        special_tokens.sort(key=len, reverse=True)
        self.special_tokens = special_tokens

        if self.special_tokens:
            self.special_tokens_re = re.compile(f"({'|'.join(map(re.escape, self.special_tokens))})")
        else:
            self.special_tokens_re = None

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
        for idx in range(len(tli)):
            seq = tli[idx]
            if idx % 2 == 1:
                # special_tokens
                res.append(self.reverse_vocab[seq.encode("utf-8")])
                continue

            for match in regex.finditer(pattern=common.PRE_TOKENIZATION_PATTERN, string=seq):
                tokens = match.group().encode("utf-8")
                token_bytes = [tokens[i : i + 1] for i in range(len(tokens))]

                # find merges
                for merge in self.merges:
                    merge_bytes: list[bytes] = []
                    i = 0
                    while i < len(token_bytes):
                        if i != len(token_bytes) - 1 and (token_bytes[i], token_bytes[i + 1]) == merge:
                            merge_bytes.append(b"".join(merge))
                            i += 2
                        else:
                            merge_bytes.append(token_bytes[i])
                            i += 1
                    token_bytes = merge_bytes

                for b in token_bytes:
                    res.append(self.reverse_vocab.get(b))

        return res

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of strings (e.g., a Python file handle),
        return a generator that lazily yields token IDs.
        This is required for memory-efficient tokenization of large files
        that we cannot directly load into memory.
        """
        pass

    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """
        res: list[str] = []
        for id in ids:
            if id not in self.vocab:
                print(f"Invalid id: {id}")
                continue

            res.append(self.vocab[id].decode(encoding="utf-8", errors="replace"))

        return "".join(res)


if __name__ == "__main__":
    tokenizer = Tokenizer.from_files(
        "artifacts/owt_vocab.json",
        "artifacts/owt_merges.txt",
        ["<|endoftext|>"],
    )

    print(tokenizer.decode(tokenizer.encode("Hello World")))
