from collections.abc import Iterable, Iterator
import json
import re

from cs336_basics import common
from cs336_basics.common import CHAR_TO_BYTE
from cs336_basics.result_train_bpe_expts_owt import vocab


class Tokenizer:
    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ) -> None:
        self.vocab = vocab
        self.merges = merges
        if special_tokens is None:
            special_tokens = []

        special_tokens.sort(key=len, reverse=True)
        self.special_tokens = special_tokens
        self.special_tokens_re = re.compile(f"({'|'.join(map(re.escape, special_tokens))})")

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
        tli: list[str] = self.special_tokens_re.split(text)

        res: list[int] = []
        for i in range(len(tli)):
            seq = tli[i]
            if i % 2 == 1:
                # special_tokens
                res.append(vocab[seq])
                continue

            for match in re.finditer(pattern=common.PRE_TOKENIZATION_PATTERN, string=seq):
                tokens = match.group()
                continue

        pass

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
        "artifacts/examples_vocab.json",
        "artifacts/examples_merges.txt",
        ["<|endoftext|>", "<|endoftext|><|endoftext|>"],
    )
