import pathlib
import time

import numpy as np

from cs336_basics import tokenizer

FIXTURE_PATH = pathlib.Path(__file__).resolve().parent.parent
owt_vocab_path = FIXTURE_PATH / "artifacts/owt_vocab.json"
owt_merges_path = FIXTURE_PATH / "artifacts/owt_merges.txt"
tiny_vocab_path = FIXTURE_PATH / "artifacts/TinyStories_vocab.json"
tiny_merges_path = FIXTURE_PATH / "artifacts/TinyStories_merges.txt"
owt_data_path = FIXTURE_PATH / "data/owt_valid.txt"
tiny_data_path = FIXTURE_PATH / "data/TinyStoriesV2-GPT4-valid.txt"

owt_tokenizer = tokenizer.Tokenizer.from_files(owt_vocab_path, owt_merges_path, ["<|endoftext|>"])
tiny_tokenizer = tokenizer.Tokenizer.from_files(tiny_vocab_path, tiny_merges_path, ["<|endoftext|>"])


def a():
    """
    Sample 10 documents from TinyStories and OpenWebText. Using your previously-trained
    TinyStories and OpenWebText tokenizers (10K and 32K vocabulary size, respectively),
    encode these sampled documents into integer IDs. What is each tokenizer’s compression ratio
    (bytes/token)?

    Deliverable:
        vocab size가 32k vs 10k로 차이가 큰 데 비해 압축률은 10% 가량 차이밖에 나지 않는다.
        학습 데이터 도메인의 차이로 TinyStories dataset에 중복 단어가 많아 토큰이 더 효율적으로 합쳐진 걸로 보인다.

        test tokenizer compression ratio with owt
            attempt 1 bytes: 15168 / tokens: 3319 = 4.570051220247063
            attempt 2 bytes: 7333 / tokens: 1765 = 4.154674220963173
            attempt 3 bytes: 3965 / tokens: 828 = 4.788647342995169
            attempt 4 bytes: 1114 / tokens: 288 = 3.8680555555555554
            attempt 5 bytes: 4245 / tokens: 902 = 4.706208425720621
            attempt 6 bytes: 2134 / tokens: 495 = 4.311111111111111
            attempt 7 bytes: 3449 / tokens: 747 = 4.617135207496653
            attempt 8 bytes: 7461 / tokens: 1640 = 4.549390243902439
            attempt 9 bytes: 2701 / tokens: 571 = 4.73029772329247
            attempt 10 bytes: 3020 / tokens: 656 = 4.603658536585366
            total: 4.512532334314512
        test tokenizer compression ratio with TinyStories
            attempt 1 bytes: 255 / tokens: 60 = 4.25
            attempt 2 bytes: 824 / tokens: 212 = 3.8867924528301887
            attempt 3 bytes: 1969 / tokens: 475 = 4.145263157894737
            attempt 4 bytes: 1040 / tokens: 235 = 4.425531914893617
            attempt 5 bytes: 667 / tokens: 156 = 4.2756410256410255
            attempt 6 bytes: 1842 / tokens: 449 = 4.102449888641425
            attempt 7 bytes: 976 / tokens: 228 = 4.280701754385965
            attempt 8 bytes: 1938 / tokens: 537 = 3.6089385474860336
            attempt 9 bytes: 582 / tokens: 146 = 3.9863013698630136
            attempt 10 bytes: 815 / tokens: 199 = 4.0954773869346734
            total: 4.044493882091213
    """
    print("test tokenizer compression ratio with owt")
    test_tokenizer_compression_ratio(owt_data_path, owt_tokenizer)
    print("test tokenizer compression ratio with TinyStories")
    test_tokenizer_compression_ratio(tiny_data_path, tiny_tokenizer)


def b():
    """
    What happens if you tokenize your OpenWebText sample with the TinyStories tokenizer?
    Compare the compression ratio and/or qualitatively describe what happens.

    Deliverable:
        TinyStories로 학습한 Tokenizer는 owt dataset에서 낮은 압축 효율을 보여준다.
        TinyStories에 반복적으로 등장하는 bytes pair가 owt에서는 자주 등장하지 않기 때문이다.

        test tokenizer compression ratio with owt dataset / TinyStories tokenzier
        attempt 1 bytes: 15168 / tokens: 4523 = 3.3535264205173556
        attempt 2 bytes: 7333 / tokens: 1899 = 3.861506055818852
        attempt 3 bytes: 3965 / tokens: 1149 = 3.4508268059181897
        attempt 4 bytes: 1114 / tokens: 397 = 2.8060453400503778
        attempt 5 bytes: 4245 / tokens: 1276 = 3.3268025078369905
        attempt 6 bytes: 2134 / tokens: 581 = 3.6729776247848536
        attempt 7 bytes: 3449 / tokens: 973 = 3.5447070914696814
        attempt 8 bytes: 7461 / tokens: 2370 = 3.1481012658227847
        attempt 9 bytes: 2701 / tokens: 821 = 3.289890377588307
        attempt 10 bytes: 3020 / tokens: 842 = 3.5866983372921615
        total: 3.411098375025285
    """
    print("test tokenizer compression ratio with owt dataset / TinyStories tokenzier")
    test_tokenizer_compression_ratio(owt_data_path, tiny_tokenizer)


def c():
    """
    Estimate the throughput of your tokenizer (e.g., in bytes/second). How long would it take to
    tokenize the Pile dataset (825GB of text)?
    Deliverable:
        100개 documents로 encoding한 결과, 4.6일 소요 예상.
        4.60 days need for 825GB data

        5000개 -> 1.74 days
        token caching은 dataset이 커질 수록 효과가 좋다.

        after implementing token caching
        attempt 1: 1092946.34bytes/s
        attempt 2: 1559383.30bytes/s
        attempt 3: 1472586.12bytes/s
        attempt 4: 883191.93bytes/s
        attempt 5: 1361249.69bytes/s
        attempt 6: 1630615.86bytes/s
        attempt 7: 1091383.51bytes/s
        attempt 8: 1302729.01bytes/s
        attempt 9: 1565381.49bytes/s
        attempt 10: 1455129.26bytes/s
        avg speed: 1275916.92bytes/s
        7.48 days need for 825GB data
        ==================================================
        before implementing token caching
        attempt 1: 687191.25bytes/s
        attempt 2: 808352.10bytes/s
        attempt 3: 718145.40bytes/s
        attempt 4: 725851.12bytes/s
        attempt 5: 720295.20bytes/s
        attempt 6: 779341.82bytes/s
        attempt 7: 708656.21bytes/s
        attempt 8: 732715.70bytes/s
        attempt 9: 717460.54bytes/s
        attempt 10: 719382.99bytes/s
        avg speed: 724329.80bytes/s
        13.18 days need for 825GB data
    """
    estimate_throughput(owt_data_path, owt_tokenizer)


def d():
    """
    Using your TinyStories and OpenWebText tokenizers, encode the respective training and
    development datasets into a sequence of integer token IDs. We’ll use this later to train our
    language model. We recommend serializing the token IDs as a NumPy array of datatype
    uint16. Why is uint16 an appropriate choice?

    uint16은 0 ~ 65535까지의 값을 가질 수 있고 token 당 2bytes로 표현 가능한 정수다.
    최대 65536 size의 vocab까지만 수용 가능하지만 이 정도 크기의 vocab은 현재 단계(TinyStories 10k, OWT 32k)에서 충분하기 때문에 효율적이다.

    2026년 기준 프론티어 레벨에선 uint32 이상이 필요하다고 한다.
    """
    # test_encoding_datasets_tinystories_valid()
    test_encoding_datasets_tinystories_train()
    test_encoding_datasets_owt_valid()
    test_encoding_datasets_owt_train()


def test_encoding_datasets_owt_valid():
    MAX_BUF: int = 10_000
    with (
        open("data/owt_valid.txt", encoding="utf-8") as f,
        open("artifacts/owt_valid.uint16.bin", "wb") as out,
    ):
        token_buf: list[int] = []
        for token_id in owt_tokenizer.encode_iterable(f):
            token_buf.append(token_id)
            if len(token_buf) == MAX_BUF:
                np.array(token_buf, dtype=np.uint16).tofile(out)
                token_buf.clear()

        np.array(token_buf, dtype=np.uint16).tofile(out)

    # validation
    arr = np.memmap("artifacts/owt_valid.uint16.bin", mode="r", dtype=np.uint16)
    print(len(arr))
    print(arr.max())
    print(owt_tokenizer.decode(arr[:200].tolist()))


def test_encoding_datasets_owt_train():
    MAX_BUF: int = 10_000
    with (
        open("data/owt_train.txt", encoding="utf-8") as f,
        open("artifacts/owt_train.uint16.bin", "wb") as out,
    ):
        token_buf: list[int] = []
        for token_id in owt_tokenizer.encode_iterable(f):
            token_buf.append(token_id)
            if len(token_buf) == MAX_BUF:
                np.array(token_buf, dtype=np.uint16).tofile(out)
                token_buf.clear()

        np.array(token_buf, dtype=np.uint16).tofile(out)

    # validation
    arr = np.memmap("artifacts/owt_train.uint16.bin", mode="r", dtype=np.uint16)
    print(len(arr))
    print(arr.max())
    print(owt_tokenizer.decode(arr[:200].tolist()))


def test_encoding_datasets_tinystories_train():
    MAX_BUF: int = 10_000
    with (
        open("data/TinyStoriesV2-GPT4-train.txt", encoding="utf-8") as f,
        open("artifacts/TinyStories_train.uint16.bin", "wb") as out,
    ):
        token_buf: list[int] = []
        for token_id in tiny_tokenizer.encode_iterable(f):
            token_buf.append(token_id)
            if len(token_buf) == MAX_BUF:
                np.array(token_buf, dtype=np.uint16).tofile(out)
                token_buf.clear()

        np.array(token_buf, dtype=np.uint16).tofile(out)

    # validation
    arr = np.memmap("artifacts/TinyStories_train.uint16.bin", mode="r", dtype=np.uint16)
    print(len(arr))
    print(arr.max())
    print(tiny_tokenizer.decode(arr[:200].tolist()))


def test_encoding_datasets_tinystories_valid():
    MAX_BUF: int = 10_000
    with (
        open("data/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8") as f,
        open("artifacts/TinyStories_valid.uint16.bin", "wb") as out,
    ):
        token_buf: list[int] = []
        for token_id in tiny_tokenizer.encode_iterable(f):
            token_buf.append(token_id)
            if len(token_buf) == MAX_BUF:
                np.array(token_buf, dtype=np.uint16).tofile(out)
                token_buf.clear()

        np.array(token_buf, dtype=np.uint16).tofile(out)

    # validation
    arr = np.memmap("artifacts/TinyStories_valid.uint16.bin", mode="r", dtype=np.uint16)
    print(len(arr))
    print(arr.max())
    print(tiny_tokenizer.decode(arr[:200].tolist()))


def test_tokenizer_compression_ratio(data_path: str, tokenizer: tokenizer.Tokenizer):
    texts = get_sample_data(10, data_path)
    total_bytes_size = 0
    total_tokens_size = 0
    for i in range(len(texts)):
        text = texts[i]
        ids = tokenizer.encode(text)
        bytes_size = len(text.encode("utf-8"))
        tokens_size = len(ids)
        print(f"attempt {i + 1} bytes: {bytes_size} / tokens: {tokens_size} = {bytes_size / tokens_size}")
        total_bytes_size += bytes_size
        total_tokens_size += tokens_size

    print(f"total: {total_bytes_size / total_tokens_size}")


def estimate_throughput(data_path: str, tokenizer: tokenizer.Tokenizer):
    texts = get_sample_data(5000, data_path)
    total_bytes = 0
    total_times = 0.0
    for i in range(len(texts)):
        text = texts[i]
        byte_size = len(text.encode("utf-8"))
        start_time = time.perf_counter()
        tokenizer.encode(text)
        end_time = time.perf_counter()
        speed = byte_size / (end_time - start_time)
        print(f"attempt {i + 1}: {speed:.2f}bytes/s")
        total_bytes += byte_size
        total_times += end_time - start_time

    print(f"avg speed: {total_bytes / total_times:.2f}bytes/s")
    print(f"{825 * 1000 * 1000 * 1000 * total_times / total_bytes / 60 / 60 / 24:.2f} days need for 825GB data")


def get_sample_data(n: int, data_path: str) -> list[str]:
    with open(file=data_path, encoding="utf-8") as f:
        texts: list[str] = []
        text_buf: str = ""
        for line in f:
            if (size := line.rfind("<|endoftext|>")) != -1:
                size += len("<|endoftext|>")
                text_buf += line[0:size]
                texts.append(text_buf)
                if len(texts) == n:
                    break
                text_buf = line[size:]
            else:
                text_buf += line
    return texts


d()
