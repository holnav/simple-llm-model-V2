
"""사용법 (Colab):
    !python data_prep.py tokenizer --vocab_size 8000
    !python data_prep.py pretrain
    !python data_prep.py sft --block_size 256
    !python data_prep.py all            # 위 세 단계를 순서대로

입력 형식
  - 사전학습: {PRETRAIN_TXT_DIR}/*.txt   (한 줄 = 한 문단 또는 한 문서)
  - SFT:     {SFT_JSONL}  한 줄에 하나의 JSON
        {"q": "안녕?", "a": "안녕하세요!"}
        {"turns": [["user", "안녕?"], ["bot", "안녕하세요!"], ["user", "뭐해?"], ["bot", "그냥 있어요."]]}
"""
import argparse
import glob
import json
import os
import random

import numpy as np
import sentencepiece as spm

import config as C


def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def load_sft_examples():
    """jsonl -> [[(role, text), ...], ...]"""
    examples, bad = [], 0
    with open(C.SFT_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "turns" in obj:
                    turns = [(r, t) for r, t in obj["turns"]]
                else:
                    turns = [("user", obj["q"]), ("bot", obj["a"])]
                if all(r in ("user", "bot") and str(t).strip() for r, t in turns):
                    examples.append([(r, str(t).strip()) for r, t in turns])
                else:
                    bad += 1
            except Exception:
                bad += 1
    print(f"SFT 예제 {len(examples)}개 로드 (건너뜀 {bad}개)")
    return examples


# ---------------------------------------------------------------- tokenizer
def build_tokenizer(vocab_size):
    os.makedirs(os.path.dirname(C.TOKENIZER_PREFIX), exist_ok=True)
    inputs = sorted(glob.glob(f"{C.PRETRAIN_TXT_DIR}/*.txt"))

    # 대화 데이터의 텍스트도 토크나이저 학습에 포함
    tmp = C.TOKENIZER_PREFIX + "_sft_text.tmp"
    if os.path.exists(C.SFT_JSONL):
        with open(tmp, "w", encoding="utf-8") as f:
            for turns in load_sft_examples():
                for _, t in turns:
                    f.write(t.replace("\n", " ") + "\n")
        inputs.append(tmp)
    assert inputs, "토크나이저를 학습할 텍스트가 없습니다."

    spm.SentencePieceTrainer.train(
        input=",".join(inputs),
        model_prefix=C.TOKENIZER_PREFIX,
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        byte_fallback=True,
        pad_id=C.PAD, unk_id=C.UNK, bos_id=C.BOS, eos_id=C.EOS,
        user_defined_symbols=["<user>", "<bot>"],
        input_sentence_size=2_000_000,
        shuffle_input_sentence=True,
        hard_vocab_limit=False,
    )
    if os.path.exists(tmp):
        os.remove(tmp)
    sp = C.load_tokenizer()  # 특수 토큰 id 검증
    print("토크나이저 완료. vocab =", sp.get_piece_size())
    print("예시:", sp.encode("안녕하세요, 오늘 날씨가 좋네요.", out_type=str))


# ---------------------------------------------------------------- pretrain
def build_pretrain(val_ratio=0.01):
    sp = C.load_tokenizer()
    assert sp.get_piece_size() < 65536
    os.makedirs(C.PROC_DIR, exist_ok=True)
    all_path = f"{C.PROC_DIR}/pretrain_all.bin"
    total = 0
    with open(all_path, "wb") as out:
        for path in sorted(glob.glob(f"{C.PRETRAIN_TXT_DIR}/*.txt")):
            batch = []

            def flush():
                nonlocal total
                if not batch:
                    return
                for ids in sp.encode(batch):
                    arr = np.array(ids + [C.EOS], dtype=np.uint16)  # 줄마다 EOS
                    arr.tofile(out)
                    total += len(arr)
                batch.clear()

            for line in read_lines(path):
                batch.append(line)
                if len(batch) >= 5000:
                    flush()
            flush()
            print(f"{os.path.basename(path)} 완료, 누적 토큰 {total:,}")

    arr = np.memmap(all_path, dtype=np.uint16, mode="r")
    n_val = max(int(len(arr) * val_ratio), 1024)
    arr[:-n_val].tofile(f"{C.PROC_DIR}/pretrain_train.bin")
    arr[-n_val:].tofile(f"{C.PROC_DIR}/pretrain_val.bin")
    del arr
    os.remove(all_path)
    print(f"사전학습 데이터: train {total - n_val:,} / val {n_val:,} 토큰")


# ---------------------------------------------------------------- sft
def encode_example(sp, turns, max_len):
    """(ids, loss_mask) 반환. 봇 답변 + EOS 구간만 mask=1."""
    segs = []
    for role, text in turns:
        t = sp.encode(text)
        if role == "user":
            segs.append(([C.USER] + t, [0] * (len(t) + 1), "user"))
        else:
            segs.append(([C.BOT] + t + [C.EOS], [0] + [1] * (len(t) + 1), "bot"))

    # 길이 초과 시 뒤에서부터 잘라내되, 마지막은 반드시 bot 턴
    while segs and (sum(len(s[0]) for s in segs) > max_len or segs[-1][2] != "bot"):
        segs.pop()
    if not segs or segs[0][2] != "user":
        return None
    ids = [i for s in segs for i in s[0]]
    mask = [m for s in segs for m in s[1]]
    return ids, mask


def build_sft(block_size, val_ratio=0.05, seed=1234):
    sp = C.load_tokenizer()
    L = block_size + 1
    examples = load_sft_examples()
    rows, skipped = [], 0
    for turns in examples:
        r = encode_example(sp, turns, L)
        if r is None:
            skipped += 1
            continue
        rows.append(r)
    print(f"사용 {len(rows)}개 / 길이 초과·형식 오류로 제외 {skipped}개")
    assert len(rows) >= 2, "SFT 데이터가 너무 적습니다."

    random.Random(seed).shuffle(rows)
    ids = np.full((len(rows), L), C.PAD, dtype=np.uint16)
    mask = np.zeros((len(rows), L), dtype=np.uint8)
    for i, (a, m) in enumerate(rows):
        ids[i, :len(a)] = a
        mask[i, :len(m)] = m

    n_val = max(1, int(len(rows) * val_ratio))
    os.makedirs(C.PROC_DIR, exist_ok=True)
    np.save(f"{C.PROC_DIR}/sft_train_ids.npy", ids[:-n_val])
    np.save(f"{C.PROC_DIR}/sft_train_mask.npy", mask[:-n_val])
    np.save(f"{C.PROC_DIR}/sft_val_ids.npy", ids[-n_val:])
    np.save(f"{C.PROC_DIR}/sft_val_mask.npy", mask[-n_val:])
    print(f"SFT 데이터: train {len(rows) - n_val} / val {n_val}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tokenizer", "pretrain", "sft", "all"])
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--block_size", type=int, default=256)
    args = ap.parse_args()

    if args.step in ("tokenizer", "all"):
        build_tokenizer(args.vocab_size)
    if args.step in ("pretrain", "all"):
        build_pretrain()
    if args.step in ("sft", "all"):
        build_sft(args.block_size)
