
"""공통 경로 / 특수 토큰 설정.

Colab에서는 먼저 드라이브를 마운트한 뒤 사용하세요.
    from google.colab import drive; drive.mount('/content/drive')
경로를 바꾸고 싶으면 환경변수 KOLLM_DIR 를 설정하거나 아래 BASE_DIR 을 수정하세요.
"""
import os

BASE_DIR = os.environ.get("KOLLM_DIR", "/content/drive/MyDrive/Colab Notebooks/CreateLLM_V2")

PRETRAIN_TXT_DIR = f"{BASE_DIR}/data/pretrain"     # 사전학습용 *.txt (한 줄 = 한 문단/문서)
SFT_JSONL = f"{BASE_DIR}/data/sft/chat.jsonl"      # 대화 데이터 (jsonl)
PROC_DIR = os.environ.get("KOLLM_PROC_DIR", f"{BASE_DIR}/processed") # 토큰화된 데이터 저장 위치
TOKENIZER_PREFIX = f"{BASE_DIR}/tokenizer/ko_bpe"  # ko_bpe.model / ko_bpe.vocab
CKPT_DIR = f"{BASE_DIR}/checkpoints"

# 특수 토큰 id (토크나이저 학습 시 이 순서로 고정됨)
PAD, UNK, BOS, EOS, USER, BOT = 0, 1, 2, 3, 4, 5


def load_tokenizer():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PREFIX + ".model")
    assert sp.pad_id() == PAD and sp.eos_id() == EOS
    assert sp.piece_to_id("<user>") == USER and sp.piece_to_id("<bot>") == BOT
    return sp
