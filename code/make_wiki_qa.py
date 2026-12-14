
"""위키피디아 첫 문장으로 '정의형 문답'을 만들어 chat.jsonl 에 섞는다.

예) 질문: 수학이 뭐야?  ->  답: 수학은 수, 양, 구조, 공간, 변화 등의 개념을 다루는 학문이다.
실행:  !pip install -q datasets   후   !python make_wiki_qa.py
"""
import json
import os
import random
import re
import shutil

BASE = os.environ.get("BASE", "/content/drive/MyDrive/Colab Notebooks/CreateLLM_V2")
SFT_DIR = f"{BASE}/data/sft"
N_QA = int(os.environ.get("N_QA", 6000))              # 만들 문답 수
MIN_TEXT_LEN = int(os.environ.get("MIN_TEXT_LEN", 3000))  # 너무 짧은 문서는 제외(비교적 중요한 문서만)

rng = random.Random(11)
PAREN = re.compile(r"\([^()]*\)")
BAD_TITLE = ("목록", "분류:", "위키", "동음이의", "연표", "틀:", "파일:")


def clean(s):
    prev = None
    while prev != s:               # 중첩 괄호까지 반복 제거 (한자 표기, 생몰년 등)
        prev, s = s, PAREN.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"\s+([,.])", r"\1", s)


def batchim(ch):
    return (ord(ch) - 0xAC00) % 28 != 0


def josa(title, with_b, without_b):
    return with_b if batchim(title[-1]) else without_b


def make_pair(title, text):
    title = title.strip()
    if (not title or "(" in title or any(c.isdigit() for c in title)
            or any(b in title for b in BAD_TITLE)
            or not ("가" <= title[-1] <= "힣")):
        return None
    lead = None
    for line in text.split("\n"):
        line = line.strip()
        if line and line != title:
            lead = line
            break
    if not lead:
        return None
    lead = clean(lead)
    m = re.match(r"^(.+?다\.)(?:\s|$)", lead)   # 첫 문장
    if not m:
        return None
    sent = m.group(1)
    if not sent.startswith(title) or len(sent) <= len(title):
        return None
    if sent[len(title)] not in "은는이가란":     # 제목은/는/이/가/란 ... 형태만 사용
        return None
    if not (15 <= len(sent) <= 220) or re.search(r"[|{}<>\[\]=]", sent):
        return None
    t = title
    templates = [
        f"{t}{josa(t, '이', '가')} 뭐야?",
        f"{t}{josa(t, '이', '가')} 뭐예요?",
        f"{t}{josa(t, '이', '가')} 뭔지 알려줘",
        f"{t}에 대해 알려줘",
        f"{t}에 대해 설명해 줘",
        f"{t}{josa(t, '이', '가')} 무엇인지 설명해 줘",
        f"{t} 설명해 줘",
        f"{t}{josa(t, '이', '가')} 뭔지 궁금해",
    ]
    return rng.choice(templates), sent


def main():
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.ko", split="train")
    cands, seen = [], set()
    for ex in ds:
        if len(ex["text"]) < MIN_TEXT_LEN or ex["title"] in seen:
            continue
        r = make_pair(ex["title"], ex["text"])
        if r:
            seen.add(ex["title"])
            cands.append(r)
    print(f"조건에 맞는 후보 {len(cands):,}개")
    picked = rng.sample(cands, min(N_QA, len(cands)))

    os.makedirs(SFT_DIR, exist_ok=True)
    qa_path = f"{SFT_DIR}/wiki_qa.jsonl"
    with open(qa_path, "w", encoding="utf-8") as f:
        for q, a in picked:
            f.write(json.dumps({"turns": [["user", q], ["bot", a]]}, ensure_ascii=False) + "\n")
    print(f"위키 문답 {len(picked)}개 저장 -> {qa_path}")

    # 기존 대화 데이터(공감형 + 기본 문답) + 위키 문답 합치기. 여러 번 실행해도 중복되지 않음.
    cur, base = f"{SFT_DIR}/chat.jsonl", f"{SFT_DIR}/chat_base.jsonl"
    if not os.path.exists(base):
        shutil.copy(cur, base)
    lines = [l for l in open(base, encoding="utf-8") if l.strip()]
    n_base = len(lines)
    lines += [l for l in open(qa_path, encoding="utf-8") if l.strip()]
    rng.shuffle(lines)
    with open(cur, "w", encoding="utf-8") as f:
        f.writelines(l if l.endswith("\n") else l + "\n" for l in lines)
    print(f"기존 {n_base}개 + 위키 문답 {len(lines) - n_base}개 = {len(lines)}개 -> {cur}")
    print("예시:")
    for q, a in picked[:5]:
        print("  Q:", q, "\n  A:", a)


if __name__ == "__main__":
    main()
