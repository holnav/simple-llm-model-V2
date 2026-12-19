# CreateLLM_V2

처음부터 만든 **소형 한국어 GPT** 프로젝트.
토크나이저 학습, 사전학습, 대화 파인튜닝, 채팅까지 전 과정을 PyTorch로 구현했으며 Google Colab(T4 GPU) 환경에서 실행하도록 구성.
제작 과정에서 AI 사용

> 학습용 프로젝트. 13.8M 파라미터 모델이라 **한국어 문장은 그럴듯하게 생성하지만 내용(사실관계)은 자주 틀림.**

## 모델

| 항목 | 값 |
|---|---|
| 구조 | GPT (Pre-LN, GELU, weight tying, causal attention) |
| 파라미터 | 약 13.8M (6 layer / 6 head / 384 dim) |
| 컨텍스트 길이 | 256 토큰 |
| 토크나이저 | SentencePiece BPE (vocab 8,000) |
| 학습 방식 | 1) 위키 사전학습 → 2) 대화 파인튜닝 (답변 부분에만 loss 계산) |

## 파일 구성

| 파일 | 역할 |
|---|---|
| `config.py` | 경로 및 특수 토큰(`<user>`, `<bot>` 등) 설정 |
| `data_prep.py` | 토크나이저 학습, 사전학습/대화 데이터 토큰화 |
| `model.py` | GPT 모델 및 텍스트 생성(top-k, top-p, 반복 억제) |
| `train.py` | 사전학습(`--mode pretrain`) / 파인튜닝(`--mode sft`), 이어서 학습(`--resume`) 지원 |
| `chat.py` | 멀티턴 대화 |
| `make_basic_data.py` | 인사·안부·감정 표현 등 기본 문답을 생성하여 대화 데이터에 병합 |
| `make_wiki_qa.py` | 위키 첫 문장으로 정의형 문답을 생성하여 대화 데이터에 병합 |

## 사용법 (Colab)

경로는 `config.py`의 `BASE_DIR`(기본값 `/content/drive/MyDrive/Colab Notebooks/CreateLLM_V2`) 기준으로 설정됨. 환경변수 `KOLLM_DIR`로 변경 가능.

```
CreateLLM_V2/
├── code/          ← 이 저장소의 .py 파일들
├── data/
│   ├── pretrain/  ← wiki_ko.txt (한 줄 = 한 문단)
│   └── sft/       ← chat.jsonl
└── (processed/, tokenizer/, checkpoints/ 는 자동 생성)
```

### 1. 환경 준비

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q sentencepiece datasets
%cd "/content/drive/MyDrive/Colab Notebooks/CreateLLM_V2/code"
```

### 2. 데이터 준비

**사전학습용 위키 텍스트**

```python
from datasets import load_dataset
BASE = "/content/drive/MyDrive/Colab Notebooks/CreateLLM_V2"
ds = load_dataset("wikimedia/wikipedia", "20231101.ko", split="train")
with open(f"{BASE}/data/pretrain/wiki_ko.txt", "w", encoding="utf-8") as f:
    for ex in ds:
        for para in ex["text"].split("\n"):
            para = para.strip()
            if len(para) >= 30:
                f.write(para + "\n")
```

**대화 데이터** (`data/sft/chat.jsonl`)

한 줄에 하나씩 아래 두 형식 중 하나로 작성함.

```json
{"q": "안녕?", "a": "안녕하세요!"}
{"turns": [["user", "안녕"], ["bot", "안녕하세요"], ["user", "뭐 해?"], ["bot", "그냥 쉬고 있어요"]]}
```

이 프로젝트에서는 [`Smoked-Salmon-s/empathetic_dialogues_ko`](https://huggingface.co/datasets/Smoked-Salmon-s/empathetic_dialogues_ko)를 위 형식으로 변환하여 사용했으며, `make_basic_data.py`(기본 문답)와 `make_wiki_qa.py`(위키 정의형 문답)를 추가로 병합.

### 3. 토크나이저 학습 및 토큰화

```python
!python data_prep.py all
```

### 4. 학습

```python
# 사전학습 (T4 기준 step당 약 0.67초, 17,000 step에 3시간 남짓 소요)
!python train.py --mode pretrain --max_steps 17000
# 중단된 경우 동일한 --max_steps 값으로 이어서 학습
!python train.py --mode pretrain --max_steps 17000 --resume

# 대화 파인튜닝 (사전학습 체크포인트에서 시작)
!python train.py --mode sft --max_steps 2000
```

### 5. 대화

```python
from chat import load_chatbot
bot = load_chatbot()
print(bot.reply("주말에 가족이랑 여행을 가기로 했어"))
bot.reset()   # 대화 기록 초기화
```

## 학습 결과

- 사전학습: 한국어 위키 약 2.76억 토큰, 17,000 step, **train 3.385 / val 3.439**
- 파인튜닝: 공감형 대화 데이터만으로 첫 학습 시 val 1.72 (이후 기본 문답과 위키 문답을 추가하여 재학습)

대화 예시 (첫 파인튜닝 버전):

```
나: 주말에 가족이랑 여행을 가기로 했어
봇: 가족이랑 여행을 가기로 했어요. 여행 계획은 어떻게 되어요?
```

## 한계

- 파라미터가 약 1,380만 개로 **지식을 거의 저장하지 못함.** 위키 문체로 그럴듯하게 답하지만 내용은 틀리는 경우가 많음.
- 대화 데이터가 공감형 잡담 중심이라 학습 데이터에 없는 유형의 질문에는 비슷한 문장을 반복하는 경향이 있음.
- 앞선 대화를 어느 정도 따라가지만 긴 맥락은 이어가지 못함.

## 데이터 출처 및 라이선스

- 코드: [MIT](LICENSE)
- 데이터와 학습된 가중치: 코드와 라이선스가 다름. 파일별 라이선스, 출처, 변경한 내용은 [DATA_LICENSE.md](DATA_LICENSE.md) 참고.

사용한 데이터

- [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (20231101.ko) — CC BY-SA / GFDL. 이 저장소의 가공본은 CC BY-SA 4.0으로 배포
- [Smoked-Salmon-s/empathetic_dialogues_ko](https://huggingface.co/datasets/Smoked-Salmon-s/empathetic_dialogues_ko) — Apache 2.0 (GPT-4/3.5로 생성된 합성 데이터)
- 기본 문답(`make_basic_data.py`) — 직접 작성, MIT
