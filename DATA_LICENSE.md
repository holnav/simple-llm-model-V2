# 데이터·가중치 라이선스와 출처

[`LICENSE`](LICENSE)(MIT)는 **코드와 직접 작성한 기본 문답에만** 적용됩니다. 데이터와 학습된 가중치에는 아래 라이선스가 적용됩니다.

## 파일별 라이선스

| 파일 | 내용 | 라이선스 |
|---|---|---|
| `data/pretrain/wiki_ko.txt` | 한국어 위키백과 본문 | CC BY-SA 4.0 |
| `data/sft/wiki_qa.jsonl` | 위키백과 첫 문장으로 만든 문답 6,000개 | CC BY-SA 4.0 |
| `data/sft/empathetic.jsonl` | 공감형 대화 26,660개 | Apache 2.0 |
| `data/sft/chat_base.jsonl` | 공감형 대화 + 기본 문답 882개 | 공감형 대화는 Apache 2.0, 기본 문답은 MIT |
| `data/sft/chat.jsonl` | `chat_base.jsonl` + `wiki_qa.jsonl` | 각 문답에 위의 원래 라이선스가 그대로 적용 |
| `processed/pretrain_val.bin` | `wiki_ko.txt` 일부를 토큰화한 것 | CC BY-SA 4.0 |
| `processed/sft_*.npy` | `chat.jsonl`을 토큰화한 것 | `chat.jsonl`과 같음 |
| `tokenizer/`, `checkpoints/` | 위 데이터로 학습한 토크나이저와 모델 가중치 | CC BY-SA 4.0 |

- CC BY-SA 4.0: <https://creativecommons.org/licenses/by-sa/4.0/legalcode.ko>
- Apache 2.0: [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt)

## 출처와 변경한 내용

### 한국어 위키백과

- 저작자: 한국어 위키백과 기여자. 문서별 기여자는 [한국어 위키백과](https://ko.wikipedia.org/) 각 문서의 "역사" 탭에서 볼 수 있습니다.
- 받은 곳: [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) `20231101.ko`. 이 데이터셋에는 문서마다 제목(`title`)과 주소(`url`)가 들어 있습니다.
- 원본 라이선스: CC BY-SA(데이터셋 페이지 표기 3.0, 2023년 6월 이후 위키백과 편집분은 4.0) 및 GFDL. 이 저장소의 가공본은 CC BY-SA 4.0으로 배포합니다.
- 변경한 내용
  - `wiki_ko.txt`: 본문을 줄 단위로 나누고 30자 미만인 줄을 뺐습니다. 문서 제목과 주소는 들어 있지 않습니다.
  - `wiki_qa.jsonl`: 문서의 첫 문장에서 괄호 안 내용을 지우고, 문서 제목으로 질문을 만들어 붙였습니다.

### empathetic_dialogues_ko

- 저작자: Smoked-Salmon-s
- 받은 곳: [Smoked-Salmon-s/empathetic_dialogues_ko](https://huggingface.co/datasets/Smoked-Salmon-s/empathetic_dialogues_ko) (GPT-4와 GPT-3.5-turbo로 생성된 합성 데이터)
- 원본 라이선스: Apache 2.0
- 변경한 내용: `{"turns": [["user", ...], ["bot", ...]]}` 형식으로 바꿨습니다. `chat_base.jsonl`과 `chat.jsonl`에서는 다른 문답과 합치고 순서를 섞었습니다.

### 기본 문답

`code/make_basic_data.py`로 생성했습니다.

## 보증 없음

데이터와 가중치는 있는 그대로 제공하며 어떤 보증도 하지 않습니다. 위키백과, Wikimedia 재단, 원본 데이터셋 제작자는 이 프로젝트와 관계가 없으며 이 프로젝트를 보증하지 않습니다.
