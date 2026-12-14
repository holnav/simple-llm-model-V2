
"""Colab 에서는 input() 이 셀에서 동작하므로 아래처럼 실행
    !python chat.py            # 터미널식 (Colab 에서는 입력창이 뜨지 않을 수 있음)
또는 노트북 셀에서:
    from chat import load_chatbot
    bot = load_chatbot()
    print(bot.reply("안녕하세요"))
    print(bot.reply("뭐 하고 있었어요?"))
    bot.reset()
"""
import argparse

import torch

import config as C
from model import GPT, GPTConfig


class ChatBot:
    def __init__(self, model, sp, device, max_new_tokens=100, temperature=0.7,
                 top_k=40, top_p=0.9, repetition_penalty=1.1):
        self.model, self.sp, self.device = model, sp, device
        self.gen_kwargs = dict(temperature=temperature, top_k=top_k, top_p=top_p,
                               repetition_penalty=repetition_penalty)
        self.max_new_tokens = max_new_tokens
        self.history = []  # [(user, bot), ...]

    def reset(self):
        self.history = []

    def _build_prompt(self, user_msg):
        budget = self.model.config.block_size - self.max_new_tokens
        turns = self.history + [(user_msg, None)]
        while True:
            ids = []
            for u, b in turns:
                ids += [C.USER] + self.sp.encode(u) + [C.BOT]
                if b is not None:
                    ids += self.sp.encode(b) + [C.EOS]
            if len(ids) <= budget or len(turns) == 1:
                break
            turns = turns[1:]  # 오래된 턴부터 제거
        return ids[-budget:]

    def reply(self, user_msg):
        user_msg = user_msg.strip()
        prompt = self._build_prompt(user_msg)
        idx = torch.tensor([prompt], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens=self.max_new_tokens,
                                  stop_ids=(C.EOS, C.USER), **self.gen_kwargs)
        new = out[0, len(prompt):].tolist()
        while new and new[-1] in (C.EOS, C.USER):
            new.pop()
        answer = self.sp.decode(new).strip()
        self.history.append((user_msg, answer))
        self.history = self.history[-10:]
        return answer


def load_chatbot(ckpt_path=None, **kwargs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = ckpt_path or f"{C.CKPT_DIR}/sft_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"로드 완료: {ckpt_path} (step {ckpt['step']}, val {ckpt['best_val']:.4f})")
    return ChatBot(model, C.load_tokenizer(), device, **kwargs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--max_new_tokens", type=int, default=100)
    a = ap.parse_args()

    bot = load_chatbot(a.ckpt, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                       repetition_penalty=a.repetition_penalty, max_new_tokens=a.max_new_tokens)
    print("명령어: /reset (대화 초기화), /quit (종료)")
    while True:
        try:
            msg = input("나: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/reset":
            bot.reset()
            print("(대화 초기화)")
            continue
        print("봇:", bot.reply(msg))
