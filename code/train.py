"""학습 스크립트: 사전학습(pretrain) / 대화 파인튜닝(sft).
사용법 (Colab):
    # 1단계: 사전학습
    !python train.py --mode pretrain
    # 중간에 끊겼다면 이어서
    !python train.py --mode pretrain --resume

    # 2단계: 대화 파인튜닝 (기본으로 pretrain_best.pt 에서 시작)
    !python train.py --mode sft
    !python train.py --mode sft --resume
"""
import argparse
import math
import os
import time

import numpy as np
import torch

import config as C
from model import GPT, GPTConfig

DEFAULTS = {
    #            lr     min_lr  steps  warmup  batch accum eval_interval
    "pretrain": dict(lr=6e-4, min_lr=6e-5, max_steps=20000, warmup=500, batch_size=32, accum=2, eval_interval=500),
    "sft":      dict(lr=1e-4, min_lr=1e-5, max_steps=3000, warmup=100, batch_size=32, accum=1, eval_interval=100),
}


# ---------------------------------------------------------------- data
class PretrainData:
    def __init__(self, block_size, device):
        self.bs, self.device = block_size, device
        self.d = {s: np.memmap(f"{C.PROC_DIR}/pretrain_{s}.bin", dtype=np.uint16, mode="r")
                  for s in ("train", "val")}

    def get_batch(self, split, batch_size):
        data = self.d[split]
        ix = np.random.randint(0, len(data) - self.bs - 1, size=batch_size)
        x = np.stack([data[i:i + self.bs] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + self.bs] for i in ix]).astype(np.int64)
        return self._to(x, y)

    def _to(self, x, y):
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x, y


class SFTData:
    def __init__(self, device):
        self.device = device
        self.ids, self.mask = {}, {}
        for s in ("train", "val"):
            self.ids[s] = np.load(f"{C.PROC_DIR}/sft_{s}_ids.npy")
            self.mask[s] = np.load(f"{C.PROC_DIR}/sft_{s}_mask.npy")
        self.block_size = self.ids["train"].shape[1] - 1

    def get_batch(self, split, batch_size):
        n = len(self.ids[split])
        ix = np.random.randint(0, n, size=batch_size)
        seq = self.ids[split][ix].astype(np.int64)
        m = self.mask[split][ix]
        x = seq[:, :-1]
        y = seq[:, 1:].copy()
        y[m[:, 1:] == 0] = -100  # 질문/패딩 부분은 loss 제외
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        return x.to(self.device), y.to(self.device)


# ---------------------------------------------------------------- utils
def get_lr(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    if step >= a.max_steps:
        return a.min_lr
    ratio = (step - a.warmup) / max(1, a.max_steps - a.warmup)
    return a.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (a.lr - a.min_lr)


def build_optimizer(model, lr, weight_decay, device):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=(device == "cuda"))


@torch.no_grad()
def estimate_loss(model, data, batch_size, iters, ctx):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(iters):
            x, y = data.get_batch(split, batch_size)
            with ctx:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out


def save_ckpt(path, model, optimizer, step, best_val, mode):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": model.config.to_dict(),
        "step": step,
        "best_val": best_val,
        "mode": mode,
    }, tmp)
    os.replace(tmp, path)  # 저장 도중 끊겨도 기존 파일 보존


@torch.no_grad()
def sample_preview(model, sp, device):
    prompt = [C.USER] + sp.encode("안녕하세요") + [C.BOT]
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=60, temperature=0.7, top_k=30,
                         stop_ids=(C.EOS, C.USER))
    print("  [샘플] 안녕하세요 ->", sp.decode(out[0, len(prompt):].tolist()))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--resume", action="store_true", help="{mode}_last.pt 에서 이어서 학습")
    ap.add_argument("--init", default=None, help="sft 시작 체크포인트 (기본: pretrain_best.pt)")
    ap.add_argument("--scratch", action="store_true", help="sft 를 사전학습 없이 처음부터")
    # 모델 크기 (pretrain 또는 scratch 일 때만 적용)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=None)
    # 학습 하이퍼파라미터 (기본값은 DEFAULTS[mode])
    for k, t in [("lr", float), ("min_lr", float), ("max_steps", int), ("warmup", int),
                 ("batch_size", int), ("accum", int), ("eval_interval", int)]:
        ap.add_argument(f"--{k}", type=t, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    for k, v in DEFAULTS[a.mode].items():
        if getattr(a, k) is None:
            setattr(a, k, v)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        ctx = torch.autocast("cuda", dtype=amp_dtype)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    else:
        import contextlib
        ctx, scaler = contextlib.nullcontext(), torch.amp.GradScaler("cpu", enabled=False)
    print(f"device={device}, mode={a.mode}")

    sp = C.load_tokenizer()
    last_path = f"{C.CKPT_DIR}/{a.mode}_last.pt"
    best_path = f"{C.CKPT_DIR}/{a.mode}_best.pt"

    # ---- 모델 구성 ----
    resume_ckpt = None
    if a.resume:
        if not os.path.exists(last_path):
            raise FileNotFoundError(f"{last_path} 가 없습니다. --resume 없이 시작하세요.")
        resume_ckpt = torch.load(last_path, map_location=device, weights_only=False)
        cfg_dict = resume_ckpt["config"]
    elif a.mode == "sft" and not a.scratch:
        init_path = a.init or f"{C.CKPT_DIR}/pretrain_best.pt"
        if not os.path.exists(init_path):
            raise FileNotFoundError(f"{init_path} 가 없습니다. 먼저 pretrain 을 하거나 --scratch 를 쓰세요.")
        init_ckpt = torch.load(init_path, map_location=device, weights_only=False)
        cfg_dict = init_ckpt["config"]
        print(f"사전학습 가중치 로드: {init_path} (step {init_ckpt['step']})")
    else:
        cfg_dict = dict(vocab_size=sp.get_piece_size(), block_size=a.block_size,
                        n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd, dropout=0.1)
    if a.dropout is not None:
        cfg_dict["dropout"] = a.dropout
    cfg = GPTConfig(**cfg_dict)
    assert cfg.vocab_size == sp.get_piece_size(), "토크나이저 vocab 과 모델 vocab 이 다릅니다."

    model = GPT(cfg).to(device)
    step, best_val = 0, float("inf")
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        step, best_val = resume_ckpt["step"], resume_ckpt["best_val"]
    elif a.mode == "sft" and not a.scratch:
        model.load_state_dict(init_ckpt["model"])
    print(f"파라미터 수: {model.num_params() / 1e6:.2f}M  config={cfg}")

    optimizer = build_optimizer(model, a.lr, a.weight_decay, device)
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        print(f"step {step} 에서 재개")

    # ---- 데이터 ----
    if a.mode == "pretrain":
        data = PretrainData(cfg.block_size, device)
    else:
        data = SFTData(device)
        assert data.block_size <= cfg.block_size, \
            f"SFT 데이터 길이({data.block_size}) > 모델 block_size({cfg.block_size}). data_prep.py sft --block_size 를 맞추세요."

    # ---- 학습 루프 ----
    model.train()
    t0 = time.time()
    try:
        while step < a.max_steps:
            lr = get_lr(step, a)
            for g in optimizer.param_groups:
                g["lr"] = lr

            if step % a.eval_interval == 0:
                m = estimate_loss(model, data, a.batch_size, a.eval_iters, ctx)
                print(f"[eval] step {step:6d} | train {m['train']:.4f} | val {m['val']:.4f} | lr {lr:.2e}")
                if a.mode == "sft":
                    sample_preview(model, sp, device)
                if m["val"] < best_val:
                    best_val = m["val"]
                    save_ckpt(best_path, model, optimizer, step, best_val, a.mode)
                if step > 0:
                    save_ckpt(last_path, model, optimizer, step, best_val, a.mode)

            for _ in range(a.accum):
                x, y = data.get_batch("train", a.batch_size)
                with ctx:
                    _, loss = model(x, y)
                scaler.scale(loss / a.accum).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % 50 == 0:
                dt = time.time() - t0
                t0 = time.time()
                print(f"step {step:6d} | loss {loss.item():.4f} | {dt / 50 * 1000:.0f} ms/step")
    except KeyboardInterrupt:
        print("중단됨. 현재 상태를 저장합니다.")

    save_ckpt(last_path, model, optimizer, step, best_val, a.mode)
    m = estimate_loss(model, data, a.batch_size, a.eval_iters, ctx)
    print(f"[최종] step {step} | train {m['train']:.4f} | val {m['val']:.4f}")
    if m["val"] < best_val:
        save_ckpt(best_path, model, optimizer, step, m["val"], a.mode)
    print("저장 위치:", C.CKPT_DIR)


if __name__ == "__main__":
    main()
