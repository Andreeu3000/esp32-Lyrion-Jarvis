#!/usr/bin/env python3
"""Fine-tune the published Lyrion-X Q4 checkpoint for the Jarvis JSON protocol.

The upstream Q4 weights and tokenizer are imported together. This deliberately
does not train a replacement tokenizer or initialize a random Transformer.
"""
import argparse
import json
import random
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lyrion_jarvis import Config, ByteBPE, RMSNorm, OUT

def fake_q8_activation(x):
    """Straight-through Q8_0 activation quantization used by the ESP32 runtime."""
    shape = x.shape
    blocks = x.reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = amax / 127.0
    safe_scale = torch.where(amax > 0, scale, torch.ones_like(scale))
    scaled = blocks / safe_scale
    quant = torch.sign(scaled) * torch.floor(torch.abs(scaled) + 0.5)
    quant = quant.clamp(-127, 127)
    restored = (quant * scale).reshape(shape)
    return x + (restored - x).detach()


def fake_q4_weight(w):
    """Straight-through Q4_0 weight quantization, including its stored F16 scale."""
    shape = w.shape
    blocks = w.reshape(shape[0], shape[1] // 32, 32)
    max_index = blocks.abs().argmax(dim=-1, keepdim=True)
    max_value = torch.gather(blocks, -1, max_index)
    scale = max_value / -8.0
    safe_scale = torch.where(scale != 0, scale, torch.ones_like(scale))
    quant = torch.floor(blocks / safe_scale + 8.5).clamp(0, 15)
    stored_scale = scale.to(torch.float16).to(torch.float32)
    restored = (quant - 8.0) * stored_scale
    restored = restored.reshape(shape)
    return w + (restored - w).detach()


class Q8Linear(torch.nn.Linear):
    """Training equivalent of the ESP32 Q4_0 x Q8_0 matrix multiplication."""
    def forward(self, x):
        qx = fake_q8_activation(x)
        qw = fake_q4_weight(self.weight)
        return F.linear(qx, qw, self.bias)


class Q8Block(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg.dim
        kv_dim = dim * cfg.n_kv_heads // cfg.n_heads
        self.cfg = cfg
        self.attn_norm = RMSNorm(dim, cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(dim, cfg.rms_norm_eps)
        self.wq = Q8Linear(dim, dim, bias=False)
        self.wk = Q8Linear(dim, kv_dim, bias=False)
        self.wv = Q8Linear(dim, kv_dim, bias=False)
        self.wo = Q8Linear(dim, dim, bias=False)
        self.w_gate = Q8Linear(dim, cfg.hidden_dim, bias=False)
        self.w_up = Q8Linear(dim, cfg.hidden_dim, bias=False)
        self.w_down = Q8Linear(cfg.hidden_dim, dim, bias=False)

    def forward(self, x):
        batch, steps, dim = x.shape
        cfg = self.cfg
        head_dim = dim // cfg.n_heads
        z = self.attn_norm(x)
        q = self.wq(z).view(batch, steps, cfg.n_heads, head_dim).transpose(1, 2)
        k = self.wk(z).view(batch, steps, cfg.n_kv_heads, head_dim).transpose(1, 2)
        v = self.wv(z).view(batch, steps, cfg.n_kv_heads, head_dim).transpose(1, 2)

        pos = torch.arange(steps, device=x.device, dtype=torch.float32)
        inv = cfg.rope_freq_base ** (
            -torch.arange(0, head_dim, 2, device=x.device).float() / head_dim
        )
        angle = pos[:, None] * inv[None, :]
        cos = angle.cos()[None, None]
        sin = angle.sin()[None, None]

        def rope(t):
            even, odd = t[..., 0::2], t[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2)

        q, k = rope(q), rope(k)
        repeat = cfg.n_heads // cfg.n_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.wo(att.transpose(1, 2).contiguous().view(batch, steps, dim))

        z = self.ffn_norm(x)
        hidden = F.silu(self.w_gate(z)) * self.w_up(z)
        return x + self.w_down(hidden)


class Q8Lyrion(torch.nn.Module):
    """Training graph that mirrors Q4_0 x Q8_0 operations in lyrion.cpp."""
    def __init__(self, cfg):
        super().__init__()
        self.token_embd = torch.nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = torch.nn.ModuleList([Q8Block(cfg) for _ in range(cfg.n_layers)])
        self.output_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.output_weight = Q8Linear(cfg.dim, cfg.vocab_size, bias=False)

    def forward(self, ids):
        x = self.token_embd(ids)
        for layer in self.layers:
            x = layer(x)
        return self.output_weight(self.output_norm(x))


MAGIC = 0x424F534F
HEADER = struct.Struct("<12I2f2I")


def load_osob_q4(path):
    raw = Path(path).read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError("Base model is shorter than the OSOB header")
    h = HEADER.unpack_from(raw)
    (magic, version, vocab, dim, hidden, layers, heads, kv_heads, seq,
     bos, eos, block, eps, rope, flags, total) = h
    if magic != MAGIC or version != 1 or total != len(raw):
        raise ValueError("Invalid OSOB header or total_size mismatch")
    if block != 32 or dim % 32 or hidden % 32 or dim % heads or heads % kv_heads:
        raise ValueError("Unsupported Q4/GQA dimensions in base model")

    cfg = Config(
        vocab_size=vocab, dim=dim, hidden_dim=hidden, n_layers=layers,
        n_heads=heads, n_kv_heads=kv_heads, seq_len=seq,
        bos_id=bos, eos_id=eos, rms_norm_eps=eps, rope_freq_base=rope
    )
    off = HEADER.size
    entries = []
    for _ in range(vocab):
        if off + 6 > len(raw):
            raise ValueError("Truncated tokenizer table")
        score, typ, n = struct.unpack_from("<fBB", raw, off)
        off += 6
        if off + n > len(raw):
            raise ValueError("Truncated tokenizer string")
        token = raw[off:off+n].decode("utf-8", errors="replace")
        off += n
        entries.append({"text": token, "score": float(score), "type": int(typ)})

    tok = ByteBPE(entries)
    if len(tok.byte_ids) != 256 or "Tú:" not in tok.special_ids or "Lyrion:" not in tok.special_ids:
        raise ValueError("Base tokenizer lacks byte fallback or Lyrion role tokens")

    model = Q8Lyrion(cfg)
    state = model.state_dict()

    def take_q4(name, rows, cols):
        nonlocal off
        count = rows * cols
        if count % 32:
            raise ValueError(f"{name}: tensor size is not divisible by 32")
        out = np.empty(count, dtype=np.float32)
        for start in range(0, count, 32):
            if off + 18 > len(raw):
                raise ValueError(f"{name}: truncated Q4 tensor")
            scale = struct.unpack_from("<e", raw, off)[0]
            packed = np.frombuffer(raw, dtype=np.uint8, count=16, offset=off + 2)
            out[start:start+16] = ((packed & 0x0F).astype(np.float32) - 8.0) * scale
            out[start+16:start+32] = ((packed >> 4).astype(np.float32) - 8.0) * scale
            off += 18
        state[name] = torch.from_numpy(out.reshape(rows, cols).copy())

    def take_f32(name, count):
        nonlocal off
        nbytes = count * 4
        if off + nbytes > len(raw):
            raise ValueError(f"{name}: truncated F32 tensor")
        arr = np.frombuffer(raw, dtype="<f4", count=count, offset=off).copy()
        off += nbytes
        state[name] = torch.from_numpy(arr)

    kv_dim = dim * kv_heads // heads
    take_q4("token_embd.weight", vocab, dim)
    take_f32("output_norm.weight", dim)
    take_q4("output_weight.weight", vocab, dim)

    for layer in range(layers):
        prefix = f"layers.{layer}."
        take_f32(prefix + "attn_norm.weight", dim)
        take_q4(prefix + "wq.weight", dim, dim)
        take_q4(prefix + "wk.weight", kv_dim, dim)
        take_q4(prefix + "wv.weight", kv_dim, dim)
        take_q4(prefix + "wo.weight", dim, dim)
        take_f32(prefix + "ffn_norm.weight", dim)
        take_q4(prefix + "w_gate.weight", hidden, dim)
        take_q4(prefix + "w_up.weight", hidden, dim)
        take_q4(prefix + "w_down.weight", dim, hidden)

    if off != len(raw):
        raise ValueError(f"OSOB payload parse ended at {off}, file size is {len(raw)}")
    model.load_state_dict(state, strict=True)
    return model, cfg, tok


def encode_training_row(row, tok, cfg):
    prompt = [cfg.bos_id] + tok.encode(row["prompt"])
    completion = tok.encode(row["completion"] + "\n")
    if not completion:
        return None
    completion = completion[:cfg.seq_len]
    budget = cfg.seq_len + 1 - len(completion)
    prompt = prompt[-budget:] if budget > 0 else []
    if not prompt:
        prompt = [cfg.bos_id]
        completion = completion[:cfg.seq_len]
    seq = prompt + completion
    if len(seq) < 2:
        return None
    inputs = seq[:-1]
    targets = [-100] * (len(prompt) - 1) + completion
    return inputs[:cfg.seq_len], targets[:cfg.seq_len]


def q4_0_row(tensor):
    values = tensor.detach().float().cpu().numpy().reshape(-1)
    if values.size % 32:
        raise ValueError("Q4_0 rows must contain multiples of 32 values")
    out = bytearray()
    for start in range(0, values.size, 32):
        block = values[start:start+32]
        max_i = int(np.argmax(np.abs(block)))
        max_v = float(block[max_i])
        scale = max_v / -8.0
        if scale == 0.0:
            scale = 0.0
            quant = [8] * 32
        else:
            inv = 1.0 / scale
            quant = [max(0, min(15, int(float(v) * inv + 8.5))) for v in block]
        out.extend(struct.pack("<e", scale))
        for j in range(16):
            out.append((quant[j] & 0x0F) | ((quant[j+16] & 0x0F) << 4))
    return bytes(out)


def export_osob(model, cfg, tok, path):
    body = bytearray()
    for entry in tok.entries:
        token = entry["text"].encode("utf-8")
        if len(token) > 255:
            raise ValueError("Tokenizer entry exceeds 255 UTF-8 bytes")
        body.extend(struct.pack("<fBB", float(entry["score"]), int(entry["type"]), len(token)))
        body.extend(token)

    sd = model.state_dict()

    def q(name):
        body.extend(q4_0_row(sd[name]))

    def f(name):
        arr = sd[name].detach().float().cpu().numpy().astype("<f4", copy=False)
        body.extend(arr.tobytes())

    q("token_embd.weight")
    f("output_norm.weight")
    q("output_weight.weight")
    for layer in range(cfg.n_layers):
        p = f"layers.{layer}."
        f(p + "attn_norm.weight")
        for name in ("wq", "wk", "wv", "wo"):
            q(p + name + ".weight")
        f(p + "ffn_norm.weight")
        for name in ("w_gate", "w_up", "w_down"):
            q(p + name + ".weight")

    total = HEADER.size + len(body)
    header = HEADER.pack(
        MAGIC, 1, cfg.vocab_size, cfg.dim, cfg.hidden_dim, cfg.n_layers,
        cfg.n_heads, cfg.n_kv_heads, cfg.seq_len, cfg.bos_id, cfg.eos_id,
        32, cfg.rms_norm_eps, cfg.rope_freq_base, 1, total
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(header + body)
    if Path(path).stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Exported model exceeds the ESP32 8 MiB model partition")
    print(f"OSOB Q4_0: {path} ({total:,} bytes; {total/1048576:.2f} MiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    model, cfg, tok = load_osob_q4(args.base_bin)
    OUT.mkdir(parents=True, exist_ok=True)
    roundtrip_path = OUT / "base-roundtrip.bin"
    export_osob(model, cfg, tok, roundtrip_path)
    original = Path(args.base_bin).read_bytes()
    roundtrip = roundtrip_path.read_bytes()
    if roundtrip != original:
        first = next((i for i, (a, b) in enumerate(zip(original, roundtrip)) if a != b), min(len(original), len(roundtrip)))
        raise ValueError(f"Q4 import/export is not lossless: original={len(original)} roundtrip={len(roundtrip)} first_diff={first}")
    print("[roundtrip] base Lyrion-X Q4_0 reproduced byte-for-byte", flush=True)
    roundtrip_path.unlink()
    rows_path = Path("datasets/sft/tools.jsonl")
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 40:
        raise SystemExit(f"Too few SFT examples ({len(rows)}); expected at least 40")

    random.shuffle(rows)
    split = max(1, int(len(rows) * 0.9))
    train_rows, val_rows = rows[:split], rows[split:] or rows[:1]

    OUT.mkdir(parents=True, exist_ok=True)
    tok.save(OUT / "tokenizer.json")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    device = torch.device("cpu")
    model.to(device)

    encoded = [encode_training_row(r, tok, cfg) for r in train_rows]
    encoded = [x for x in encoded if x is not None]
    if not encoded:
        raise SystemExit("No valid SFT sequences")

    for step in range(1, args.steps + 1):
        batch = random.choices(encoded, k=args.batch_size)
        x = torch.zeros((args.batch_size, cfg.seq_len), dtype=torch.long)
        y = torch.full((args.batch_size, cfg.seq_len), -100, dtype=torch.long)
        for i, (inp, tgt) in enumerate(batch):
            x[i, :len(inp)] = torch.tensor(inp, dtype=torch.long)
            y[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            print(f"sft {step}/{args.steps} loss={loss.item():.4f}", flush=True)

    model.eval()
    val_losses = []
    with torch.no_grad():
        for row in val_rows[:32]:
            item = encode_training_row(row, tok, cfg)
            if item is None:
                continue
            inp, tgt = item
            x = torch.tensor([inp], dtype=torch.long)
            y = torch.tensor([tgt], dtype=torch.long)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
            val_losses.append(float(loss))
    if val_losses:
        print(f"validation_loss={sum(val_losses)/len(val_losses):.4f} rows={len(val_losses)}")

    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, OUT / "model.pt")
    export_osob(model, cfg, tok, OUT / "lyrion-jarvis-q4.bin")
    print(f"Warm-start source: {args.base_bin}")
    print(f"Architecture: dim={cfg.dim}, hidden={cfg.hidden_dim}, layers={cfg.n_layers}, "
          f"heads={cfg.n_heads}/{cfg.n_kv_heads}, context={cfg.seq_len}, vocab={cfg.vocab_size}")
    print(f"SFT examples: train={len(train_rows)} validation={len(val_rows)}")


if __name__ == "__main__":
    main()
