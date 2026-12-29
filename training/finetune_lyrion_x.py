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
        # Match the firmware: token embeddings are stored as Q4_0 too.
        quantized_embedding = fake_q4_weight(self.token_embd.weight)
        x = F.embedding(ids, quantized_embedding)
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


def evaluate(model, rows, tok, cfg, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for row in rows:
            item = encode_training_row(row, tok, cfg)
            if item is None:
                continue
            inp, tgt = item
            x = torch.tensor([inp], dtype=torch.long, device=device)
            y = torch.tensor([tgt], dtype=torch.long, device=device)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, cfg.vocab_size),
                y.reshape(-1),
                ignore_index=-100,
            )
            if torch.isfinite(loss):
                losses.append(float(loss.item()))
    model.train()
    if not losses:
        raise RuntimeError("La validación no produjo pérdidas válidas")
    return sum(losses) / len(losses), len(losses)


def main():
    ap = argparse.ArgumentParser(
        description="Ajuste conversacional de Lyrion-X para Lyrion-Jarvis (sin herramientas)"
    )
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--dataset", default="datasets/sft/conversation.jsonl")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-fraction", type=float, default=0.12)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--patience", type=int, default=4)
    args = ap.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_every < 1:
        raise SystemExit("steps, batch-size y eval-every deben ser positivos")
    if not 0.05 <= args.val_fraction <= 0.3:
        raise SystemExit("val-fraction debe estar entre 0.05 y 0.30")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    model, cfg, tok = load_osob_q4(args.base_bin)
    OUT.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise SystemExit(f"No existe el dataset conversacional: {dataset_path}")

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            raise SystemExit(f"Fila {i + 1}: se requieren campos prompt y completion de tipo texto")
        if not row["prompt"].strip() or not row["completion"].strip():
            raise SystemExit(f"Fila {i + 1}: prompt y completion no pueden estar vacíos")
        if any(tag in row["prompt"] + row["completion"] for tag in ("[LED_ON]", "[LED_OFF]", "[GPIO", "[SYSTEM_INFO]")):
            raise SystemExit(f"Fila {i + 1}: el dataset de conversación no debe incluir etiquetas de herramientas")
    if len(rows) < 40:
        raise SystemExit(f"Dataset demasiado pequeño ({len(rows)}); se requieren al menos 40 ejemplos")

    random.Random(args.seed).shuffle(rows)
    split = max(1, min(len(rows) - 1, int(len(rows) * (1.0 - args.val_fraction))))
    train_rows, val_rows = rows[:split], rows[split:]
    train_encoded = [encode_training_row(r, tok, cfg) for r in train_rows]
    train_encoded = [item for item in train_encoded if item is not None]
    if len(train_encoded) < 20:
        raise SystemExit(f"Solo hay {len(train_encoded)} secuencias de entrenamiento válidas")

    tok.save(OUT / "tokenizer.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    baseline_loss, baseline_count = evaluate(model, val_rows, tok, cfg, device)
    print(
        f"baseline_validation_loss={baseline_loss:.4f} "
        f"rows={baseline_count} train={len(train_encoded)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01
    )
    best_loss = baseline_loss
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    stale_evals = 0
    completed_steps = 0

    for step in range(1, args.steps + 1):
        batch = random.choices(train_encoded, k=args.batch_size)
        batch_len = max(len(inp) for inp, _ in batch)
        x = torch.zeros((args.batch_size, batch_len), dtype=torch.long)
        y = torch.full((args.batch_size, batch_len), -100, dtype=torch.long)
        for i, (inp, tgt) in enumerate(batch):
            x[i, :len(inp)] = torch.tensor(inp, dtype=torch.long)
            y[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)

        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size),
            y.reshape(-1),
            ignore_index=-100,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss no finita en el paso {step}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_steps = step

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val_loss, val_count = evaluate(model, val_rows, tok, cfg, device)
            print(
                f"sft {step}/{args.steps} train_loss={loss.item():.4f} "
                f"validation_loss={val_loss:.4f} rows={val_count}",
                flush=True,
            )
            if val_loss < best_loss - 0.005:
                best_loss = val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= args.patience:
                    print("early_stop: la validación dejó de mejorar", flush=True)
                    break

    model.load_state_dict(best_state)
    model.eval()
    torch.save(
        {"model": model.state_dict(), "config": cfg.__dict__},
        OUT / "model.pt",
    )
    output_path = OUT / "lyrion-jarvis-q4.bin"
    export_osob(model, cfg, tok, output_path)

    final_loss, final_count = evaluate(model, val_rows, tok, cfg, device)
    print(f"best_validation_loss={final_loss:.4f} rows={final_count}")
    print(f"baseline_validation_loss={baseline_loss:.4f}")
    print(f"completed_steps={completed_steps}")
    print(f"Warm-start source: {args.base_bin}")
    print(
        f"Architecture: dim={cfg.dim}, hidden={cfg.hidden_dim}, "
        f"layers={cfg.n_layers}, heads={cfg.n_heads}/{cfg.n_kv_heads}, "
        f"context={cfg.seq_len}, vocab={cfg.vocab_size}"
    )
    print(f"Conversational SFT: train={len(train_encoded)} validation={len(val_rows)}")


if __name__ == "__main__":
    main()
