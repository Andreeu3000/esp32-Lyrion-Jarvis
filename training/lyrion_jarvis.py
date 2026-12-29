#!/usr/bin/env python3
"""Train a small Lyrion-Jarvis model from random initialization; export OsoHeader/Q4_0."""
import argparse, collections, glob, json, random, struct
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/"datasets"; OUT=ROOT/"output"
MAGIC=0x424F534F; SPECIAL=["<unk>","<s>","</s>","<pad>"]; ROLES=["Tú:","Lyrion:"]

@dataclass
class Config:
    vocab_size:int=2048; dim:int=256; hidden_dim:int=768; n_layers:int=8
    n_heads:int=8; n_kv_heads:int=2; seq_len:int=128; bos_id:int=1; eos_id:int=2
    rms_norm_eps:float=1e-5; rope_freq_base:float=10000.0

def read_texts():
    paths=sorted(glob.glob(str(DATA/"pretrain"/"*.txt")))
    if not paths: raise SystemExit("Agrega corpus UTF-8 a datasets/pretrain/*.txt")
    return [Path(p).read_text(encoding="utf-8") for p in paths]

def split_roles(s):
    out=[]; i=0
    while i<len(s):
        hit=next((r for r in ROLES if s.startswith(r,i)),None)
        if hit: out.append((1,hit)); i+=len(hit)
        else:
            j=i+1
            while j<len(s) and not any(s.startswith(r,j) for r in ROLES): j+=1
            out.append((0,s[i:j])); i=j
    return out

class ByteBPE:
    def __init__(self,entries):
        self.entries=entries; self.lookup={e["text"]:i for i,e in enumerate(entries)}
        self.byte_ids={int(e["text"][3:5],16):i for i,e in enumerate(entries) if e["type"]==6}
        self.special_ids={e["text"]:i for i,e in enumerate(entries) if e["type"]==4}
    @classmethod
    def train(cls,texts,size):
        entries=[{"text":s,"score":0.0,"type":3} for s in SPECIAL]
        entries += [{"text":f"<0x{b:02X}>","score":0.0,"type":6} for b in range(256)]
        entries += [{"text":r,"score":0.0,"type":4} for r in ROLES]
        words=[]; chars=collections.Counter()
        for text in texts:
            for special,part in split_roles(text):
                if special: continue
                word=list(part.replace(" ","▁")); words.append(word); chars.update(word)
        known=set()
        for ch,_ in chars.most_common():
            if len(entries)>=size: break
            if ch not in known: entries.append({"text":ch,"score":0.0,"type":1}); known.add(ch)
        seqs=[x[:] for x in words]; rank=1
        while len(entries)<size:
            counts=collections.Counter()
            for seq in seqs: counts.update(zip(seq,seq[1:]))
            pair=None
            for ab,n in counts.most_common():
                merged=ab[0]+ab[1]
                if len(merged.encode("utf-8"))<255 and merged not in known: pair=ab; break
            if pair is None: break
            merged=pair[0]+pair[1]; known.add(merged)
            entries.append({"text":merged,"score":float(size-rank),"type":1})
            for seq in seqs:
                i=0
                while i<len(seq)-1:
                    if (seq[i],seq[i+1])==pair: seq[i:i+2]=[merged]
                    else: i+=1
            rank+=1
        return cls(entries)
    def encode(self,text,add_bos=False):
        ids=[1] if add_bos else []
        for isrole,part in split_roles(text):
            if isrole: ids.append(self.special_ids[part]); continue
            norm=("▁" if part and part[0] not in " \n" else "")+part.replace(" ","▁")
            work=[]
            for ch in norm:
                if ch in self.lookup: work.append(self.lookup[ch])
                else: work.extend(self.byte_ids[b] for b in ch.encode("utf-8"))
            while len(work)>1:
                best_score=-1e30; best_pos=-1; best_id=-1
                for i in range(len(work)-1):
                    a,b=self.entries[work[i]],self.entries[work[i+1]]
                    if a["type"] in (3,4) or b["type"] in (3,4): continue
                    mid=self.lookup.get(a["text"]+b["text"])
                    if mid is not None and self.entries[mid]["score"]>best_score:
                        best_score=self.entries[mid]["score"]; best_pos=i; best_id=mid
                if best_pos<0: break
                work[best_pos:best_pos+2]=[best_id]
            ids.extend(work)
        return ids
    def save(self,p): Path(p).write_text(json.dumps(self.entries,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    @classmethod
    def load(cls,p): return cls(json.loads(Path(p).read_text(encoding="utf-8")))

class RMSNorm(nn.Module):
    def __init__(self,d,eps): super().__init__(); self.weight=nn.Parameter(torch.ones(d)); self.eps=eps
    def forward(self,x): return self.weight*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c.dim; kv=d*c.n_kv_heads//c.n_heads
        self.c=c; self.attn_norm=RMSNorm(d,c.rms_norm_eps); self.ffn_norm=RMSNorm(d,c.rms_norm_eps)
        self.wq=nn.Linear(d,d,bias=False); self.wk=nn.Linear(d,kv,bias=False); self.wv=nn.Linear(d,kv,bias=False); self.wo=nn.Linear(d,d,bias=False)
        self.w_gate=nn.Linear(d,c.hidden_dim,bias=False); self.w_up=nn.Linear(d,c.hidden_dim,bias=False); self.w_down=nn.Linear(c.hidden_dim,d,bias=False)
    def forward(self,x):
        B,T,D=x.shape; c=self.c; hd=D//c.n_heads
        z=self.attn_norm(x); q=self.wq(z).view(B,T,c.n_heads,hd).transpose(1,2)
        k=self.wk(z).view(B,T,c.n_kv_heads,hd).transpose(1,2); v=self.wv(z).view(B,T,c.n_kv_heads,hd).transpose(1,2)
        pos=torch.arange(T,device=x.device,dtype=torch.float32); inv=c.rope_freq_base**(-torch.arange(0,hd,2,device=x.device).float()/hd)
        ang=pos[:,None]*inv[None,:]; co=ang.cos()[None,None]; si=ang.sin()[None,None]
        def rope(t):
            a,b=t[...,0::2],t[...,1::2]
            return torch.stack((a*co-b*si,a*si+b*co),-1).flatten(-2)
        q,k=rope(q),rope(k); rep=c.n_heads//c.n_kv_heads
        k=k.repeat_interleave(rep,1); v=v.repeat_interleave(rep,1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.wo(a.transpose(1,2).contiguous().view(B,T,D))
        z=self.ffn_norm(x); return x+self.w_down(F.silu(self.w_gate(z))*self.w_up(z))

class Lyrion(nn.Module):
    def __init__(self,c):
        super().__init__(); self.token_embd=nn.Embedding(c.vocab_size,c.dim)
        self.layers=nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.output_norm=RMSNorm(c.dim,c.rms_norm_eps); self.output_weight=nn.Linear(c.dim,c.vocab_size,bias=False)
    def forward(self,ids):
        x=self.token_embd(ids)
        for layer in self.layers: x=layer(x)
        return self.output_weight(self.output_norm(x))

def read_sft():
    p=DATA/"sft"/"tools.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []

def train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); texts=read_texts(); cfg=Config(seq_len=a.seq_len)
    OUT.mkdir(exist_ok=True); tp=OUT/"tokenizer.json"
    if tp.exists() and not a.rebuild_tokenizer: tok=ByteBPE.load(tp)
    else:
        tok=ByteBPE.train(texts+[x["prompt"]+x["completion"] for x in read_sft()],cfg.vocab_size); tok.save(tp)
    cfg.vocab_size=len(tok.entries); model=Lyrion(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.1)
    ck=OUT/"checkpoint.pt"; step=0
    if a.resume and ck.exists():
        state=torch.load(ck,map_location=device,weights_only=False); model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); step=state["step"]
    model.train()
    chunks=[]
    for text in texts:
        ids=tok.encode(text)
        for start in range(0,max(1,len(ids)-1),max(1,cfg.seq_len//2)):
            part=ids[start:start+cfg.seq_len+1]
            if len(part)>1: chunks.append(part)
    if not chunks: raise SystemExit("Corpus sin secuencias entrenables")
    for n in range(a.pretrain_steps):
        xx=torch.zeros((a.batch_size,cfg.seq_len),dtype=torch.long); yy=torch.full_like(xx,-100)
        for i in range(a.batch_size):
            s=random.choice(chunks); k=min(cfg.seq_len,len(s)-1); xx[i,:k]=torch.tensor(s[:k]); yy[i,:k]=torch.tensor(s[1:k+1])
        xx=xx.to(device); yy=yy.to(device); loss=F.cross_entropy(model(xx).reshape(-1,cfg.vocab_size),yy.reshape(-1),ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1
        if (n+1)%a.log_every==0: print(f"pretrain {n+1}/{a.pretrain_steps} loss={loss.item():.4f}",flush=True)
        if (n+1)%a.save_every==0: torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,"config":asdict(cfg)},ck)
    rows=read_sft()
    if a.sft_steps and not rows: raise SystemExit("Ejecuta training/generate_sft.py primero")
    for n in range(a.sft_steps):
        batch=random.choices(rows,k=a.batch_size); xx=torch.zeros((a.batch_size,cfg.seq_len),dtype=torch.long); yy=torch.full_like(xx,-100)
        for i,r in enumerate(batch):
            p=tok.encode(r["prompt"]); z=tok.encode(r["completion"]+"\n")[:cfg.seq_len]
            prompt_budget=max(0,cfg.seq_len+1-len(z)); p=p[-prompt_budget:] if prompt_budget else []
            seq=(p+z)[:cfg.seq_len+1]
            cut=min(len(p),len(seq)-1); inp=seq[:-1]; tgt=[-100]*max(0,cut-1)+seq[cut:]
            k=min(len(inp),cfg.seq_len); xx[i,:k]=torch.tensor(inp[:k]); yy[i,:k]=torch.tensor(tgt[:k])
        xx=xx.to(device); yy=yy.to(device); loss=F.cross_entropy(model(xx).reshape(-1,cfg.vocab_size),yy.reshape(-1),ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1
        if (n+1)%a.log_every==0: print(f"sft {n+1}/{a.sft_steps} loss={loss.item():.4f}",flush=True)
    torch.save({"model":model.state_dict(),"config":asdict(cfg)},OUT/"model.pt")
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,"config":asdict(cfg)},ck)
    print(f"Training complete: {device}, step={step}, vocab={cfg.vocab_size}")

def q4_row(t):
    a=t.detach().float().cpu().numpy().reshape(-1)
    if len(a)%32: raise ValueError("Q4 dimensions must be multiples of 32")
    out=bytearray()
    for i in range(0,len(a),32):
        block=a[i:i+32]; d=float(np.max(np.abs(block))/7.0)
        if d<1e-12: d=1e-12
        q=np.clip(np.rint(block/d),-8,7).astype(np.int16)+8
        out.extend(struct.pack("<e",d)); out.extend(bytes((int(q[j])&15)|((int(q[j+16])&15)<<4) for j in range(16)))
    return bytes(out)

def export():
    state=torch.load(OUT/"model.pt",map_location="cpu",weights_only=False); c=Config(**state["config"]); sd=state["model"]; tok=ByteBPE.load(OUT/"tokenizer.json")
    if len(tok.entries)!=c.vocab_size: raise ValueError("Tokenizer vocab mismatch")
    p=bytearray()
    for e in tok.entries:
        b=e["text"].encode("utf-8")
        if len(b)>255: raise ValueError("Token string too long")
        p.extend(struct.pack("<fBB",float(e["score"]),int(e["type"]),len(b))); p.extend(b)
    def norm(n): p.extend(sd[n].detach().float().numpy().astype("<f4").tobytes())
    def q(n): p.extend(q4_row(sd[n]))
    q("token_embd.weight"); norm("output_norm.weight"); q("output_weight.weight")
    for i in range(c.n_layers):
        k=f"layers.{i}."; norm(k+"attn_norm.weight")
        for n in ("wq","wk","wv","wo"): q(k+n+".weight")
        norm(k+"ffn_norm.weight")
        for n in ("w_gate","w_up","w_down"): q(k+n+".weight")
    # Verify the tokenizer contract expected by oso_encode().
    if len(tok.byte_ids)!=256 or "Tú:" not in tok.special_ids or "Lyrion:" not in tok.special_ids:
        raise ValueError("Tokenizer must contain all 256 byte tokens and both role tokens (type=4)")
    if any(e["type"] not in (1,3,4,6) for e in tok.entries):
        raise ValueError("Unsupported tokenizer token type")
    if c.dim%32 or c.hidden_dim%32 or c.dim%c.n_heads or c.n_heads%c.n_kv_heads:
        raise ValueError("Architecture dimensions are incompatible with Q4/GQA runtime")
    total=64+len(p); h=struct.pack("<12I2f2I",MAGIC,1,c.vocab_size,c.dim,c.hidden_dim,c.n_layers,c.n_heads,c.n_kv_heads,c.seq_len,c.bos_id,c.eos_id,32,c.rms_norm_eps,c.rope_freq_base,1,total)
    assert len(h)==64
    path=OUT/"lyrion-jarvis-q4.bin"; path.write_bytes(h+p)
    # Recompute exact payload size using oso_init_from_buffer's parser order.
    kv_dim=c.dim*c.n_kv_heads//c.n_heads
    q4=lambda n: (n//32)*18
    expected=64+sum(6+len(e["text"].encode("utf-8")) for e in tok.entries)
    expected+=q4(c.vocab_size*c.dim)+4*c.dim+q4(c.vocab_size*c.dim)
    for _ in range(c.n_layers):
        expected+=4*c.dim+q4(c.dim*c.dim)+2*q4(kv_dim*c.dim)+q4(c.dim*c.dim)+4*c.dim
        expected+=2*q4(c.hidden_dim*c.dim)+q4(c.dim*c.hidden_dim)
    if expected!=path.stat().st_size or total!=expected:
        raise ValueError(f"Binary layout mismatch: expected {expected}, wrote {path.stat().st_size}")
    print(f"{path}: {path.stat().st_size:,} bytes; config={asdict(c)}")

def main():
    ap=argparse.ArgumentParser(); sp=ap.add_subparsers(dest="cmd",required=True); t=sp.add_parser("train")
    for name,default,typ in [("pretrain-steps",1000,int),("sft-steps",300,int),("batch-size",4,int),("seq-len",128,int),("lr",3e-4,float),("seed",42,int),("threads",2,int),("log-every",25,int),("save-every",100,int)]:
        t.add_argument("--"+name,type=typ,default=default)
    t.add_argument("--resume",action="store_true"); t.add_argument("--rebuild-tokenizer",action="store_true"); sp.add_parser("export")
    a=ap.parse_args()
    if a.cmd=="train": train(a)
    else: export()
if __name__=="__main__": main()
