#!/usr/bin/env python3
"""Create a tiny valid Oso blob for testing the real C++ tokenizer loader."""
import struct, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lyrion_jarvis import ByteBPE, MAGIC
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"output/tokenizer-fixture.bin"
texts=["Tú: hola, ¿cómo estás?","Lyrion: ¡bien! acción, pingüino.","mañana hay café y programación"]
tok=ByteBPE.train(texts,512)
OUT.parent.mkdir(parents=True,exist_ok=True)
tok.save(OUT.with_suffix(".json"))
V=len(tok.entries); D=32; H=32; L=1; NH=1; NKV=1; S=64
p=bytearray()
for e in tok.entries:
    b=e["text"].encode("utf-8")
    p.extend(struct.pack("<fBB",float(e["score"]),int(e["type"]),len(b))); p.extend(b)
def q4(elems):
    assert elems%32==0
    return (struct.pack("<e",1e-12)+bytes([0x88])*16)*(elems//32)
def f32(n): return struct.pack("<"+"f"*n,*([1.0]*n))
p.extend(q4(V*D)); p.extend(f32(D)); p.extend(q4(V*D))
kv=D*NKV//NH
p.extend(f32(D)); p.extend(q4(D*D)); p.extend(q4(kv*D)); p.extend(q4(kv*D)); p.extend(q4(D*D))
p.extend(f32(D)); p.extend(q4(H*D)); p.extend(q4(H*D)); p.extend(q4(D*H))
total=64+len(p)
h=struct.pack("<12I2f2I",MAGIC,1,V,D,H,L,NH,NKV,S,1,2,32,1e-5,10000.0,1,total)
assert len(h)==64
OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_bytes(h+p)
print(f"fixture {OUT}: {OUT.stat().st_size} bytes; vocab={V}")
