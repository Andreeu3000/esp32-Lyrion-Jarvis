import json, subprocess
from pathlib import Path
entries=json.loads(Path("output/tokenizer-fixture.json").read_text(encoding="utf-8"))
lookup={e["text"]:i for i,e in enumerate(entries)}
byte_ids={int(e["text"][3:5],16):i for i,e in enumerate(entries) if e["type"]==6}
special_ids={e["text"]:i for i,e in enumerate(entries) if e["type"]==4}
def encode(text):
    ids=[]; i=0
    while i<len(text):
        sp=next((s for s in special_ids if text.startswith(s,i)),None)
        if sp:
            ids.append(special_ids[sp]); i+=len(sp); continue
        j=i+1
        while j<len(text) and not any(text.startswith(s,j) for s in special_ids): j+=1
        part=text[i:j]
        norm=("▁" if part and part[0] not in " \n" else "")+part.replace(" ","▁")
        work=[]
        for ch in norm:
            work.extend([lookup[ch]] if ch in lookup else [byte_ids[b] for b in ch.encode("utf-8")])
        while len(work)>1:
            best=(-1e30,-1,-1)
            for k in range(len(work)-1):
                a,b=entries[work[k]],entries[work[k+1]]
                if a["type"] in (3,4) or b["type"] in (3,4): continue
                mid=lookup.get(a["text"]+b["text"])
                if mid is not None and entries[mid]["score"]>best[0]: best=(entries[mid]["score"],k,mid)
            if best[1]<0: break
            work[best[1]:best[1]+2]=[best[2]]
        ids.extend(work); i=j
    return ids
for text in ["Tú: hola, ¿cómo estás?","Lyrion: ¡bien! acción, pingüino.","mañana hay café y programación"]:
    expected=encode(text)
    raw=subprocess.check_output(["/tmp/tokenizer-parity","output/tokenizer-fixture.bin",text],text=True).strip()
    actual=[int(x) for x in raw.split(",")] if raw else []
    assert actual==expected,(text,expected,actual)
print("Python/C++ tokenizer parity: OK")
