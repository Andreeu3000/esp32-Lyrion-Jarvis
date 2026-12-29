import struct, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import lyrion_jarvis as lj

class TokenizerTests(unittest.TestCase):
    def test_role_tokens_are_atomic(self):
        tok=lj.ByteBPE.train(["Hola, ¿cómo estás? Lyrion: respuesta"],512)
        ids=tok.encode("Lyrion: Hola")
        self.assertEqual(ids[0],tok.special_ids["Lyrion:"])
        self.assertEqual(tok.entries[ids[0]]["type"],4)
    def test_utf8_byte_fallback_is_complete(self):
        tok=lj.ByteBPE.train(["ñandú, acción, pingüino"],512)
        self.assertEqual(len(tok.byte_ids),256)
        ids=tok.encode("¿Qué tal? ñandú")
        self.assertTrue(ids and all(0<=i<len(tok.entries) for i in ids))
    def test_merge_scores_prioritize_early_merges(self):
        tok=lj.ByteBPE.train(["aaaaaaaa bbbbbbbb"],512)
        self.assertTrue(any(e["score"]>0 for e in tok.entries if e["type"]==1 and len(e["text"])>1))

class QuantizationTests(unittest.TestCase):
    def test_q4_block_layout(self):
        import numpy as np
        x=np.linspace(-1,1,32,dtype=np.float32)
        class T:
            def detach(self): return self
            def float(self): return self
            def cpu(self): return self
            def numpy(self): return x
            def reshape(self,*a): return x.reshape(*a)
        packed=lj.q4_row(T())
        self.assertEqual(len(packed),18)
        d=struct.unpack("<e",packed[:2])[0]; vals=[]
        for b in packed[2:]: vals.append(((b&15)-8)*d)
        for b in packed[2:]: vals.append(((b>>4)-8)*d)
        self.assertEqual(len(vals),32)
        self.assertLess(max(abs(float(a)-b) for a,b in zip(x,vals)),0.15)

class HeaderTests(unittest.TestCase):
    def test_header_is_64_bytes(self):
        c=lj.Config()
        h=struct.pack("<12I2f2I",lj.MAGIC,1,2048,c.dim,c.hidden_dim,c.n_layers,c.n_heads,c.n_kv_heads,c.seq_len,c.bos_id,c.eos_id,32,c.rms_norm_eps,c.rope_freq_base,1,64)
        self.assertEqual(len(h),64)
        self.assertEqual(struct.unpack("<12I2f2I",h)[-1],64)

if __name__=="__main__": unittest.main()
