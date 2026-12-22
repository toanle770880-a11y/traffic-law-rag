"""Sửa lỗi PDF tách chữ tiếng Việt (vd 'ng ười' -> 'người', 'ch ở' -> 'chở')."""
import re
import unicodedata
from collections import Counter

_W = re.compile(r"[^\W\d_]+", re.U)
_CONS = re.compile(r"^(ngh|ng|ph|ch|th|nh|kh|tr|gi|qu|[bcdđghklmnpqrstvx])$", re.I)
_VOW = "aăâeêiioôơuưyáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
_START = re.compile(r"^[^\W\d_]")


def build_vocab(*texts):
    c = Counter()
    for t in texts:
        c.update(w.lower() for w in _W.findall(unicodedata.normalize("NFC", t)))
    return c


def fix_text(text: str, vocab_clean: Counter, vocab_all: Counter) -> str:
    text = unicodedata.normalize("NFC", text)

    def fix_line(line):
        toks = line.split(" ")
        out = []
        for b in toks:
            if out and b and _START.match(b):
                a = out[-1]
                a_core = a.lower()
                ab = (a + re.match(r"^[^\W\d_]+", b).group(0)).lower() if re.match(r"^[^\W\d_]+", b) else ""
                b_core = re.match(r"^[^\W\d_]+", b).group(0).lower() if re.match(r"^[^\W\d_]+", b) else ""
                if _CONS.match(a) and (len(a) > 1 or (b_core and b_core[0] in _VOW)):
                    out[-1] = a + b; continue
                if b_core and b_core[0] in _VOW and vocab_clean.get(b_core, 0) == 0 and len(b_core) <= 4 and _W.fullmatch(a):
                    out[-1] = a + b; continue
                if (_W.fullmatch(a) and len(a) <= 3 and vocab_all.get(ab, 0) >= 2
                        and vocab_clean.get(a_core, 0) < 8 and vocab_clean.get(b_core, 0) < 8):
                    out[-1] = a + b; continue
            out.append(b)
        return " ".join(out)

    return "\n".join(fix_line(l) for l in text.split("\n"))
