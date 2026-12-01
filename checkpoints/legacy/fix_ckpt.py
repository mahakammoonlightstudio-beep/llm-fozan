"""Perbaiki config fozan_mini.pt (deteksi konteks sebenarnya dari bobotnya)."""
import torch
from model import FozanMini

ck = torch.load("fozan_mini.pt", map_location="cpu", weights_only=False)
st, c = ck["model_state"], ck["config"]

ok = None
for bs in (128, 192, 256):
    m = FozanMini(c["vocab_size"], dim=c["dim"], heads=c["heads"],
                  layers=c["layers"], block_size=bs)
    try:
        m.load_state_dict(st)
        ok = bs
        break
    except Exception:
        continue

print("konteks sebenarnya:", ok)
if ok is None:
    raise SystemExit("GAGAL: bobot tidak cocok dengan config manapun")
if ok != c["block_size"]:
    c["block_size"] = ok
    torch.save(ck, "fozan_mini.pt")
    print(f"fozan_mini.pt DIPERBAIKI: block_size {ok}")
else:
    print("config sudah benar, tidak ada yang perlu diubah")
