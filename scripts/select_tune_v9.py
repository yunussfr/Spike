"""KR-055: Indy AYAR kümesinin genişletilmesi (sonuçlardan önce, gün aralığına göre tabakalı; deterministik).

Kural: hayvanın rolsüz (yedek) oturumları Day-0'dan gün aralığına göre sıralanır, sayıca `--strata` eşit tabakaya
bölünür, her tabakanın alt medyanı seçilir (eşitlikte ad sırası). Oturum listesi Zenodo 583331 API'sinden (ya da
`--listing` ile kaydedilmiş JSON'dan); md5 ve boyut aynı listeden. Çıktı config'e yazılacak satırlardır.

    uv run python scripts/select_tune_v9.py --config configs/v2_v8.yaml --primate indy --strata 3
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config  # noqa: E402
from src.v2.data import session_date, session_roles  # noqa: E402

ZENODO = "https://zenodo.org/api/records/583331"


def listing(path: str | None) -> dict[str, tuple[str, int]]:
    """{oturum: (md5, bayt)}"""
    if path:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        req = urllib.request.Request(ZENODO, headers={"User-Agent": "spike-research-client"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8"))
    return {f["key"][:-4]: (f["checksum"].split(":")[-1], int(f["size"])) for f in d["files"] if f["key"].endswith(".mat")}


def select(names: list[str], day0: str, strata: int) -> list[tuple[str, int]]:
    d0 = session_date(day0)
    gaps = sorted(((session_date(n) - d0).days, n) for n in names)
    n = len(gaps)
    out = []
    for s in range(strata):
        grp = gaps[s * n // strata: (s + 1) * n // strata]
        if grp:
            g, name = grp[(len(grp) - 1) // 2]
            out.append((name, g))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="seçimden ÖNCEKİ roller (V8: configs/v2_v8.yaml)")
    p.add_argument("--primate", default="indy")
    p.add_argument("--strata", type=int, default=3)
    p.add_argument("--listing", default=None, help="Zenodo kayıt JSON'u (yoksa API)")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    r = session_roles(cfg, a.primate)
    files = listing(a.listing)
    used = set(r.all())
    d0 = session_date(r.day0)
    spare = sorted(n for n in files if n.startswith(a.primate + "_") and n not in used and session_date(n) > d0)
    print(f"{a.primate}: Zenodo {sum(1 for n in files if n.startswith(a.primate + '_'))} oturum, rollerde {len(used)}, "
          f"Day-0 sonrası yedek {len(spare)}")
    sel = select(spare, r.day0, a.strata)
    for n, g in sel:
        md5, size = files[n]
        print(f"  {n}: +{g} gün  md5 {md5}  {size / 1e6:.0f} MB")
    print("tune_files ek:", [n for n, _ in sel])


if __name__ == "__main__":
    main()
