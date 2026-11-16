"""Var olan oturum önbelleklerine .mat'tan kanal adlarını (`chan_names`) ekler (KR-052, `data.align_channels`).

NeuroBench'siz ve hızlı: .mat'tan yalnız `chan_names` okunur. Kanal adı zaten olan önbelleğe dokunulmaz.
Yeni üretilen önbellekler (`src/data/primate.py` `build_cache`) adları kendisi yazar; bu betik eski önbellekler içindir.

Kullanım:
    uv run python scripts/add_channel_names.py --config configs/v2_v8.yaml --mat-dir data/primate --names indy_20160407_02 [...]
    uv run python scripts/add_channel_names.py --config configs/v2_v8.yaml --mat-dir D --all     # tüm rol oturumları
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.primate import add_channel_names  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.v2.data import session_roles  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--mat-dir", default=None, help=".mat klasörü (varsayılan data.dir)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--names", nargs="+")
    g.add_argument("--all", action="store_true", help="config'teki tüm hayvanların tüm rol oturumları")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    names = a.names or [n for h in cfg["primates"] for n in session_roles(cfg, h).all()]
    for n in names:
        added = add_channel_names(cfg["data"], n, Path(a.mat_dir) if a.mat_dir else None)
        print(f"[{'eklendi' if added else 'var'}] {n}", flush=True)


if __name__ == "__main__":
    main()
