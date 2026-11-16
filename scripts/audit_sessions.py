"""Faz V8 Adım 0 (KR-051, §12.21): oturum denetimi — salt okuma, `results/v8/audit.md` yazar.

Zenodo (O'Doherty, 583331): config'teki rol oturumlarından diskte olanlar için kanal adları (Day-0 ile aynı düzen mi?),
süre, örnekleme, birim satırı sayısı, kanal başına ateşleme oranı ve oran profilinin Day-0 ile korelasyonu (kanal
kimliği kaymasının kaba göstergesi), hiç ateşlemeyen kanal sayısı.

Dryad (xd2547dkt, TrialData): `data/dryad/*.mat` dosyalarının yapısı — alan adları, deneme sayısı, ilk denemenin alan
şekilleri, skaler alanlar (bin_size, monkey, date, task), spike / unit_guide / pos alanları. Yükleyici bu rapora göre
yazılır.

Kullanım:
    uv run python scripts/audit_sessions.py --config configs/v2_v8.yaml [--dryad-dir data/dryad] [--out results/v8]
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config  # noqa: E402
from src.v2.data import check_roles, session_roles  # noqa: E402


def h5_str(f: Any, ref: Any) -> str:
    return "".join(chr(int(c)) for c in f[ref][()].ravel())


def zenodo_info(path: Path) -> dict[str, Any]:
    """HDF5 (.mat v7.3) → kanal adları, süre, adım, kanal başına oran [C] (tüm birimler, hash dahil)."""
    import h5py

    with h5py.File(path, "r") as f:
        cn = f["chan_names"]
        names = [h5_str(f, cn[0, i]) for i in range(cn.shape[1])]
        t = f["t"][()].ravel()
        sp = f["spikes"]
        counts = np.zeros(sp.shape[1])
        for c in range(sp.shape[1]):
            for u in range(sp.shape[0]):
                a = f[sp[u, c]][()]
                if a.ndim == 2 and a.shape[0] == 1 and a.shape[1] > 0 and np.issubdtype(a.dtype, np.floating):
                    counts[c] += a.shape[1]
        dur = float(t[-1] - t[0])
        return {"names": names, "dur_s": dur, "dt_ms": 1000.0 * float(np.median(np.diff(t))), "units": sp.shape[0],
                "rate": counts / dur, "finger_dims": f["finger_pos"].shape[0]}


def audit_zenodo(cfg: dict[str, Any]) -> list[str]:
    root = Path(cfg["data"]["dir"])
    L = ["## Zenodo 583331: rol oturumları", "",
         "Oran: kanal başına tüm birimlerin (hash dahil) spike/s'si. `ρ(Day-0)`: kanal oran profilinin Day-0 ile Pearson "
         "korelasyonu (kanal kimliği kaymasının kaba göstergesi). `kanal düzeni`: chan_names Day-0 ile birebir aynı mı.", ""]
    for primate in cfg["primates"]:
        r = session_roles(cfg, primate)
        roles = [("ÖN", n) for n in r.pre] + [("Day-0", r.day0)] + [("AYAR", n) for n in r.tune] + \
                [("TEST", n) for n in r.test] + [("EK", n) for n in r.ext]
        p0 = root / f"{r.day0}.mat"
        ref = zenodo_info(p0) if p0.exists() else None
        L += [f"### {primate}", "", "| Rol | Oturum | C | kanal düzeni | süre dk | Δt ms | birim | ort. oran | sessiz kanal "
              "| ρ(Day-0) |", "|---|---|---|---|---|---|---|---|---|---|"]
        missing = []
        for role, n in roles:
            p = root / f"{n}.mat"
            if not p.exists():
                missing.append(n)
                continue
            z = ref if (ref is not None and n == r.day0) else zenodo_info(p)
            same, rho = "—", "—"
            if ref is not None:
                pos = {a: i for i, a in enumerate(z["names"])}
                if z["names"] == ref["names"]:
                    same, rate = "aynı", z["rate"]
                elif all(a in pos for a in ref["names"]) and len(pos) == len(z["names"]):
                    same = f"Day-0 ⊂ ({len(z['names'])} → {len(ref['names'])}, ada göre)"   # KR-052
                    rate = z["rate"][[pos[a] for a in ref["names"]]]
                else:
                    same, rate = f"FARKLI (Day-0 {len(ref['names'])})", None
                if rate is not None:
                    rho = f"{np.corrcoef(rate, ref['rate'])[0, 1]:.3f}"
            L.append(f"| {role} | {n} | {len(z['names'])} | {same} | {z['dur_s'] / 60:.1f} | {z['dt_ms']:.3f} | "
                     f"{z['units']} | {z['rate'].mean():.2f} | {int((z['rate'] == 0).sum())} | {rho} |")
            print(f"[zenodo] {n}", flush=True)
        if missing:
            L += ["", f"Diskte yok ({len(missing)}): {', '.join(missing)}"]
        L.append("")
    return L


def describe(v: Any) -> str:
    if isinstance(v, np.ndarray):
        return f"ndarray {v.shape} {v.dtype}"
    if isinstance(v, (str, int, float, np.generic)):
        return f"{type(v).__name__} = {v!r}"[:120]
    return type(v).__name__


def h5_value(f: Any, obj: Any) -> str:
    """HDF5 nesnesini (gerekirse referansı çözerek) kısa anlatır: karakter dizisi → metin, küçük sayı → değer."""
    import h5py

    if isinstance(obj, h5py.Reference):
        obj = f[obj]
    if isinstance(obj, h5py.Group):
        return f"struct {{{', '.join(list(obj.keys())[:8])}}}"
    a = obj[()]
    if obj.attrs.get("MATLAB_class", b"") in (b"char", "char"):
        return repr("".join(chr(int(c)) for c in np.asarray(a).ravel()))[:80]
    if a.dtype == object or (hasattr(h5py, "check_ref_dtype") and h5py.check_ref_dtype(a.dtype)):
        return f"hücre {a.shape}"
    if a.size <= 4:
        return f"{a.ravel().tolist()} ({a.dtype})"
    return f"{a.shape} {a.dtype}"


def h5_struct_report(f: Any) -> list[str]:
    """MATLAB v7.3 struct dizisi (ör. trial_data): `#refs#` atlanır; alan başına ilk / son deneme çözülür.
    HDF5 MATLAB'ın şeklini ters çevirir: (T, n) olarak görünen dizi MATLAB'da (n, T)'dir."""
    import h5py

    L: list[str] = []
    for top in f:
        if top.startswith("#"):
            continue
        g = f[top]
        if not isinstance(g, h5py.Group):
            L += [f"- değişken `{top}`: {h5_value(f, g)}", ""]
            continue
        fields = list(g.keys())
        n = int(np.prod(g[fields[0]].shape)) if fields else 0
        L += [f"- değişken `{top}`: struct dizisi, {n} eleman (deneme), {len(fields)} alan", "",
              "| alan | ilk deneme | son deneme | uzunluk (son eksen) min / medyan / max |", "|---|---|---|---|"]
        for fn in fields:
            ds = g[fn]
            refs = ds[()].ravel()
            if not (ds.dtype == object or h5py.check_ref_dtype(ds.dtype)):
                L.append(f"| `{fn}` | {h5_value(f, ds)} | | |")
                continue
            lens = ""
            first = f[refs[0]]
            seri = isinstance(first, h5py.Dataset) and first.ndim == 2 and min(first.shape) > 1 and "guide" not in fn
            if seri or fn in ("vel", "pos"):
                ln = [f[r].shape[-1] if isinstance(f[r], h5py.Dataset) and f[r].ndim else 0 for r in refs]
                lens = f"{min(ln)} / {int(np.median(ln))} / {max(ln)} (toplam {sum(ln)})"
            L.append(f"| `{fn}` | {h5_value(f, refs[0])} | {h5_value(f, refs[-1])} | {lens} |")
            if fn.endswith("unit_guide"):
                ug = np.asarray(f[refs[0]][()])                              # HDF5 (2, U) = MATLAB (U, 2): [elektrot, birim]
                ug = ug.T if ug.shape[0] == 2 else ug
                L.append(f"| ↳ `{fn}` ilk deneme | {ug.shape[0]} birim, {len(np.unique(ug[:, 0]))} elektrot; "
                         f"ilk satırlar {ug[:4].tolist()} | | |")
        L.append("")
    return L


def audit_dryad(dryad_dir: Path) -> list[str]:
    files = sorted(dryad_dir.glob("*.mat"))
    L = ["## Dryad xd2547dkt: dosya yapısı", ""]
    if not files:
        return L + [f"`{dryad_dir}` altında .mat yok. İndir: https://doi.org/10.5061/dryad.xd2547dkt "
                    "(ör. Chewie_CO_20150630.mat, 167 MB) → bu klasör.", ""]
    for path in files:
        L += [f"### {path.name} ({path.stat().st_size / 1e6:.0f} MB)", ""]
        try:
            import h5py
            with h5py.File(path, "r") as f:
                L.append("Biçim: HDF5 (.mat v7.3)")
                L += h5_struct_report(f)
            print(f"[dryad] {path.name}", flush=True)
            continue
        except OSError:
            pass
        from scipy.io import loadmat
        m = loadmat(path, squeeze_me=True, struct_as_record=False)
        L.append("Biçim: MATLAB v5 (scipy)")
        for k, v in m.items():
            if k.startswith("__"):
                continue
            arr = np.atleast_1d(v)
            first = arr.flat[0]
            fields = getattr(first, "_fieldnames", None)
            L.append(f"- değişken `{k}`: {describe(v)}; eleman {len(arr)}" + (" (struct dizisi)" if fields else ""))
            if not fields:
                continue
            L += ["", "| alan | ilk deneme | son deneme |", "|---|---|---|"]
            last = arr.flat[-1]
            for fn in fields:
                L.append(f"| `{fn}` | {describe(getattr(first, fn))} | {describe(getattr(last, fn))} |")
            L.append("")
            ln = [getattr(t, "pos", np.zeros((0,))).shape[0] for t in arr.flat if hasattr(t, "pos")]
            if ln:
                L.append(f"Deneme uzunluğu (pos satırı): min {min(ln)}, medyan {int(np.median(ln))}, max {max(ln)}, "
                         f"toplam {sum(ln)}")
            for fn in fields:
                if "unit_guide" in fn:
                    ug = np.asarray(getattr(first, fn))
                    L.append(f"`{fn}`: {ug.shape}; ilk satırlar {ug[:5].tolist()}; benzersiz elektrot "
                             f"{len(np.unique(ug[:, 0])) if ug.ndim == 2 else '?'}")
            L.append("")
        print(f"[dryad] {path.name}", flush=True)
    return L


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v2_v8.yaml")
    p.add_argument("--dryad-dir", default="data/dryad")
    p.add_argument("--out", default="results/v8")
    p.add_argument("--skip-zenodo", action="store_true")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(a.config)
    check_roles(cfg)
    L = ["# Faz V8 Adım 0: oturum denetimi", "", f"Config: `{a.config}`. Salt okuma (`scripts/audit_sessions.py`).", ""]
    if not a.skip_zenodo:
        L += audit_zenodo(cfg)
    L += audit_dryad(Path(a.dryad_dir))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
