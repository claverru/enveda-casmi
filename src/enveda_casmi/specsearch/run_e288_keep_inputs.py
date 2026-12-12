from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

_E288_RAW = os.environ.get("E308_E288_DIR", "").strip()
if _E288_RAW:
    _E288_DIR = str(Path(_E288_RAW).resolve())
    if _E288_DIR not in sys.path:
        sys.path.insert(0, _E288_DIR)


def _save_safe_inputs(work_dir: Path, dst: Path) -> None:
    src = work_dir / "safe_inputs.npz"
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        os.replace(src, dst)
    except OSError:
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise


def main() -> None:
    e288_raw = os.environ.get("E308_E288_DIR", "").strip()
    if not e288_raw:
        raise RuntimeError("E308_E288_DIR is required")
    e288_dir = str(Path(e288_raw).resolve())
    if e288_dir not in sys.path:
        sys.path.insert(0, e288_dir)

    save_dst_s = os.environ.get("E308_SAVE_SAFE_INPUTS", "").strip()
    save_dst = Path(save_dst_s) if save_dst_s else None

    import run_phase4_e288

    orig_rmtree = run_phase4_e288.shutil.rmtree

    def wrapped_rmtree(path, *args, **kwargs):
        if save_dst is not None:
            raw = os.fspath(path)
            if isinstance(raw, str):
                _save_safe_inputs(Path(raw), save_dst)
        return orig_rmtree(path, *args, **kwargs)

    run_phase4_e288.shutil.rmtree = wrapped_rmtree
    try:
        run_phase4_e288.CliApp.run(run_phase4_e288.RunPhase4SafeCLI)
    finally:
        run_phase4_e288.shutil.rmtree = orig_rmtree


if __name__ == "__main__":
    main()
