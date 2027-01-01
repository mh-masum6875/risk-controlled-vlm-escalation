"""Register the pyro_sdis loader in rccascade/data/prepare.py and copy the loader and configs in place."""
import shutil, sys
from pathlib import Path
R = Path(sys.argv[1]); src = Path(__file__).parent
p = R / "code/src/rccascade/data/prepare.py"
t = p.read_text()
if "pyro_sdis" not in t:
    t = t.replace("from . import cctv_gun, dfire, sh17", "from . import cctv_gun, dfire, pyro_sdis, sh17", 1)
    t = t.replace('"cctv_gun": cctv_gun.load}', '"cctv_gun": cctv_gun.load, "pyro_sdis": pyro_sdis.load}', 1)
    assert "pyro_sdis.load" in t
    p.write_text(t)
shutil.copy(src / "pyro_sdis.py", R / "code/src/rccascade/data/pyro_sdis.py")
for d in ("code/configs/datasets", "configs_3090/datasets"):
    for n in ("pyro_sdis.yaml", "pyro_sdis_cvall.yaml"):
        shutil.copy(src / n, R / d / n)
print("patched")
