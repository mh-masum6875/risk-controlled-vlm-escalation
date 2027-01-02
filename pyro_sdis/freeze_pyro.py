"""Freeze the Pyro-SDIS prompts in their own file before any Pyro-SDIS frame is scored, and check that the
shared settings and the rendered smoke prompt are identical to the frozen D-Fire ones.
usage: python freeze_pyro.py <new_frozen.json> <dicc_frozen.json>"""
import json, sys
from pathlib import Path

from rccascade.utils import dataset_config, vlm_config
from rccascade.vlm.frozen import freeze

out, ref = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
names = [f"pyro_sdis_cv{i}" for i in range(5)]
doc = freeze(vlm_config(), {n: dataset_config(n) for n in names}, path=out, force=not out.exists())
same_shared = doc["shared"] == ref["shared"]
dref = next(v for k, v in sorted(ref["spec"]["datasets"].items()) if k.startswith("dfire"))
same_prompt = all(doc["spec"]["datasets"][n]["rendered"][v]["smoke"] == dref["rendered"][v]["smoke"]
                  for n in names for v in dref["rendered"])
print(json.dumps({"hash": doc["hash"][:12], "shared_equal_to_dfire": same_shared,
                  "rendered_smoke_prompt_equal_to_dfire": same_prompt}))
if not (same_shared and same_prompt):
    raise SystemExit("settings differ from the frozen D-Fire ones")
