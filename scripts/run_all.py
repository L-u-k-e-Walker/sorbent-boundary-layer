"""Regenerate every result and figure (about 15 minutes on a laptop: 01-06 isothermal
study ~5 min, 07-09 water + heat of adsorption ~10 min; 08 uses up to 12 processes).
Order matters: 05 reads the Biot sweep written by 02."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_validation.py", "02_biot_sweep.py", "03_layer_thickness.py",
         "04_slip_vs_noslip.py", "05_regime_map.py", "06_three_layers.py",
         "07_thermal_validation.py", "08_water_thermal.py", "09_layers_on_isotherm.py"]

for s in STEPS:
    t0 = time.time()
    print(f"== {s}", flush=True)
    subprocess.run([sys.executable, str(HERE / s)], check=True, cwd=HERE.parent)
    print(f"   done in {time.time() - t0:.0f} s", flush=True)
