"""Cross-vessel test (Reviewer 1, comment 2).

Triton and Poseidon (both container ships of FuelCast) share eight machinery
channels (two generator shaft powers and the port and starboard propeller speed,
power and torque) and seven covariates. Ceto shares no machinery channel with
either and is left out. On these shared channels the detector is trained on the
healthy training part of one vessel (source) and applied to the other (target);
the target contributes its healthy calibration part (normalisation and alarm
thresholds) and its test part with injected faults. Each vessel is standardised
with the statistics of its own healthy training part, the minimum a deployment
on a new vessel needs. The in-vessel result on the same channels is the reference.

Usage: python exp_cross.py
"""
import os

import data_v2 as DV
from exp_main import run_one
from gpu import env_info

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "cross")
MACH = ["Consumer_GeneratorEngine1_ShaftPower", "Consumer_GeneratorEngine2_ShaftPower",
        "Propeller_Port_RotationSpeed", "Propeller_Port_ShaftPower", "Propeller_Port_ShaftTorque",
        "Propeller_Starboard_RotationSpeed", "Propeller_Starboard_ShaftPower", "Propeller_Starboard_ShaftTorque"]
COV = ["Weather_WaveHeight", "Weather_WindSpeed10M", "Weather_Temperature2M", "Weather_SurfacePressure",
       "Environment_SeaFloorDepth", "Ship_SpeedOverGround", "Ship_SpeedThroughWater"]
PAIRS = [("CPS_Triton", "CPS_Poseidon"), ("CPS_Poseidon", "CPS_Triton")]


def main(runs=3):
    print(env_info(), flush=True)
    for r in range(runs):
        for src, tgt in PAIRS:
            ds = DV.build_ship(src, r, mach=MACH, cov=COV)
            dt = DV.build_ship(tgt, r, mach=MACH, cov=COV)
            # in-vessel reference on the shared channels
            run_one(tgt, r, out_dir=OUT, views_only="ae", view_set="fixed", d=dt, tag=f"in_{tgt}_run{r}")
            hyb = dict(dt)
            hyb["train"] = ds["train"]
            run_one(tgt, r, out_dir=OUT, views_only="ae", view_set="fixed", d=hyb, tag=f"x_{src}_to_{tgt}_run{r}")


if __name__ == "__main__":
    main()
