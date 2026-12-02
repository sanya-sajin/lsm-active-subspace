from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from probpipe import workflow_run

from lsmas.inference.step_record import history_dataset
from lsmas.problems import load_inverse_problem

SEED = 3
PARTICLES = 40

problem = load_inverse_problem("harvard_forest_small", scales="fixed")
records = []

with workflow_run(seed=SEED):
    problem.condition(
        method="enskit_eki",
        method_options={"n_particles": PARTICLES, "callbacks": [records.append]},
    )

out = Path("runs/harvard_forest_eki_seed3")
out.mkdir(parents=True, exist_ok=True)
history_dataset(records).to_netcdf(out / "eki_trace.nc", engine="h5netcdf")

observed = np.asarray(problem.data["nee"])
betas = []
rmse = []

print("stage   beta      ensemble-mean NEE RMSE   failed")
for record in records:
    residual = record.predictions.mean(axis=0) - observed
    error = np.sqrt(np.mean(residual**2))
    betas.append(record.beta)
    rmse.append(error)
    print(f"{record.step:>5}   {record.beta:>7.4f}   {error:>22.3f}   {record.n_failed:>6}")

final_beta = records[-1].beta + records[-1].increment
calls = sum(record.predictions.shape[0] for record in records)
print(f"Final beta = {final_beta:.6f} | simulator calls = {calls}")

fig, ax = plt.subplots()
ax.plot(betas, rmse, marker="o")
ax.set(
    xlabel="Tempering level at evaluation",
    ylabel="Ensemble-mean NEE RMSE",
    title="Harvard Forest SIPNET calibration",
)
fig.tight_layout()
fig.savefig(out / "calibration_trace.png", dpi=180)