---
venue: IROS
year: 2025
repo: HITSZcjh__uav_ftc
url: https://github.com/HITSZcjh/uav_ftc
commit: 96fecf4
paper: Learning-Based Passive Fault-Tolerant Control of a Quadrotor with Rotor Failure
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py
base_image: python:3.8-slim
gpu_required: "no"
data: bundled (released ONNX policy validation.onnx)
demo: "runs upstream validation/main.py headless: released RL policy hovers a simulated quadrotor at [1,1,3] m, rotor 2 fails completely at t=2.5 s; saves plots, GIF, CSV and checks recovery"
run_command: docker build -t osrr/hitszcjh__uav_ftc:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hitszcjh__uav_ftc:demo
result: partial
result_detail: "released policy recovers from complete rotor-2 failure: max pos err 0.50 m, min z 2.75 m, last-1 s mean pos err 0.052 m, yaw spin 21.5 rad/s, tilt 10.5 deg; paper's Flightmare comparisons, 10,000-run test and real-world Table II not reproducible (no training/PX4 code released)"
fixes: none needed in upstream code; headless wrapper (Agg backend, plt.show disabled, figures/animation saved to files)
image_size: 380 MB
build_minutes: 1
work_minutes: 35
date: "2026-12-13"
---

## Summary

The repository releases only the trained fault-tolerant policy (`validation/validation.onnx`) and a
small Python quadrotor simulator with a cascaded high-level controller (`validation/main.py`). I
containerized it on `python:3.8-slim` with the versions the README lists and ran the upstream script
unchanged in headless mode. The policy flies to [1, 1, 3] m, then rotor 2 fails completely at t = 2.5 s.
The quadrotor drops 0.25 m, settles into the expected fast yaw spin (about 21.5 rad/s), and returns to
the target within 0.05 m. This qualitatively matches the paper's complete-failure recovery (Fig. 5).
The result is `partial`: the release itself is partial (README TODO: no training pipeline and no
PX4 real-world framework), the simulator is not the paper's Flightmare setup, and the paper's
comparisons against NMPC/INDI, its 10,000-run randomized test and its real-world Table II cannot be
rerun. No network was trained; inference ran on CPU (`--cpus=3`, `NVIDIA_VISIBLE_DEVICES=void`).

## Repository

- HEAD 96fecf4 ("Add citing information"). Files: `README.md`, `validation/{main.py, high_level_controller.py, uav_model.py, validation.onnx}` and two tracked `__pycache__/*.pyc`.
- Triage: Python only, no DL framework (onnxruntime inference only), no upstream Docker files.
- Paper (arXiv:2503.02649): Selector-Controller network trained with PPO + behavior cloning + selector supervision in Flightmare; quadrotor parameters in Table I (m = 0.764 kg, J = diag(0.0036, 0.0029, 0.0053), l = 0.125 m, tau_f = 0.025 s) are the same as in `uav_model.py`. Simulation results are given only as figures (Fig. 5, 7, 9); the only numbers are the real-world ones in Table II (ours: max xy err 0.312 m, mean xy err 0.100 m).

## Steps

1. Read README and code. `main.py` loads the ONNX policy with `CPUExecutionProvider`, simulates 3000 steps of 2.5 ms, injects `model.k = [1, 0, 1, 1]` after step 1000, then calls `model.log_show()` and `plt.show()` (interactive figures plus a 3D attitude `FuncAnimation`).
2. Wrote `Dockerfile` (python:3.8-slim; `numpy==1.24.4 matplotlib==3.7.4 onnx==1.17.0 onnxruntime==1.16.3` from the README; `MPLBACKEND=Agg`; non-root `USER demo`). Built in about 1 min; image 380 MB.
3. Wrote `docker/run_demo.py`: runs `validation/main.py` unchanged with `runpy.run_path(..., run_name="__main__")`, replaces `plt.show` with a no-op, saves both figures as PNG, saves the animation (`model.ani`) as `attitude.gif` with the pillow writer (this also removes matplotlib's "Animation was deleted without rendering" warning), writes `trajectory.csv` from the logged state (sub-sampled by `log_show` to 0.02 s), and checks: all states finite; z > 1 m throughout; mean position error in the last 1 s < 0.3 m; mean |wz| > 5 rad/s in the last 1 s (a passive FTC with one rotor lost must spin about the yaw axis). Outputs go to `$DEMO_OUTPUT_DIR` or a `tempfile` directory.
4. First run: a tilt metric I print used the wrong quaternion indices (reported 83.7 deg); fixed to use qx, qy (10.5 deg). The pass criteria did not change. Also fixed a pyflakes warning (f-string without placeholders); `pyflakes docker/run_demo.py` is clean.
5. Checked that the default run works as user `demo` without a volume (temp dir output) and with `-v out:/out -e DEMO_OUTPUT_DIR=/out`. Run time about 13 s (2 s without the GIF). GPU not used (temperature 34 C at start, untouched).

## Result

```
[demo] running /uav_ftc/validation/main.py (3000 steps x 2.5 ms, rotor 2 fails at t=2.5 s)
[demo] saved /out/figure_1.png
[demo] saved /out/figure_2.png
[demo] saved /out/attitude.gif
[demo] samples=375 duration=7.50 s finite=True
[demo] before failure: pos err at t=2.48 s = 0.048 m, max |wz| = 0.17 rad/s
[demo] after failure : min z = 2.750 m, max z = 2.998 m, max pos err = 0.502 m
[demo] last 1 s      : mean pos = [0.996, 0.977, 2.953], mean pos err = 0.052 m, mean |wz| = 21.53 rad/s, mean tilt = 10.5 deg
[demo] criteria: finite, z > 1 m throughout, final pos err < 0.3 m, spinning (|wz| > 5 rad/s) after rotor loss
[demo] outputs in /out
[demo] RESULT: PASS
```

The state plot (`figure_1.png`) shows the expected shape: px, py rise to 1 m in about 2 s; after the
failure px dips to about 0.65 m and py rises to about 1.25 m, pz drops to 2.75 m; wz rises to about 21.5 rad/s within about 1.5 s
and everything settles back on [1, 1, 3] m by t of about 6 s, with small oscillations at the spin frequency in wx, wy.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HITSZcjh__uav_ftc.git
cd HITSZcjh__uav_ftc
docker build -t osrr/hitszcjh__uav_ftc:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/hitszcjh__uav_ftc:demo
# keep figures, GIF and CSV
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v "$PWD/out:/out" -e DEMO_OUTPUT_DIR=/out osrr/hitszcjh__uav_ftc:demo
```

(`-e NVIDIA_VISIBLE_DEVICES=void` only matters on hosts whose default Docker runtime is nvidia.)

## Limitations / notes

- Only the released validation scenario runs (one fixed case: complete failure of rotor 2, target [1, 1, 3]). The paper's Fig. 5 case (target [1.5, 0, 3], failure at 5 s, baselines NMPC/INDI/Uniform PFTC), the Fig. 9 randomized 10,000-run test, the ablations (training curves) and the real-world Table II are not covered by the release; baselines and the Flightmare environment are not included. The paper gives no numerical simulation results, so the comparison is qualitative.
- The released simulator is a simple Euler-integrated model, not Flightmare; its parameters match the paper's Table I.
- No training was run (no training code is released; also out of scope).
- The upstream `main.py` is unchanged; matplotlib windows are replaced by files only in the wrapper. The tracked `validation/__pycache__/*.pyc` (Python 3.8) are not copied into the image.
- All containers were run with `--cpus=3`; CPU only.
