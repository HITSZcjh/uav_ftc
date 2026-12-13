"""Headless validation demo for uav_ftc.

Runs the upstream ``validation/main.py`` unchanged (released ONNX policy,
rotor 2 fails at t = 2.5 s), saves its figures as PNG files and checks the
logged trajectory. Prints ``[demo] RESULT: PASS`` or ``[demo] RESULT: FAIL``.

Output directory: ``$DEMO_OUTPUT_DIR`` or a new temporary directory.
"""
import os
import runpy
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.environ.get("UAV_FTC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = os.path.join(REPO, "validation", "main.py")
FAIL_TIME = 2.5          # main.py: rotor 2 fails after step 1000 (ts = 0.0025 s)
TARGET = np.array([1.0, 1.0, 3.0])  # main.py: pos_desired


def main():
    out_dir = os.environ.get("DEMO_OUTPUT_DIR") or tempfile.mkdtemp(prefix="uav_ftc_demo_")
    os.makedirs(out_dir, exist_ok=True)

    sys.path.insert(0, os.path.dirname(MAIN))
    plt.show = lambda *a, **k: None  # headless: figures are saved below
    print(f"[demo] running {MAIN} (3000 steps x 2.5 ms, rotor 2 fails at t={FAIL_TIME} s)")
    g = runpy.run_path(MAIN, run_name="__main__")

    for n in plt.get_fignums():
        path = os.path.join(out_dir, f"figure_{n}.png")
        plt.figure(n).savefig(path, dpi=100)
        print(f"[demo] saved {path}")

    model = g["model"]
    gif = os.path.join(out_dir, "attitude.gif")
    model.ani.save(gif, writer="pillow", fps=25)  # 3D attitude animation built by log_show()
    print(f"[demo] saved {gif}")
    log = np.asarray(model.log_state_list)  # subsampled by log_show to 0.02 s
    dt = 0.02
    t = np.arange(len(log)) * dt
    pos = log[:, 0:3]
    w = log[:, 10:13]
    np.savetxt(os.path.join(out_dir, "trajectory.csv"), np.column_stack((t, log)), delimiter=",",
               header="t,px,py,pz,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz,f1,f2,f3,f4", comments="")

    finite = bool(np.all(np.isfinite(log)))
    pre = t < FAIL_TIME
    post = t >= FAIL_TIME
    last = t >= t[-1] - 1.0
    err = np.linalg.norm(pos - TARGET, axis=1)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (log[:, 7] ** 2 + log[:, 8] ** 2), -1, 1)))
    print(f"[demo] samples={len(log)} duration={t[-1] + dt:.2f} s finite={finite}")
    print(f"[demo] before failure: pos err at t=2.48 s = {err[pre][-1]:.3f} m, max |wz| = {np.abs(w[pre, 2]).max():.2f} rad/s")
    print(f"[demo] after failure : min z = {pos[post, 2].min():.3f} m, max z = {pos[post, 2].max():.3f} m, "
          f"max pos err = {err[post].max():.3f} m")
    print(f"[demo] last 1 s      : mean pos = {[round(float(c), 3) for c in pos[last].mean(0)]}, "
          f"mean pos err = {err[last].mean():.3f} m, mean |wz| = {np.abs(w[last, 2]).mean():.2f} rad/s, "
          f"mean tilt = {tilt[last].mean():.1f} deg")

    ok = (finite and pos[:, 2].min() > 1.0 and err[last].mean() < 0.3
          and np.abs(w[last, 2]).mean() > 5.0)
    print("[demo] criteria: finite, z > 1 m throughout, final pos err < 0.3 m, "
          "spinning (|wz| > 5 rad/s) after rotor loss")
    print(f"[demo] outputs in {out_dir}")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
