"""Plant known bugs one at a time in a scratch copy and check that the test suite catches each.

    python bench/planted_bugs.py            # all bugs
    python bench/planted_bugs.py gamma      # bugs whose name contains "gamma"

Each bug is a single text substitution; the script fails if any bug survives.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# name, file, original text, planted text, tests that must fail
BUGS = [
    ("missing log-Jacobian", "src/augurline/infer/potential.py",
     "                logdet = logdet + ld", "                logdet = logdet",
     ["tests/test_handlers.py", "tests/test_conjugate.py::test_gamma_poisson"]),
    ("leapfrog full step instead of half step", "src/augurline/infer/hmc.py",
     "    half = 0.5 * eps", "    half = eps",
     ["tests/test_samplers.py::test_leapfrog_energy_error_is_second_order", "tests/test_conjugate.py::test_normal_normal"]),
    ("step-size adaptation aims at 0.6", "src/augurline/infer/hmc.py",
     "    target_accept: float = 0.8\n    max_tree_depth", "    target_accept: float = 0.6\n    max_tree_depth",
     ["tests/test_samplers.py::test_step_size_adaptation_reaches_the_target"]),
    ("gamma sampler boost wrong for shape < 1", "src/augurline/rng.py",
     "self.uniform_open() ** (1.0 / shape)", "self.uniform_open() ** shape",
     ["tests/test_distributions.py::test_small_shape_gamma_has_the_right_distribution"]),
    ("R-hat on unsplit chains", "src/augurline/diagnostics.py",
     "    return rhat_basic(split_chains(chains))", "    return rhat_basic(chains)",
     ["tests/test_diagnostics.py::test_split_rhat_catches_trends_that_unsplit_rhat_misses"]),
    ("ESS drops the -1 in tau", "src/augurline/diagnostics.py",
     "    tau = -1.0 + 2.0 * math.fsum", "    tau = 2.0 * math.fsum",
     ["tests/test_diagnostics.py::test_iid_draws_look_converged", "tests/test_diagnostics.py::test_ess_of_an_ar1_process"]),
    ("stick-breaking Jacobian misses the remainder term", "src/augurline/transforms.py",
     "log_z[i] + log_1mz[i] + remaining.log()", "log_z[i] + log_1mz[i]",
     ["tests/test_transforms.py"]),
    ("NUTS multinomial weights use H - H0", "src/augurline/infer/hmc.py",
     "            lw = self.h0 - h\n", "            lw = h - self.h0\n",
     ["tests/test_conjugate.py::test_normal_normal", "tests/test_conjugate.py::test_regression_with_known_noise"]),
    ("Lanczos g off by one half", "src/augurline/special.py",
     "_LANCZOS_G = 7.0", "_LANCZOS_G = 7.5",
     ["tests/test_special.py"]),
    ("product rule drops a term", "src/augurline/tensor.py",
     "lambda x, y: x * y, lambda x, y, z: y, lambda x, y, z: x)", "lambda x, y: x * y, lambda x, y, z: y, lambda x, y, z: y)",
     ["tests/test_tensor.py"]),
    ("particle weights not reset after resampling", "src/augurline/infer/smc.py",
     "            logw = [0.0] * n\n            resamples += 1", "            resamples += 1",
     ["tests/test_vi_smc_enum.py::test_particle_filter_matches_the_kalman_filter"]),
    ("Gamma log density uses the scale as a rate", "src/augurline/distributions.py",
     "return a * b.log() + (a - 1.0) * x.log() - b * x - a.lgamma()",
     "return -a * b.log() + (a - 1.0) * x.log() - x / b - a.lgamma()",
     ["tests/test_distributions.py::test_closed_form_log_densities"]),
]


def main() -> int:
    pick = sys.argv[1] if len(sys.argv) > 1 else ""
    survivors = 0
    with tempfile.TemporaryDirectory(prefix="augurline-bugs-") as tmp:
        for name, rel, old, new, tests in BUGS:
            if pick and pick not in name:
                continue
            work = Path(tmp) / "copy"
            if work.exists():
                shutil.rmtree(work)
            shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("web", ".git", "__pycache__", "*.egg-info"))
            target = work / rel
            text = target.read_text()
            if text.count(old) != 1:
                print(f"SETUP ERROR  {name}: pattern found {text.count(old)} times in {rel}")
                return 2
            target.write_text(text.replace(old, new))
            start = time.perf_counter()
            res = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests],
                                 cwd=work, capture_output=True, text=True)
            took = time.perf_counter() - start
            caught = res.returncode == 1
            survivors += not caught
            print(f"{'caught ' if caught else 'MISSED '} {took:6.1f}s  {name}")
    print(f"{survivors} planted bug(s) survived")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
