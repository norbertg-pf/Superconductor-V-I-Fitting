"""Regression tests of the fit-logic audit (11 Dec 2026).

Synthetic ramps with a known truth: V = V_ofs + L·dI/dt + R·I + Vc·(I/Ic)^n + white noise,
a rest at 0 A, a ramp of 10 A/s to 1.08 Ic and a dump to 0 A (quench).

1. Step 1 before Step 2: the GUI trims the ramp start (5 % of Imax) before the fit. The trim removed every I = 0
   point, so V_ofs was never subtracted: L came out 2.5 times too large. Now V_ofs is measured on the untrimmed sweep.
2. Standard errors of the log-log fit: polyfit's covariance of the SMOOTHED points was 7 to 19 times too small
   (only 8-13 % of the runs were inside ±2σ). Now the measured noise is carried through the smoothing filter and the
   line, plus the covariance of the Step 4 line. The values of Ic and n do not change.
3. The non-linear fit: σ(n) did not include the Step 4 line (64 % inside ±2σ); the window could only shrink.
4. The quench trim cut 1 % of ALL points: a 30 min rest before the ramp cut the transition away.
5. No covariance gives NaN, never 0. The "Lock Ec2/Ec1 = 10" box reaches the fit. Importing the package runs no git.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import savgol_filter

from fitting import service as S

IC, N, TAP_CM, EC = 1000.0, 25.0, 10.0, 1.0e-6         # A, -, cm, V/cm
V_OFS, L_H, R_OHM, NOISE = 3.0e-6, 0.2e-6, 0.5e-9, 0.3e-6


def ramp(seed: int, rest_s: float = 30.0, noise: float = NOISE):
    """(t, I, E) of one recording at 100 S/s; E in V/cm on a 10 cm tap."""
    rng = np.random.default_rng(seed)
    fs, rate, top = 100.0, 10.0, 1.08
    n_rest, n_ramp = int(rest_s * fs), int(top * IC / rate * fs)
    current = np.concatenate([np.zeros(n_rest), np.arange(1, n_ramp + 1) / fs * rate,
                              np.linspace(top * IC, 0.0, 51)[1:], np.zeros(3000)])
    t = np.arange(current.size) / fs
    didt = np.gradient(current, 1 / fs)
    didt[n_rest + n_ramp:] = 0.0
    volts = (V_OFS + L_H * didt + R_OHM * current + EC * TAP_CM * np.clip(current / IC, 0, None) ** N
             + rng.normal(scale=noise, size=current.size))
    return t, current, volts / TAP_CM


def gui_fit(t, current, e, **over):
    """run_fit of the GUI for one curve: Step 1 on the untrimmed sweep, Step 2 trim, run_full_fit."""
    from fitting import tab as T
    settings = S.FitSettings(criterion_voltage=EC, sample_length_cm=TAP_CM, ec1=0.1 * EC, ec2=EC,
                             pct_x_min=float(current.min()), pct_x_max=float(current.max()), **over)
    settings = T._with_untrimmed_offset(settings, current, e)
    keep = T._build_trim_mask(None, current, trim_start_abs=30.0, trim_start_pct=0.05, trim_quench=True)
    return S.run_full_fit(t[keep], current[keep], e[keep], settings)


def test_thermal_offset_is_measured_before_the_trim():
    result = gui_fit(*ramp(1))
    assert result.ok and result.thermal_offset_applied
    assert result.V_ofs * TAP_CM == pytest.approx(V_OFS, abs=0.05e-6)
    assert result.inductance_L == pytest.approx(L_H, rel=0.05)                # Before: 0.499 µH
    assert result.ramp_inductive_ratio == pytest.approx(0.2, rel=0.05)        # Before: 0.499


def test_given_thermal_offset_is_used_as_given():
    t, current, e = ramp(2)
    result = S.run_full_fit(t, current, e, S.FitSettings(sample_length_cm=TAP_CM, criterion_voltage=EC,
                                                         thermal_offset=1.234e-7))
    assert result.ok and result.thermal_offset_applied and result.V_ofs == 1.234e-7


def test_savgol_transpose_is_the_adjoint_of_scipy():
    rng = np.random.default_rng(7)
    for n, window, poly in ((50, 7, 2), (400, 51, 2), (1000, 201, 2), (30, 5, 1), (13, 13, 2)):
        x, a = rng.normal(size=n), rng.normal(size=n)
        assert a @ savgol_filter(x, window, poly, mode="interp") == pytest.approx(
            S._savgol_transpose(a, window, poly) @ x, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("over", [{}, {"weight_mode": S.WEIGHT_MODE_EQUAL},
                                  {"fit_method": S.FIT_METHOD_NONLINEAR}], ids=["loglog", "equal", "nonlinear"])
def test_standard_errors_match_the_scatter(over):
    """Over 40 noise realizations the reported σ agrees with the real scatter (before: 13 to 19 times smaller)."""
    rows = np.array([(r.Ic, r.n_value, r.sigma_Ic, r.sigma_n) for r in
                     (gui_fit(*ramp(seed), **over) for seed in range(40)) if r.ok])
    assert len(rows) == 40
    ic, n, sigma_ic, sigma_n = rows.T
    assert abs(ic.mean() - IC) < 3 * ic.std(ddof=1) / np.sqrt(len(ic)) + 0.05
    assert abs(n.mean() - N) < 3 * n.std(ddof=1) / np.sqrt(len(n)) + 0.05
    assert 0.65 < sigma_ic.mean() / ic.std(ddof=1) < 1.6
    assert 0.65 < sigma_n.mean() / n.std(ddof=1) < 1.6


def test_quench_trim_margin_ignores_a_long_rest():
    """30 min at 0 A before the ramp: before the fix the margin (1 % of all points) cut the ramp at 886 A."""
    from fitting import tab as T
    t, current, e = ramp(3, rest_s=1800.0)
    keep = T._build_trim_mask(None, current, trim_start_abs=30.0, trim_start_pct=0.05, trim_quench=True)
    assert current[keep].max() > 0.98 * current.max()
    result = gui_fit(t, current, e)
    assert result.ok and result.Ic == pytest.approx(IC, abs=1.0)


def test_nonlinear_reports_the_window_and_points_it_used():
    result = gui_fit(*ramp(4), fit_method=S.FIT_METHOD_NONLINEAR)
    assert result.ok and result.n_points_used > 100
    lo, hi = result.power_fit_window
    assert lo < hi <= result.ic_history[-2] * (1 + 1e-12) or len(result.ic_history) == 1


def test_no_covariance_gives_nan_not_zero():
    assert np.isnan(S._standard_error(np.inf)) and np.isnan(S._standard_error(np.nan))
    assert S._standard_error(4.0) == 2.0 and S._standard_error(-1e-30) == 0.0


def test_lock_ratio_default_is_the_iec_decade():
    from fitting import tab as T
    settings = T._settings_from_profile({"fit_method": S.FIT_METHOD_LOG_LOG}, use_length=True, length_cm=TAP_CM)
    assert settings.auto_ec_lock_iec_ratio is True
    assert S.FitSettings().auto_ec_lock_iec_ratio is True


def test_missing_ec1_cap_does_not_slide_the_window_down(monkeypatch):
    """No lower Ec1 cap: the search keeps Ec2 at or above the start (before: one decade down)."""
    t, current, e = ramp(5)
    keep = current > 50.0
    x, y = current[keep], e[keep]
    v0, r = S.fit_linear_baseline(x, y, 160.0, 540.0)
    tried = []
    real = S.fit_n_value_log_log
    monkeypatch.setattr(S, "fit_n_value_log_log", lambda *a, **k: tried.append(k["Ec2"]) or real(*a, **k))
    S.auto_adjust_loglog_window(
        x, y, V0=v0, R=r, ec1=1e-7, ec2=1e-6, criterion_E=1e-6, point_sigma=None, weight_mode="equal",
        ec1_min=None, ec2_min=1e-8, ec1_max=1e-6, ec2_max=5e-6, target_r2=1.1)
    assert len(tried) > 3 and min(tried) >= 1e-6 * (1 - 1e-9)


def test_import_of_the_service_runs_no_git():
    """A host program imports fitting.service; the build number (git rev-list) waits for __version__."""
    code = ("import subprocess, sys\n"
            "calls = []\n"
            "real = subprocess.check_output\n"
            "subprocess.check_output = lambda *a, **k: calls.append(a) or real(*a, **k)\n"
            "import fitting.service\n"
            "assert not calls, calls\n"
            "import fitting\n"
            "assert '__version__' not in vars(fitting)\n"
            "assert fitting.__version__.startswith('v')\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fit_recording_is_the_run_fit_of_the_tab():
    """Host programs call service.fit_recording: the same numbers as the tab (Step 1, Step 2, Steps 3-5)."""
    t, current, e = ramp(6)
    result, keep = S.fit_recording(t, current, e, S.FitSettings(criterion_voltage=EC, sample_length_cm=TAP_CM,
                                                                ec1=0.1 * EC, ec2=EC))
    reference = gui_fit(t, current, e)
    assert keep is not None and keep.sum() < keep.size
    for name in ("Ic", "n_value", "sigma_Ic", "sigma_n", "V_ofs", "V0", "R", "inductance_L", "r_squared"):
        assert getattr(result, name) == getattr(reference, name), name


def test_quench_drop_index_matches_the_loop():
    rng = np.random.default_rng(9)
    for _ in range(50):
        x = np.cumsum(rng.normal(size=300)) + np.linspace(0, 40, 300)
        x[rng.integers(0, 300, 5)] = np.nan
        expected = None
        peak = int(np.nanargmax(x))
        for i in range(peak + 1, x.size):
            if x[i] < 0.98 * x[peak] and x[i] < x[i - 1]:
                expected = i
                break
        if x[peak] <= 0 or peak >= x.size - 3:
            expected = None
        assert S.detect_quench_drop_index(x) == expected
