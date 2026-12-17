"""Are the 95 % intervals honest? Repeat a fit over many noise seeds and count how often the
interval contains the truth. A single seed (tests/test_inverse.py) cannot show this."""

import numpy as np
from scipy import stats

from transport_phenomena_experiments.heat import fin, inverse
from transport_phenomena_experiments.mass import stefan

D, L = 4e-3, 0.15
AC, P = fin.pin_section(D)
T_INF, T_B = 298.15, 373.15


def test_steady_profile_interval_covers_truth_95_percent_of_the_time():
    m_true = 30.0
    x = np.array([0.01, 0.02, 0.04, 0.07, 0.12])
    Lc = fin.corrected_length(L, AC, P)
    clean = T_INF + 75 * fin.theta_adiabatic_tip(x, Lc, m_true)
    hits = []
    for seed in range(400):
        rng = np.random.default_rng(1000 + seed)
        res, _ = inverse.fit_steady_profile(x, clean + rng.normal(0, 0.1, x.size), T_B, T_INF,
                                            AC, P, L, m0=20.0)
        hits.append(abs(res["m"] - m_true) <= res.ci("m"))
    # 400 Bernoulli(0.95) draws: standard deviation 1.1 %, so 0.92-0.975 is about 3 sigma
    assert 0.92 <= np.mean(hits) <= 0.975


def test_stefan_slope_interval_is_student_t_times_standard_error():
    t = np.linspace(0.0, 36 * 3600, 19)
    z = np.sqrt(0.03**2 + 4.7e-9 * t) + np.random.default_rng(5).normal(0, 1e-4, t.size)
    fit = stefan.fit_stefan_tube(t, z, 0.03, 40.9, 17100.0, 0.077, 0.0)
    assert np.isclose(fit.K_ci95, stats.t.ppf(0.975, t.size - 2) * fit.K_se, rtol=1e-12)
