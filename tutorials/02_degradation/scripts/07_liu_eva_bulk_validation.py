# %% [markdown]
# # Validating bulk EVA aging against Liu et al.
#
# Do the published equations reproduce the published curves? We compare
# `pvdeg.degradation.liu_eva_bulk` with [Liu et al. (2024)](https://doi.org/10.1002/pip.3771):
# the two polyethylene (PE) bond-fraction curves in supporting Fig. S1c and the
# default Young's modulus and yield-strength curves in Fig. 3A-B. The reference
# points are **digitized model predictions**, not measurements or author code.
# This comparison does not test fracture resistance or predict delamination onset.
#
# Install from the repository root (`pip install -e .`) to use the reference CSVs in `tests/data/liu_eva`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pvdeg import TEST_DATA_DIR
from pvdeg.degradation import liu_eva_bulk
from pvdeg.utilities import get_kinetics

reference_dir = TEST_DATA_DIR / "liu_eva"
pe_reference = pd.read_csv(
    reference_dir / "fig_s1c_pe_bond_fraction.csv", index_col="age_years"
)
bulk_reference = pd.read_csv(
    reference_dir / "fig_3ab_bulk_mechanics.csv", index_col="age_years"
)
hours_per_year = 365 * 24
parameters = get_kinetics("D046")

# %% [markdown]
# ## From field age to a validation residual
#
# At each field age the bulk function calculates VA and PE bond fractions and
# degree of cure, then uses them to calculate modulus and yield strength. Each
# age is independent of the preceding age. The residual is the model prediction
# minus the published value at the same age.


# %%
def direct_case(reference, end_year, *, uv_correction=True):
    reference = reference.set_axis(
        pd.Index(reference.index * hours_per_year, name="age_hours")
    )
    hours = np.union1d(reference.index, np.linspace(0, end_year * hours_per_year, 601))
    bulk = liu_eva_bulk(hours, uv_correction=uv_correction)
    return reference, bulk, bulk.loc[reference.index, reference.columns] - reference


pe_without_uv_correction = direct_case(
    pe_reference.pe_fraction_no_correction.to_frame("pe_fraction"),
    15,
    uv_correction=False,
)
pe_with_uv_correction = direct_case(
    pe_reference.pe_fraction_with_correction.to_frame("pe_fraction"), 15
)
mechanics = direct_case(bulk_reference, 30)

# %% [markdown]
# ## The UV correction and the physical bound are different
#
# The UV correction multiplies the radical-formation rate by $g_1(t)$ (SI Eq. S3).
# Both SI curves use Eq. 6; only the effective rate changes. In pvdeg we assume
# the fraction of *original* PE bonds remaining is bounded to $[0,1]$ before
# calculating the mechanical properties (Eqs. 10-11), consistent with the published curves.
#
# For the dashed comparison line only, evaluate Eq. 6 **without** the bound.
# For modulus and yield strength, change only the PE contribution: from Eqs. 10-11
# the change in their shared multiplier is $\alpha_{PE,0}(p_{raw}-p_{bounded})$.
# All other properties and the solid lines come from the public pvdeg function.


# %%
def printed_pe(hours, corrected):
    p = parameters
    uv = p["k_uv"]
    if corrected:
        uv = uv * p["g1_amplitude"] * np.exp(-p["g1_decay"] * hours)
    scission = -np.expm1(-p["k_scission"] * hours)
    return 1 - p["a"] * uv * (
        hours - (1 / p["k_scission"] + 1 / (p["b"] * uv)) * scission
    )


def unbounded_prediction(state, field, corrected):
    raw_pe = pd.Series(printed_pe(state.index.to_numpy(), corrected), index=state.index)
    if field == "pe_fraction":
        return raw_pe
    base_key = {"youngs_modulus_mpa": "E_0", "yield_strength_mpa": "sigma_y_0"}[field]
    delta = (1 - parameters["alpha_va_0"]) * (raw_pe - state.pe_fraction)
    return state[field] + parameters[base_key] * delta


zero_year = {
    flag: brentq(lambda years: printed_pe(years * hours_per_year, flag), 0, 30)
    for flag in (False, True)
}

# %% [markdown]
# ## Comparing curves, not fitting them
#
# Each top panel shows the equations and digitized reference points on the
# published time interval. The corresponding lower panel shows **pvdeg minus
# the published value**, evaluated at the exact age of each point, not at the
# nearest line-plot sample. Dotted vertical lines mark the first zero of Eq. 6
# when it falls in the displayed interval. Shading is a digitization allowance, **not** a
# confidence interval. The PE allowance (0.0004 in fraction) covers rounding
# of the SI vector paths; the mechanical allowances (0.30 and 0.07 MPa) are
# about three vertical pixels in their respective source panels.


# %%
def comparison_figure(panels, end_year, residual_scale, residual_label):
    rows = []
    style = {
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 135,
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(7.1, 3.9),
            sharex="col",
            gridspec_kw={"height_ratios": [2.1, 1]},
        )
        fig.subplots_adjust(
            left=0.11, right=0.98, bottom=0.24, top=0.92, hspace=0.13, wspace=0.39
        )
        for col, (title, field, case, corrected, ylabel, allowance) in enumerate(
            panels
        ):
            ax, res = axes[:, col]
            published, state, differences = case
            reference = published[field]
            residual = differences[field]
            raw = unbounded_prediction(state, field, corrected)
            years = state.index / hours_per_year
            reference_years = reference.index / hours_per_year
            np.testing.assert_allclose(
                residual, 0, rtol=0, atol=allowance, err_msg=title
            )
            rows.append(
                (
                    title,
                    reference.size,
                    (raw.loc[reference.index] - reference).abs().max(),
                    residual.abs().max(),
                    allowance,
                )
            )

            (solid,) = ax.plot(years, state[field], color="#006890", lw=2)
            (dashed,) = ax.plot(years, raw, color="#64364b", ls="--", lw=1.1)
            points = ax.scatter(
                reference_years,
                reference,
                facecolors="none",
                edgecolors="#ae4b00",
                s=19,
                lw=1,
                zorder=3,
            )
            ax.set_title(
                f"({'ab'[col]})  {title}", loc="left", fontweight="bold", fontsize=10
            )
            ax.set_ylabel(ylabel)
            if field == "pe_fraction":
                ax.set_yticks(
                    [1, 0, -2, -4, -6, -8] if not corrected else [0.25, 0.5, 0.75, 1]
                )
            else:
                ax.yaxis.set_major_locator(plt.MaxNLocator(5))
            limit = residual_scale * allowance
            res.axhspan(-limit, limit, color="#deeee9")
            res.axhline(0, color="0.45", lw=0.7)
            res.scatter(
                reference_years, residual * residual_scale, s=10, color="#006890"
            )
            res.set(
                xlabel="Field age (years)",
                ylabel=residual_label,
                ylim=(-1.25 * limit, 1.25 * limit),
                yticks=[-limit, 0, limit],
            )
            for axis in (ax, res):
                axis.set_xlim(0, end_year)
                axis.set_xticks(np.arange(0, end_year + 1, 5))
                if zero_year[corrected] < end_year:
                    axis.axvline(zero_year[corrected], ls=":", lw=0.9, color="0.4")
        fig.legend(
            [solid, dashed, points],
            ["pvdeg (bounded)", "Printed (unbounded)", "Published (digitized)"],
            loc="lower center",
            ncol=3,
            frameon=False,
        )
        plt.show()
    return rows


# %% [markdown]
# ### Figure 1. Remaining polyethylene bonds
#
# **Left:** without the UV correction, Eq. 6 crosses zero at about 4.88 years
# (dotted line). The published curve stays at zero beyond that age. **Right:**
# with the correction, about a quarter of the original bonds remain at 15 years,
# where Fig. S1c ends. Negative values on the dashed curve are mathematical
# outputs, not physical bond counts. Each panel uses its own vertical scale.

# %%
# NBVAL_IGNORE_OUTPUT
pe_label = "Remaining PE bond fraction"
pe_rows = comparison_figure(
    [
        (
            "No UV correction",
            "pe_fraction",
            pe_without_uv_correction,
            False,
            pe_label,
            0.0004,
        ),
        (
            "With UV correction",
            "pe_fraction",
            pe_with_uv_correction,
            True,
            pe_label,
            0.0004,
        ),
    ],
    end_year=15,
    residual_scale=1e4,
    residual_label=r"Difference ($10^{-4}$)",
)

# %% [markdown]
# ### Figure 2. Bulk mechanical properties
#
# The default mechanical curves use the UV correction. Eq. 6 crosses zero at
# about 22.15 years (dotted lines). Past that age, negative PE would subtract
# from both properties. With its contribution held at zero, VA bonds and cure
# still contribute: the model does **not** predict zero stiffness or strength.
# Yield strength follows the same aging multiplier as modulus; it is not
# independently measured here.

# %%
# NBVAL_IGNORE_OUTPUT
bulk_rows = comparison_figure(
    [
        (
            "Young's modulus",
            "youngs_modulus_mpa",
            mechanics,
            True,
            "Modulus (MPa)",
            0.30,
        ),
        (
            "Yield strength",
            "yield_strength_mpa",
            mechanics,
            True,
            "Yield strength (MPa)",
            0.07,
        ),
    ],
    end_year=30,
    residual_scale=1,
    residual_label="Difference (MPa)",
)

# %% [markdown]
# ## Agreement at every reference age
#
# Maximum absolute differences are reported in bond fraction for the first two
# rows and MPa for the last two. Compare each maximum with its own allowance;
# these are not errors against experimental measurements. No parameters were
# fitted to these points.

# %%
summary = pd.DataFrame(
    pe_rows + bulk_rows,
    columns=[
        "Curve",
        "Points",
        "Max |raw - figure|",
        "Max |pvdeg - figure|",
        "Allowance",
    ],
)
print(summary.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
