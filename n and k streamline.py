import io
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter
import streamlit as st
import tmm

st.set_page_config(
    page_title="UV-Vis KK + TMM Optical Fitter",
    page_icon="☀️",
    layout="wide",
)

HC_EV_NM = 1239.84198

E_KK_GRID = np.linspace(0.5, 6.0, 1101)
DE_KK = float(E_KK_GRID[1] - E_KK_GRID[0])
_E_col = E_KK_GRID[:, None]
_Ep_row = E_KK_GRID[None, :]
_denom = (_Ep_row**2) - (_E_col**2)
np.fill_diagonal(_denom, np.inf)
KK_KERNEL = (2.0 / np.pi) * (_Ep_row / _denom) * DE_KK


def load_multi_thickness_excel(uploaded_file, sheet_name=0):
    """
    Parses the multi-thickness Excel layout:
      Row 0 (Excel Row 1): 'Thickness (nm)' | d1 | d2 | ...
      Row 1 (Excel Row 2): 'Sample No:'     | s1 | s2 | ...
      Rows 2-3 (Excel 3-4): Column headers
      Row 4+ (Excel 5+):   Wavelength (nm)  | OD1 | OD2 | ...
    """
    raw_df = pd.read_excel(
        uploaded_file, sheet_name=sheet_name, header=None, engine="openpyxl"
    )

    thicknesses = []
    sample_names = []
    valid_col_indices = []

    for col_idx in range(1, raw_df.shape[1]):
        d_val = pd.to_numeric(raw_df.iloc[0, col_idx], errors="coerce")
        if pd.notna(d_val) and d_val > 0:
            thicknesses.append(float(d_val))
            s_name = str(raw_df.iloc[1, col_idx]).strip()
            if not s_name or s_name.lower() == "nan":
                s_name = f"Film_{col_idx}"
            sample_names.append(s_name)
            valid_col_indices.append(col_idx)

    data_block = raw_df.iloc[4:, [0] + valid_col_indices].copy()
    data_block = data_block.apply(pd.to_numeric, errors="coerce").dropna()
    data_block = data_block.sort_values(by=data_block.columns[0]).drop_duplicates(
        subset=data_block.columns[0]
    )

    wls = data_block.iloc[:, 0].values.astype(float)
    if np.max(wls) < 50.0:
        wls *= 1000.0

    spectra_matrix = data_block.iloc[:, 1:].values.astype(float)
    return wls, spectra_matrix, np.array(thicknesses), sample_names


def gaussian_kk_nk(wavelengths_nm, osc_params):
    eps_inf = osc_params[0]
    eps2_grid = np.zeros_like(E_KK_GRID)

    for j in range(1, len(osc_params), 3):
        A_j, E0_j, sig_j = osc_params[j], osc_params[j + 1], osc_params[j + 2]
        if A_j > 0.0:
            eps2_grid += A_j * (
                np.exp(-0.5 * ((E_KK_GRID - E0_j) / sig_j) ** 2)
                - np.exp(-0.5 * ((E_KK_GRID + E0_j) / sig_j) ** 2)
            )

    eps1_grid = eps_inf + KK_KERNEL @ eps2_grid

    E_query = HC_EV_NM / wavelengths_nm
    eps1 = np.interp(E_query, E_KK_GRID, eps1_grid)
    eps2 = np.maximum(np.interp(E_query, E_KK_GRID, eps2_grid), 0.0)

    eps_mag = np.sqrt(eps1**2 + eps2**2)
    n = np.sqrt(0.5 * (eps_mag + eps1))
    k = np.sqrt(0.5 * np.maximum(eps_mag - eps1, 0.0))
    return n, k


def simulate_film_on_glass_od(
    wavelengths_nm, n_film, k_film, d_film_nm, baseline_glass=False, n_glass=1.52
):
    d_list = [np.inf, float(d_film_nm), 1e6, np.inf]
    c_list = ["i", "c", "i", "i"]
    T_arr = np.empty_like(wavelengths_nm)

    for idx, (lam, nf, kf) in enumerate(zip(wavelengths_nm, n_film, k_film)):
        n_list = [1.0, nf + 1j * kf, n_glass, 1.0]
        res = tmm.inc_tmm("s", n_list, d_list, c_list, th_0=0.0, lam_vac=float(lam))
        T_arr[idx] = max(float(res["T"]), 1e-9)

    if baseline_glass:
        R_ag = ((n_glass - 1.0) / (n_glass + 1.0)) ** 2
        T_blank = (1.0 - R_ag) ** 2 / (1.0 - R_ag**2)
        T_rel = np.clip(T_arr / T_blank, 1e-9, 1.5)
        return -np.log10(T_rel), T_arr

    return -np.log10(T_arr), T_arr


def compute_baseline_od(wls, b_off, b_slope):
    return b_off + b_slope * ((wls[-1] - wls) / 1000.0)
def build_single_adaptive_oscillators(
    wls_fit, od_meas, d_film, use_blank_glass=False, n_osc=12
):
    tail_len = max(6, len(od_meas) // 12)
    raw_tail = float(np.median(od_meas[-tail_len:]))

    tail_wls = wls_fit[-tail_len:]
    tail_ods = od_meas[-tail_len:]
    if len(tail_wls) >= 2 and (tail_wls[-1] - tail_wls[0]) > 10.0:
        slope_est = float(
            np.clip(
                (tail_ods[0] - tail_ods[-1])
                / ((tail_wls[-1] - tail_wls[0]) / 1000.0),
                -0.05,
                0.35,
            )
        )
    else:
        slope_est = 0.0

    glass_ref_od = 0.0 if use_blank_glass else 0.075
    b_est = float(np.clip(raw_tail - glass_ref_od, -0.02, 0.20))

    est_base = compute_baseline_od(wls_fit, raw_tail, slope_est)
    od_net = np.maximum(od_meas - est_base, 0.0)
    od_max = max(float(np.max(od_net)), 1e-3)

    e_min_data = HC_EV_NM / float(np.max(wls_fit))
    e_max_data = HC_EV_NM / float(np.min(wls_fit))

    active_mask = od_net > (0.06 * od_max)
    if np.any(active_mask):
        wl_act_min = float(np.min(wls_fit[active_mask]))
        wl_act_max = float(np.max(wls_fit[active_mask]))
    else:
        wl_act_min, wl_act_max = float(np.min(wls_fit)), float(np.max(wls_fit))

    e_onset = HC_EV_NM / wl_act_max
    e_low = max(e_min_data + 0.03, e_onset)
    e_high = min(e_max_data + 0.05, (HC_EV_NM / wl_act_min) + 0.05)

    peak_idxs, _ = find_peaks(od_net, prominence=0.02 * od_max, distance=6)
    feature_energies = [HC_EV_NM / wls_fit[i] for i in peak_idxs]

    if len(od_net) >= 15:
        od_smooth = savgol_filter(od_net, window_length=11, polyorder=3)
        neg_d2 = -np.gradient(np.gradient(od_smooth))
        sh_idxs, _ = find_peaks(
            neg_d2, prominence=0.05 * np.max(neg_d2), distance=8
        )
        for idx in sh_idxs:
            e_sh = HC_EV_NM / wls_fit[idx]
            if e_low <= e_sh <= e_high and all(
                abs(e_sh - fe) > 0.06 for fe in feature_energies
            ):
                feature_energies.append(e_sh)

    init_energies = [e for e in feature_energies if e_low <= e <= e_high]
    grid_energies = np.linspace(e_high, e_low, n_osc)
    for ge in grid_energies:
        if len(init_energies) >= n_osc:
            break
        if all(abs(ge - existing) > 0.07 for existing in init_energies):
            init_energies.append(float(ge))

    while len(init_energies) < n_osc:
        init_energies.append(
            float(np.linspace(e_high, e_low, n_osc)[len(init_energies)])
        )

    init_energies = sorted(init_energies[:n_osc], reverse=True)

    k_est_max = max(0.2, (2.303 * od_max * 650.0) / (4.0 * np.pi * d_film))
    amp_scale = float(np.clip(2.0 * 1.9 * k_est_max, 0.5, 5.0))

    p0 = [2.85]
    lb = [2.65]
    ub = [3.15]

    for e0 in init_energies:
        wl_0 = HC_EV_NM / e0
        local_od = float(np.interp(wl_0, wls_fit, od_net))
        rel_strength = np.clip(local_od / od_max, 0.10, 1.0)

        a_init = amp_scale * rel_strength * 0.65
        sig_init = 0.055 if e0 < 2.3 else 0.11

        e_lb = max(e_onset - 0.02, e0 - 0.16)
        e_ub = min(e_max_data + 0.08, e0 + 0.16)
        if e_lb >= e_ub:
            e_lb = max(e_min_data, e0 - 0.05)

        p0.extend([a_init, e0, sig_init])
        lb.extend([0.00, e_lb, 0.022])
        ub.extend([6.50, e_ub, 0.300])

    p0.extend([b_est, slope_est])
    lb.extend([-0.05, -0.10])
    ub.extend([0.25, 0.45])

    return p0, lb, ub, init_energies, e_onset


def fit_single_film(
    wls_fit, wls_export, od_meas, d_film, use_blank_glass, n_osc=12
):
    n_osc_params = 1 + 3 * n_osc
    p0, lb, ub, _, e_onset = build_single_adaptive_oscillators(
        wls_fit, od_meas, d_film, use_blank_glass=use_blank_glass, n_osc=n_osc
    )

    wl_onset = HC_EV_NM / e_onset
    subgap_mask = wls_fit > (wl_onset + 25.0)

    def residuals(params):
        osc_p = params[:n_osc_params]
        b_off, b_slope = params[n_osc_params], params[n_osc_params + 1]
        n_f, k_f = gaussian_kk_nk(wls_fit, osc_p)
        od_sim, _ = simulate_film_on_glass_od(
            wls_fit, n_f, k_f, d_film, baseline_glass=use_blank_glass
        )
        base_od = compute_baseline_od(wls_fit, b_off, b_slope)
        res_od = (od_sim + base_od) - od_meas
        if np.any(subgap_mask):
            return np.concatenate([res_od, 0.25 * k_f[subgap_mask]])
        return res_od

    opt = least_squares(
        residuals, p0, bounds=(lb, ub), max_nfev=1500, ftol=1e-9, xtol=1e-9
    )

    osc_opt = opt.x[:n_osc_params]
    b_off_f = float(opt.x[n_osc_params])
    b_slope_f = float(opt.x[n_osc_params + 1])

    n_exp, k_exp = gaussian_kk_nk(wls_export, osc_opt)
    n_grid, k_grid = gaussian_kk_nk(wls_fit, osc_opt)
    od_raw_sim, T_fit_grid = simulate_film_on_glass_od(
        wls_fit, n_grid, k_grid, d_film, baseline_glass=use_blank_glass
    )
    base_fit_grid = compute_baseline_od(wls_fit, b_off_f, b_slope_f)
    od_fit_grid = od_raw_sim + base_fit_grid
    rms_od = float(np.sqrt(np.mean((od_fit_grid - od_meas) ** 2)))

    return {
        "n_export": n_exp,
        "k_export": k_exp,
        "od_fit_grid": od_fit_grid,
        "od_raw_sim": od_raw_sim,
        "base_fit_grid": base_fit_grid,
        "T_fit_grid": T_fit_grid,
        "b_off": b_off_f,
        "b_slope": b_slope_f,
        "rms": rms_od,
    }


def fit_global_films(
    wls_fit, wls_export, od_meas_list, thicknesses, use_blank_glass, n_osc=12
):
    n_osc_params = 1 + 3 * n_osc
    ref_idx = int(np.argmax(thicknesses))

    p0_ref, lb_ref, ub_ref, init_e, e_onset = build_single_adaptive_oscillators(
        wls_fit,
        od_meas_list[ref_idx],
        thicknesses[ref_idx],
        use_blank_glass=use_blank_glass,
        n_osc=n_osc,
    )

    p0 = list(p0_ref[:n_osc_params])
    lb = list(lb_ref[:n_osc_params])
    ub = list(ub_ref[:n_osc_params])

    for od_m, d_f in zip(od_meas_list, thicknesses):
        p0_i, lb_i, ub_i, _, _ = build_single_adaptive_oscillators(
            wls_fit, od_m, d_f, use_blank_glass=use_blank_glass, n_osc=n_osc
        )
        p0.extend(p0_i[n_osc_params:])
        lb.extend(lb_i[n_osc_params:])
        ub.extend(ub_i[n_osc_params:])

    wl_onset = HC_EV_NM / e_onset
    subgap_mask = wls_fit > (wl_onset + 25.0)

    def global_residuals(params):
        osc_p = params[:n_osc_params]
        base_p = params[n_osc_params:]
        n_f, k_f = gaussian_kk_nk(wls_fit, osc_p)
        res_list = []

        for i, d_f in enumerate(thicknesses):
            b_off = base_p[2 * i]
            b_slope = base_p[2 * i + 1]
            od_sim, _ = simulate_film_on_glass_od(
                wls_fit, n_f, k_f, d_f, baseline_glass=use_blank_glass
            )
            base_od = compute_baseline_od(wls_fit, b_off, b_slope)
            res_list.append((od_sim + base_od) - od_meas_list[i])

        if np.any(subgap_mask):
            res_list.append(0.25 * len(thicknesses) * k_f[subgap_mask])

        return np.concatenate(res_list)

    opt = least_squares(
        global_residuals, p0, bounds=(lb, ub), max_nfev=2500, ftol=1e-9, xtol=1e-9
    )

    osc_opt = opt.x[:n_osc_params]
    base_opt = opt.x[n_osc_params:]

    n_exp, k_exp = gaussian_kk_nk(wls_export, osc_opt)
    n_grid, k_grid = gaussian_kk_nk(wls_fit, osc_opt)

    per_film = []
    for i, d_f in enumerate(thicknesses):
        b_off_f = float(base_opt[2 * i])
        b_slope_f = float(base_opt[2 * i + 1])
        od_raw_sim, T_fit_grid = simulate_film_on_glass_od(
            wls_fit, n_grid, k_grid, d_f, baseline_glass=use_blank_glass
        )
        base_fit_grid = compute_baseline_od(wls_fit, b_off_f, b_slope_f)
        od_fit_grid = od_raw_sim + base_fit_grid
        rms_od = float(np.sqrt(np.mean((od_fit_grid - od_meas_list[i]) ** 2)))
        per_film.append({
            "od_fit_grid": od_fit_grid,
            "od_raw_sim": od_raw_sim,
            "base_fit_grid": base_fit_grid,
            "T_fit_grid": T_fit_grid,
            "b_off": b_off_f,
            "b_slope": b_slope_f,
            "rms": rms_od,
        })

    return n_exp, k_exp, per_film, init_e, e_onset
st.title("☀️ Multi-Thickness Gaussian Kramers–Kronig + TMM Optical Fitter")
st.markdown(
    "Upload a multi-thickness UV-Vis `.xlsx` file (Row 1 = Thicknesses in nm, "
    "Row 2 = Sample Names, Row 5+ = Wavelength & Spectra) to extract both **Global** "
    "and **Individual** $n(\\lambda)$ and $k(\\lambda)$ optical constants."
)

with st.sidebar:
    st.header("1. Upload Data")
    uploaded_file = st.file_uploader(
        "Upload Multi-Thickness Excel (.xlsx)", type=["xlsx", "xls"]
    )

    sheet_choice = 0
    if uploaded_file is not None:
        xl_preview = pd.ExcelFile(uploaded_file, engine="openpyxl")
        if len(xl_preview.sheet_names) > 1:
            sheet_choice = st.selectbox("Select Excel Sheet", xl_preview.sheet_names)

    st.header("2. Measurement Settings")
    dtype_label = st.radio(
        "Input Data Format",
        ["Absorbance (OD)", "Transmittance (%)", "Transmittance (0–1)"],
        index=0,
    )
    use_blank_glass = st.checkbox(
        "Baselined with blank glass slide?", value=False
    )

    st.header("3. Fitting Parameters")
    wl_range = st.slider(
        "Wavelength Fit Range (nm)",
        min_value=300,
        max_value=1200,
        value=(360, 1150),
        step=5,
        help="Start at 360 nm for standard soda-lime glass to avoid UV glass absorption.",
    )
    n_osc = st.slider("Number of Gaussian Oscillators", min_value=6, max_value=18, value=12)

if uploaded_file is None:
    st.info("👈 Upload your multi-thickness `.xlsx` file in the sidebar to begin.")
    st.stop()

wls_raw, vals_matrix, thicknesses, sample_names = load_multi_thickness_excel(
    uploaded_file, sheet_name=sheet_choice
)

# Let user select which samples to include in the Global Fit
selected_samples = st.multiselect(
    "Samples detected (uncheck any outliers before fitting):",
    options=sample_names,
    default=sample_names,
)

if not selected_samples:
    st.warning("Please select at least one sample to run the fit.")
    st.stop()

sel_indices = [sample_names.index(s) for s in selected_samples]
thicknesses = thicknesses[sel_indices]
sample_names = [sample_names[i] for i in sel_indices]
vals_matrix = vals_matrix[:, sel_indices]

summary_df = pd.DataFrame({
    "Sample": sample_names,
    "Thickness (nm)": thicknesses,
})
st.dataframe(summary_df.T, use_container_width=True)

if st.button("🚀 Run Global & Individual Fits", type="primary"):
    if dtype_label == "Transmittance (%)":
        od_matrix = -np.log10(np.clip(vals_matrix / 100.0, 1e-6, 1.0))
    elif dtype_label == "Transmittance (0–1)":
        od_matrix = -np.log10(np.clip(vals_matrix, 1e-6, 1.0))
    else:
        od_matrix = vals_matrix

    wl_min = max(float(wl_range[0]), float(np.min(wls_raw)))
    wl_max = min(float(wl_range[1]), float(np.max(wls_raw)))
    wls_fit = np.arange(wl_min, wl_max + 1e-6, 2.0)
    wls_export = np.arange(wl_min, wl_max + 1.0, 2.0)

    od_meas_list = [
        np.interp(wls_fit, wls_raw, od_matrix[:, i])
        for i in range(len(thicknesses))
    ]

    with st.spinner("Running Global Multi-Thickness KK + TMM Optimization..."):
        n_glob, k_glob, glob_per_film, init_e, e_onset = fit_global_films(
            wls_fit,
            wls_export,
            od_meas_list,
            thicknesses,
            use_blank_glass=use_blank_glass,
            n_osc=n_osc,
        )

    indiv_results = []
    progress_bar = st.progress(0, text="Running Individual Film Fits...")
    for i, (s_name, d_f, od_m) in enumerate(
        zip(sample_names, thicknesses, od_meas_list)
    ):
        res_ind = fit_single_film(
            wls_fit,
            wls_export,
            od_m,
            d_f,
            use_blank_glass=use_blank_glass,
            n_osc=n_osc,
        )
        indiv_results.append(res_ind)
        progress_bar.progress(
            (i + 1) / len(thicknesses),
            text=f"Fitted {s_name} ({d_f} nm) [{i + 1}/{len(thicknesses)}]",
        )
    progress_bar.empty()

    # Summary Metrics Table
    metrics_rows = []
    for s_name, d_f, res_g, res_ind in zip(
        sample_names, thicknesses, glob_per_film, indiv_results
    ):
        metrics_rows.append({
            "Sample": s_name,
            "Thickness (nm)": d_f,
            "Global RMS Error": round(res_g["rms"], 5),
            "Indiv RMS Error": round(res_ind["rms"], 5),
            "Indiv n(1000nm)": round(
                float(np.interp(1000.0, wls_export, res_ind["n_export"])), 3
            ),
            "Global Offset (OD)": round(res_g["b_off"], 4),
            "Global Tilt (OD/um)": round(res_g["b_slope"], 4),
        })

    st.subheader("📊 Fit Quality & Optical Summary")
    st.caption(
        f"**Global Shared n(1000 nm):** {np.interp(1000.0, wls_export, n_glob):.3f} | "
        f"**Detected Absorption Edge:** ~{HC_EV_NM / e_onset:.0f} nm"
    )
    st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True)

    # 3-Panel Matplotlib Diagnostic Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.2), dpi=140)
    cmap = plt.get_cmap("viridis", len(thicknesses))

    for i, (s_name, d_f, od_m, res_g) in enumerate(
        zip(sample_names, thicknesses, od_meas_list, glob_per_film)
    ):
        c = cmap(i)
        ax1.plot(
            wls_fit, od_m, color=c, lw=2.0, alpha=0.85, label=f"{s_name} ({d_f}nm)"
        )
        ax1.plot(
            wls_fit,
            res_g["od_fit_grid"],
            color=c,
            ls="--",
            lw=1.5,
            label=f"{s_name} Glob (RMS={res_g['rms']:.4f})",
        )
    ax1.set_title("UV-Vis OD: Measured vs. Global Fit")
    ax1.set_xlabel("Wavelength (nm)")
    ax1.set_ylabel("Optical Density (OD)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, ncol=2)

    for i, (s_name, d_f, res_ind) in enumerate(
        zip(sample_names, thicknesses, indiv_results)
    ):
        c = cmap(i)
        ax2.plot(
            wls_export,
            res_ind["n_export"],
            color=c,
            lw=1.5,
            alpha=0.8,
            label=f"{s_name} ({d_f}nm)",
        )
    ax2.plot(
        wls_export,
        n_glob,
        color="black",
        lw=2.5,
        ls="--",
        label="Global Shared n(λ)",
    )
    ax2.set_title("Refractive Index n(λ): Individual vs. Global")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("Refractive Index n")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    for i, (s_name, d_f, res_ind) in enumerate(
        zip(sample_names, thicknesses, indiv_results)
    ):
        c = cmap(i)
        ax3.plot(
            wls_export,
            res_ind["k_export"],
            color=c,
            lw=1.5,
            alpha=0.8,
            label=f"{s_name} ({d_f}nm)",
        )
    ax3.plot(
        wls_export,
        k_glob,
        color="black",
        lw=2.5,
        ls="--",
        label="Global Shared k(λ)",
    )
    ax3.set_title("Extinction Coefficient k(λ): Individual vs. Global")
    ax3.set_xlabel("Wavelength (nm)")
    ax3.set_ylabel("Extinction Coefficient k")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    st.pyplot(fig)

    # Build Excel Workbook in Memory for Browser Download
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        pd.DataFrame({
            "wavelength": wls_export,
            "n": n_glob,
            "k": k_glob,
        }).to_excel(writer, sheet_name="Global_nk", index=False)

        comp_dict = {
            "wavelength": wls_export,
            "n_Global": n_glob,
            "k_Global": k_glob,
        }
        for s_name, d_f, res_ind in zip(sample_names, thicknesses, indiv_results):
            tag = f"{s_name}_{d_f:.1f}nm"
            comp_dict[f"n_{tag}"] = res_ind["n_export"]
            comp_dict[f"k_{tag}"] = res_ind["k_export"]
        pd.DataFrame(comp_dict).to_excel(
            writer, sheet_name="nk_Comparison", index=False
        )

        for s_name, d_f, od_m, res_g, res_ind in zip(
            sample_names, thicknesses, od_meas_list, glob_per_film, indiv_results
        ):
            safe_sheet = f"Fit_{s_name}_{d_f:.1f}nm"[:31]
            pd.DataFrame({
                "wavelength": wls_fit,
                "Measured_OD": od_m,
                "Global_Fitted_OD": res_g["od_fit_grid"],
                "Indiv_Fitted_OD": res_ind["od_fit_grid"],
                "Global_PureFilm_OD": res_g["od_raw_sim"],
                "Indiv_PureFilm_OD": res_ind["od_raw_sim"],
                "Global_Baseline_OD": res_g["base_fit_grid"],
                "Indiv_Baseline_OD": res_ind["base_fit_grid"],
            }).to_excel(writer, sheet_name=safe_sheet, index=False)

    base_name = os.path.splitext(uploaded_file.name)[0]
    st.download_button(
        label="📥 Download Global & Individual n, k Excel (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"{base_name}_GlobalAndIndividual_nk.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
