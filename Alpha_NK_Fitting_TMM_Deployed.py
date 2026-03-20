import os
import re
import json
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.interpolate import interp1d
from scipy.optimize import least_squares


# ===============================
# Helper functions
# ===============================
def compute_TR_TMF(lam_nm, n_film, k_film, d_film_nm, interp_n_sub, interp_k_sub, n_air=1.0):
    T_list, R_list = [], []
    for lam, n, k in zip(lam_nm, n_film, k_film):
        n_complex = n + 1j * k
        n_sub = interp_n_sub(lam) + 1j * interp_k_sub(lam)

        r01 = (n_air - n_complex) / (n_air + n_complex)
        t01 = 2 * n_air / (n_air + n_complex)

        r12 = (n_complex - n_sub) / (n_complex + n_sub)
        t12 = 2 * n_complex / (n_complex + n_sub)

        delta = 2 * np.pi * n_complex * d_film_nm / lam

        M_film = np.array([
            [np.exp(-1j * delta), 0],
            [0, np.exp(1j * delta)]
        ])
        I01 = (1 / t01) * np.array([[1, r01], [r01, 1]])
        I12 = (1 / t12) * np.array([[1, r12], [r12, 1]])

        M = I01 @ M_film @ I12
        t_total = 1 / M[0, 0]
        r_total = M[1, 0] / M[0, 0]

        T = np.abs(t_total) ** 2 * (np.real(n_sub) / n_air)
        R = np.abs(r_total) ** 2

        T_list.append(T)
        R_list.append(R)

    return np.array(T_list), np.array(R_list)


def alpha_bandtail(E, Eg, alpha0, Eu):
    alpha = np.where(
        E < Eg + Eu / 2,
        alpha0 * np.sqrt(Eu / (2 * np.exp(1))) * np.exp((E - Eg) / Eu),
        alpha0 * np.sqrt(np.maximum(E - Eg, 0))
    )
    return alpha


def calc_r2(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if np.isclose(ss_tot, 0):
        return np.nan

    return 1 - ss_res / ss_tot


def reset_fit_messages():
    st.session_state["reflection_fit_msg"] = ""
    st.session_state["transmission_fit_msg"] = ""
    st.session_state["reflection_r2"] = None
    st.session_state["transmission_r2"] = None
    st.session_state["keep_result_msg"] = ""


def parse_filename_metadata(filename):
    """
    Expected:
      sample_<sample_id>_xpos_<xpos>_transmission.csv
      sample_<sample_id>_xpos_<xpos>_reflection.csv
    """
    pattern = (
        r"^sample_(?P<sample_id>.+?)_xpos_(?P<xpos>[-+]?\d*\.?\d+)"
        r"_(?P<kind>transmission|reflection)\.(?P<ext>csv|txt)$"
    )
    m = re.match(pattern, filename, flags=re.IGNORECASE)
    if not m:
        return None

    out = m.groupdict()
    out["xpos"] = float(out["xpos"])
    out["kind"] = out["kind"].lower()
    return out


def pairing_key_from_filename(filename):
    meta = parse_filename_metadata(filename)
    if meta is None:
        return None
    return f"sample_{meta['sample_id']}_xpos_{meta['xpos']}"


def parse_uploaded_pairs(uploaded_files):
    trans_dict = {}
    refl_dict = {}

    for uf in uploaded_files:
        meta = parse_filename_metadata(uf.name)
        if meta is None:
            continue

        key = pairing_key_from_filename(uf.name)
        if meta["kind"] == "transmission":
            trans_dict[key] = uf
        elif meta["kind"] == "reflection":
            refl_dict[key] = uf

    common_keys = sorted(set(trans_dict.keys()) & set(refl_dict.keys()))
    return {
        key: {
            "trans_file": trans_dict[key],
            "refl_file": refl_dict[key]
        }
        for key in common_keys
    }


def parse_local_pairs(filepaths):
    trans_dict = {}
    refl_dict = {}

    for path in filepaths:
        fname = os.path.basename(path)
        meta = parse_filename_metadata(fname)
        if meta is None:
            continue

        key = pairing_key_from_filename(fname)
        if meta["kind"] == "transmission":
            trans_dict[key] = path
        elif meta["kind"] == "reflection":
            refl_dict[key] = path

    common_keys = sorted(set(trans_dict.keys()) & set(refl_dict.keys()))
    return {
        key: {
            "trans_file": trans_dict[key],
            "refl_file": refl_dict[key]
        }
        for key in common_keys
    }


def read_two_column_file(uploaded_file):
    """
    First column -> wavelength
    Second column -> signal
    Header names are ignored.
    """
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"File {uploaded_file.name} must have at least 2 columns.")

    col1 = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    col2 = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    mask = np.isfinite(col1) & np.isfinite(col2)
    wavelength = col1[mask].to_numpy()
    signal = col2[mask].to_numpy()

    if len(wavelength) == 0:
        raise ValueError(f"No valid numeric data found in the first two columns of {uploaded_file.name}.")

    return wavelength, signal


def read_two_column_from_path(filepath):
    df = pd.read_csv(filepath, sep=None, engine="python")

    if df.shape[1] < 2:
        raise ValueError(f"File {filepath} must have at least 2 columns.")

    col1 = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    col2 = pd.to_numeric(df.iloc[:, 1], errors="coerce")

    mask = np.isfinite(col1) & np.isfinite(col2)
    wavelength = col1[mask].to_numpy()
    signal = col2[mask].to_numpy()

    if len(wavelength) == 0:
        raise ValueError(f"No valid numeric data found in the first two columns of {filepath}.")

    return wavelength, signal


def load_sample_from_pair_generic(trans_file, refl_file):
    if isinstance(trans_file, str):
        lam_trans, trans = read_two_column_from_path(trans_file)
    else:
        lam_trans, trans = read_two_column_file(trans_file)

    if isinstance(refl_file, str):
        lam_refl, refl = read_two_column_from_path(refl_file)
    else:
        lam_refl, refl = read_two_column_file(refl_file)

    if len(lam_trans) == len(lam_refl) and np.allclose(lam_trans, lam_refl, atol=1e-9):
        lam = lam_trans
    else:
        refl_interp = interp1d(
            lam_refl,
            refl,
            bounds_error=False,
            fill_value=np.nan
        )
        lam = lam_trans
        refl = refl_interp(lam)

    mask = (lam >= 450) & (lam <= 1010) & np.isfinite(trans) & np.isfinite(refl)

    return {
        "lamda": lam[mask],
        "trans": trans[mask],
        "refl": refl[mask]
    }


def load_default_measurement_files(data_dir):
    if not os.path.isdir(data_dir):
        return []

    files = []
    for fname in sorted(os.listdir(data_dir)):
        if fname.lower().endswith((".csv", ".txt")):
            files.append(os.path.join(data_dir, fname))
    return files


def make_summary_df_from_kept_results(kept_results):
    rows = []
    for entry in kept_results:
        meta = entry.get("metadata", {})
        rows.append({
            "sample_name": meta.get("sample_name"),
            "sample_id": meta.get("sample_id"),
            "x_pos": meta.get("x_pos"),
            "d_film_nm": meta.get("d_film_nm"),
            "Eg": meta.get("Eg"),
            "Eu": meta.get("Eu"),
            "alpha0": meta.get("alpha0"),
            "n_inf": meta.get("n_inf"),
            "reflection_r2": meta.get("reflection_r2"),
            "transmission_r2": meta.get("transmission_r2"),
            "input_transmission_file": meta.get("input_transmission_file"),
            "input_reflection_file": meta.get("input_reflection_file"),
            "timestamp": meta.get("timestamp"),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    numeric_cols = [
        "x_pos", "d_film_nm", "Eg", "Eu", "alpha0", "n_inf",
        "reflection_r2", "transmission_r2"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "x_pos" in df.columns:
        df = df.sort_values("x_pos", na_position="last").reset_index(drop=True)

    return df


def make_current_result_dict(
    selected_suffix,
    trans_filename,
    refl_filename,
    substrate_label,
    lam_nm,
    E_eV,
    T_exp,
    R_exp,
    T_final,
    R_final,
    alpha_opt,
    k_opt,
    n_final,
    trans_offset,
    refl_offset,
    trans_factor,
    refl_factor,
):
    sample_id = None
    x_pos = None

    meta_from_name = parse_filename_metadata(os.path.basename(trans_filename))
    if meta_from_name is not None:
        sample_id = meta_from_name["sample_id"]
        x_pos = meta_from_name["xpos"]

    metadata = {
        "sample_name": selected_suffix,
        "sample_id": sample_id,
        "x_pos": x_pos,
        "input_transmission_file": os.path.basename(trans_filename),
        "input_reflection_file": os.path.basename(refl_filename),
        "substrate_file": substrate_label,
        "model": "alpha0*(E-Eg)**0.5 with band tail",
        "Eg": float(st.session_state["Eg"]),
        "Eu": float(st.session_state["Eu"]),
        "alpha0": float(st.session_state["alpha0"]),
        "n_inf": float(st.session_state["n_inf"]),
        "d_film_nm": float(st.session_state["d_film_nm"]),
        "timestamp": datetime.now().isoformat(),
        "Trans_offset": float(trans_offset),
        "Refl_offset": float(refl_offset),
        "Trans_factor": float(trans_factor),
        "Refl_factor": float(refl_factor),
        "reflection_r2": None if st.session_state["reflection_r2"] is None else float(st.session_state["reflection_r2"]),
        "transmission_r2": None if st.session_state["transmission_r2"] is None else float(st.session_state["transmission_r2"]),
    }

    spectra = {
        "wavelength_nm": lam_nm.tolist(),
        "energy_eV": E_eV.tolist(),
        "alpha_cm-1": alpha_opt.tolist(),
        "k_fit": k_opt.tolist(),
        "n_final": n_final.tolist(),
        "T_final": T_final.tolist(),
        "R_final": R_final.tolist(),
        "T_exp": T_exp.tolist(),
        "R_exp": R_exp.tolist(),
    }

    return {"metadata": metadata, "spectra": spectra}


# ===============================
# App start
# ===============================
st.title("n, k, α extraction from TMM fitting of UV-Vis")

with st.expander("Help"):
    st.markdown("""
# Help / User Guide

## General description

This app is used to extract optical and thickness-related parameters from UV-Vis transmission and reflection measurements of thin films.

The measured transmission and reflection spectra are fitted using a **transfer-matrix approach** for a thin film on a substrate. The optical model assumes:

- a constant high-frequency refractive index **n_inf**
- a film thickness **d**
- an absorption coefficient **α(E)** consisting of:
  - a **direct band gap contribution**
  - and an **exponential band-tail contribution** described by **Eu**

The fitted transmission and reflection are then used to derive:

- **film thickness**
- **n_inf**
- **band gap Eg**
- **band-tail slope Eu**
- **absorption prefactor alpha0**
- derived quantities such as **n**, **k**, and **α**

---

## 1. Loading UV-Vis files

Upload transmission and reflection files using the file uploader.

### Required data format

Each file should contain at least two columns:

- **1st column:** wavelength in **nm**
- **2nd column:** signal

For transmission files:
- column 2 = **transmission**
- values should be in the range **0 to 1**

For reflection files:
- column 2 = **reflection**
- values should also be in the range **0 to 1**

The app ignores the column names and simply uses:

- **column 1 → wavelength**
- **column 2 → signal**

So the header names do **not** need to match any specific format.

### Filename convention

The transmission and reflection files are paired based on the filename.

Use filenames of the form:

sample_<sample_id>_xpos_<xpos>_transmission.csv  
sample_<sample_id>_xpos_<xpos>_reflection.csv

Example:

sample_3925-20_xpos_23.0_transmission.csv  
sample_3925-20_xpos_23.0_reflection.csv

This allows the app to identify automatically:

- **sample_id** → for example `3925-20`
- **x_pos** → for example `23.0`
- measurement type → `transmission` or `reflection`

---

## 2. Reflection fit

The first fitting step should usually be the **reflection fit**.

In this step, the app fits the reflection spectrum to estimate:

- **film thickness d**
- **n_inf**

You can choose whether:

- both **thickness** and **n_inf** are fitted
- only one of them is fitted
- the other parameter is kept constant

### Recommended strategy

A good practical approach is:

- first analyze one or a few representative samples
- get an idea of a reasonable value for **n_inf**
- if all samples correspond to the same material, keep **n_inf** fixed for the remaining samples
- then only fit the thickness for the other samples

This usually makes the fitting more stable and the comparison between samples more meaningful.

---

## 3. Transmission fit

After the reflection fit, run the **transmission fit**.

This fit determines the absorption-related parameters:

- **Eg**
- **Eu**
- **alpha0**

The recommended order is:

1. **Fit Reflection**
2. **Fit Transmission**

After both fits, inspect:

- the preview and result plots
- the agreement between measured and simulated curves
- the fitted parameter values

If you are satisfied with the result, press:

Keep fitting result

This stores the current sample result in the in-memory summary table.

### Saving the full result

If you want to export the complete fit result of the current sample, including:

- fit metadata
- fitted spectra
- **n**
- **k**
- **α**
- simulated **T** and **R**

press:

Download complete fitting results

---

## 4. Summary table and plots

All kept fitting results are collected in the summary section at the top of the app.

This table shows the fitted values for different samples, including for example:

- **sample_id**
- **x_pos**
- **d_film_nm**
- **Eg**
- **Eu**
- **alpha0**

### Plotting results vs position

The app can also visualize the fitted values as a function of position:

- **band gap Eg vs x_pos**
- **thickness d vs x_pos**
- a combined plot with both quantities

This is useful for evaluating gradients or inhomogeneities across a sample library.

### Downloading the summary table

The summary table of all kept fitting results can be exported using:

Download table

This is useful if you want to perform further analysis in Excel, Python, or another plotting tool.

---

## Recommended workflow

A typical workflow is:

1. Upload transmission and reflection files  
2. Select a sample  
3. Fit the reflection spectrum first  
4. Fit the transmission spectrum second  
5. Check whether the result is physically reasonable  
6. Press **Keep fitting result**  
7. Repeat for the next sample  
8. Inspect the summary table and the position-dependent plots  
9. Export the summary table or complete fit results if needed  

---

## Notes

- Transmission and reflection data should ideally already be scaled to the range **0 to 1**
- The app allows applying correction factors and offsets if needed
- Reflection and transmission are fitted within a transfer-matrix framework for a thin film on a substrate
- The absorption model assumes a **direct-gap-like absorption edge** with an additional **band-tail contribution** parameterized by **Eu**

Additional controls:

- **Clear filenames** → removes all uploaded files from the current session  
- **clear_table** → clears all stored fitting results  

---

## Short version

- upload paired transmission / reflection files  
- first column = wavelength in nm  
- second column = signal  
- filename must follow the expected format  
- fit reflection first  
- fit transmission second  
- keep accepted results  
- compare samples in the summary table and position plots  
- download summary table or complete fit results when needed  
""")

# ===============================
# Session state initialization
# ===============================
default_state = {
    "n_inf": 2.0,
    "d_film_nm": 300.0,
    "Eg": 1.8,
    "Eu": 0.05,
    "alpha0": 1e5,
    "reflection_fit_msg": "",
    "transmission_fit_msg": "",
    "reflection_r2": None,
    "transmission_r2": None,
    "last_selected_suffix": None,
    "keep_result_msg": "",
    "kept_results": [],
    "current_result_dict": None,
    "fit_ninf": True,
    "fit_dicke": True,
    "uploader_key": 0,
}

for key, value in default_state.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ===============================
# Sidebar: substrate + uploads
# ===============================
default_substrate_path = "./substrate/quartz.csv"
default_data_dir = "./data"

with st.sidebar:
    st.markdown("### Input files")

    st.markdown("**Substrate dispersion data (CSV or TXT)**")
    substrate_source_placeholder = st.empty()
    substrate_upload = st.file_uploader(
        "Upload substrate file",
        type=["csv", "txt"],
        accept_multiple_files=False,
        key="substrate_uploader",
        label_visibility="collapsed",
    )

    st.markdown("**Upload transmission/reflection files**")
    measurement_source_placeholder = st.empty()
    uploaded_measurement_files = st.file_uploader(
        "Upload transmission/reflection files",
        type=["csv", "txt"],
        accept_multiple_files=True,
        key=f"measurement_uploader_{st.session_state['uploader_key']}",
        label_visibility="collapsed",
    )

    if st.button("Clear filenames", use_container_width=True):
        st.session_state["uploader_key"] += 1
        st.session_state["last_selected_suffix"] = None
        st.session_state["current_result_dict"] = None
        reset_fit_messages()
        st.rerun()

    with st.expander("Optional corrections"):
        trans_offset = st.slider("Transmission offset", -0.2, 0.2, 0.0, step=0.005)
        refl_offset = st.slider("Reflection offset", -0.2, 0.2, 0.0, step=0.005)
        trans_factor = st.slider("Transmission factor", 0.5, 1.5, 1.0, step=0.01)
        refl_factor = st.slider("Reflection factor", 0.5, 1.5, 1.0, step=0.01)

    st.markdown("### Stored fits")
    show_kept_results = st.checkbox("Show stored fitting results", value=True)

# ===============================
# Load substrate data
# ===============================
substrate_label = default_substrate_path
substrate_status = ""

if substrate_upload is not None:
    try:
        substrate_upload.seek(0)
        df_sub = pd.read_csv(substrate_upload, sep=None, engine="python")
        df_sub.columns = [col.strip().lower() for col in df_sub.columns]

        interp_n_sub = interp1d(
            df_sub["wavelength_nm"], df_sub["n"],
            bounds_error=False, fill_value="extrapolate"
        )
        interp_k_sub = interp1d(
            df_sub["wavelength_nm"], df_sub["k"],
            bounds_error=False, fill_value="extrapolate"
        )

        substrate_label = substrate_upload.name
        substrate_status = f"Current substrate source: uploaded file ({substrate_label})"

    except Exception as e:
        st.warning(f"Error loading uploaded substrate file: {e}")
        interp_n_sub = lambda x: 1.46
        interp_k_sub = lambda x: 0.0
        substrate_label = "fallback_default"
        substrate_status = "Current substrate source: fallback constants (n = 1.46, k = 0.0)"

else:
    if os.path.exists(default_substrate_path):
        try:
            df_sub = pd.read_csv(default_substrate_path, sep=None, engine="python")
            df_sub.columns = [col.strip().lower() for col in df_sub.columns]

            interp_n_sub = interp1d(
                df_sub["wavelength_nm"], df_sub["n"],
                bounds_error=False, fill_value="extrapolate"
            )
            interp_k_sub = interp1d(
                df_sub["wavelength_nm"], df_sub["k"],
                bounds_error=False, fill_value="extrapolate"
            )

            substrate_status = f"Current substrate source: default file ({default_substrate_path})"

        except Exception as e:
            st.warning(f"Error loading default substrate file {default_substrate_path}: {e}")
            interp_n_sub = lambda x: 1.46
            interp_k_sub = lambda x: 0.0
            substrate_label = "fallback_default"
            substrate_status = "Current substrate source: fallback constants (n = 1.46, k = 0.0)"
    else:
        st.warning(f"Default substrate file not found: {default_substrate_path}")
        interp_n_sub = lambda x: 1.46
        interp_k_sub = lambda x: 0.0
        substrate_label = "fallback_default"
        substrate_status = "Current substrate source: fallback constants (n = 1.46, k = 0.0)"

substrate_source_placeholder.caption(substrate_status)

# ===============================
# Load transmission/reflection pairs
# ===============================
pairs = {}
measurement_status = ""

if uploaded_measurement_files:
    pairs = parse_uploaded_pairs(uploaded_measurement_files)
    measurement_status = f"Current measurement source: uploaded files ({len(pairs)} paired samples)"
else:
    default_measurement_files = load_default_measurement_files(default_data_dir)
    pairs = parse_local_pairs(default_measurement_files)
    if pairs:
        measurement_status = f"Current measurement source: default folder ({default_data_dir}, {len(pairs)} paired samples)"
    else:
        measurement_status = f"Current measurement source: no valid pairs found in {default_data_dir}"

measurement_source_placeholder.caption(measurement_status)

# ===============================
# Overview of in-memory results
# ===============================
if show_kept_results:
    st.write("### Fitting results")
    df_kept = make_summary_df_from_kept_results(st.session_state["kept_results"])

    col_table1, col_table2 = st.columns([2, 1])
    with col_table2:
        if st.button("clear_table", use_container_width=True):
            st.session_state["kept_results"] = []
            st.rerun()

    if df_kept.empty:
        st.info("No fitting results stored yet.")
    else:
        display_cols = ["sample_id", "x_pos", "d_film_nm", "Eg", "Eu", "alpha0"]
        existing_cols = [c for c in display_cols if c in df_kept.columns]
        st.dataframe(df_kept[existing_cols], use_container_width=True)

        with st.expander("Show extended table"):
            st.dataframe(df_kept, use_container_width=True)

        csv_bytes = df_kept.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download table",
            data=csv_bytes,
            file_name="fit_summary_table.csv",
            mime="text/csv"
        )

        st.write("#### Optional evaluation versus x_pos")
        col_p1, col_p2, col_p3 = st.columns(3)

        with col_p1:
            plot_eg_x = st.checkbox("Plot Eg(x_pos)", value=False)
        with col_p2:
            plot_d_x = st.checkbox("Plot d_film_nm(x_pos)", value=False)
        with col_p3:
            plot_combined = st.checkbox("Combined plot Eg + d(x_pos)", value=True)

        df_plot = df_kept.copy()
        for col in ["x_pos", "Eg", "d_film_nm"]:
            if col in df_plot.columns:
                df_plot[col] = pd.to_numeric(df_plot[col], errors="coerce")

        if plot_eg_x:
            df_eg = df_plot.dropna(subset=["x_pos", "Eg"]).sort_values("x_pos")
            if df_eg.empty:
                st.info("No valid values available for Eg(x_pos).")
            else:
                fig_eg, ax_eg = plt.subplots(figsize=(6, 4))
                ax_eg.plot(df_eg["x_pos"], df_eg["Eg"], marker="o")
                ax_eg.set_xlabel("x_pos")
                ax_eg.set_ylabel("Eg (eV)")
                ax_eg.set_title("Eg(x_pos)")
                ax_eg.grid(True)
                st.pyplot(fig_eg)

        if plot_d_x:
            df_d = df_plot.dropna(subset=["x_pos", "d_film_nm"]).sort_values("x_pos")
            if df_d.empty:
                st.info("No valid values available for d_film_nm(x_pos).")
            else:
                fig_d, ax_d = plt.subplots(figsize=(6, 4))
                ax_d.plot(df_d["x_pos"], df_d["d_film_nm"], marker="o")
                ax_d.set_xlabel("x_pos")
                ax_d.set_ylabel("d_film_nm (nm)")
                ax_d.set_title("d_film_nm(x_pos)")
                ax_d.grid(True)
                st.pyplot(fig_d)

        if plot_combined:
            df_comb = df_plot.dropna(subset=["x_pos"]).sort_values("x_pos")
            df_eg = df_comb.dropna(subset=["Eg"])
            df_d = df_comb.dropna(subset=["d_film_nm"])

            if df_eg.empty and df_d.empty:
                st.info("No valid values available for the combined plot.")
            else:
                fig_comb, ax1 = plt.subplots(figsize=(7, 4))
                ax2 = ax1.twinx()

                if not df_eg.empty:
                    ax1.plot(df_eg["x_pos"], df_eg["Eg"], marker="o", label="Eg")
                    ax1.set_ylabel("Eg (eV)")

                if not df_d.empty:
                    ax2.plot(df_d["x_pos"], df_d["d_film_nm"], marker="s", linestyle="--", label="d_film_nm")
                    ax2.set_ylabel("d_film_nm (nm)")

                ax1.set_xlabel("x_pos")
                ax1.set_title("Eg(x_pos) and d_film_nm(x_pos)")
                ax1.grid(True)

                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
                st.pyplot(fig_comb)

        all_results_json = json.dumps(st.session_state["kept_results"], indent=2)
        st.download_button(
            "⬇️ Download complete fitting results",
            data=all_results_json,
            file_name="complete_fitting_results.json",
            mime="application/json"
        )

# ===============================
# Sample selection
# ===============================
if not pairs:
    st.info("Please upload transmission and reflection files, or place default files in ./data.")
else:
    selected_suffix = st.sidebar.selectbox("Select file", sorted(pairs.keys()))

    if st.session_state["last_selected_suffix"] != selected_suffix:
        reset_fit_messages()
        st.session_state["current_result_dict"] = None
        st.session_state["last_selected_suffix"] = selected_suffix

    trans_file = pairs[selected_suffix]["trans_file"]
    refl_file = pairs[selected_suffix]["refl_file"]

    try:
        data = load_sample_from_pair_generic(trans_file, refl_file)
    except Exception as e:
        st.error(f"Error loading the selected sample pair: {e}")
        st.stop()

    lam_nm = data["lamda"]
    T_exp = data["trans"] * trans_factor + trans_offset
    R_exp = data["refl"] * refl_factor + refl_offset
    E_eV = 1240.0 / lam_nm

    # ===============================
    # Sidebar parameters
    # ===============================
    st.sidebar.markdown("### Material parameters")

    ninf_col1, ninf_col2 = st.sidebar.columns([3, 1])
    with ninf_col1:
        st.session_state["n_inf"] = st.number_input(
            "n_inf",
            min_value=1.0,
            max_value=9.0,
            value=float(st.session_state["n_inf"]),
            step=0.01,
            key="n_inf_input"
        )
    with ninf_col2:
        st.session_state["fit_ninf"] = st.checkbox(
            "fit",
            value=bool(st.session_state["fit_ninf"]),
            key="fit_ninf_checkbox"
        )

    d_col1, d_col2 = st.sidebar.columns([3, 1])
    with d_col1:
        st.session_state["d_film_nm"] = st.number_input(
            "Thickness (nm)",
            min_value=10.0,
            max_value=5000.0,
            value=float(st.session_state["d_film_nm"]),
            step=1.0,
            key="d_film_nm_input"
        )
    with d_col2:
        st.session_state["fit_dicke"] = st.checkbox(
            "fit",
            value=bool(st.session_state["fit_dicke"]),
            key="fit_dicke_checkbox"
        )

    st.session_state["Eg"] = st.sidebar.number_input(
        "Eg (eV)",
        min_value=0.5,
        max_value=3.0,
        value=float(st.session_state["Eg"]),
        step=0.01
    )
    st.session_state["Eu"] = st.sidebar.number_input(
        "Eu (eV)",
        min_value=0.01,
        max_value=0.3,
        value=float(st.session_state["Eu"]),
        step=0.001
    )
    st.session_state["alpha0"] = st.sidebar.number_input(
        "alpha0 (1/cm)",
        min_value=1e4,
        max_value=1e6,
        value=float(st.session_state["alpha0"]),
        step=1e4
    )

    n_inf = st.session_state["n_inf"]
    d_film_nm = st.session_state["d_film_nm"]
    Eg = st.session_state["Eg"]
    Eu = st.session_state["Eu"]
    alpha0 = st.session_state["alpha0"]
    fit_ninf = st.session_state["fit_ninf"]
    fit_dicke = st.session_state["fit_dicke"]

    # ===============================
    # Preview simulation
    # ===============================
    alpha_preview = alpha_bandtail(E_eV, Eg, alpha0, Eu)
    k_preview = alpha_preview * lam_nm / (4 * np.pi * 1e7)
    n_preview = np.full_like(lam_nm, n_inf)
    T_sim, R_sim = compute_TR_TMF(
        lam_nm, n_preview, k_preview, d_film_nm, interp_n_sub, interp_k_sub
    )

    st.write("### Preview: data vs simulation")
    fig_prev, ax_prev = plt.subplots(figsize=(6, 4))
    ax_prev.plot(lam_nm, T_exp, "b--", label="T exp")
    ax_prev.plot(lam_nm, R_exp, "r--", label="R exp")
    ax_prev.plot(lam_nm, T_sim, "b-", label="T sim")
    ax_prev.plot(lam_nm, R_sim, "r-", label="R sim")
    ax_prev.set_ylim(0, 1)
    ax_prev.set_xlabel("Wavelength (nm)")
    ax_prev.set_ylabel("Intensity")
    ax_prev.legend()
    ax_prev.grid()
    st.pyplot(fig_prev)

    # ===============================
    # Fit buttons
    # ===============================
    col_fit1, col_fit2 = st.columns(2)

    with col_fit1:
        if st.button("🔧 Fit Reflection", use_container_width=True):
            if not fit_ninf and not fit_dicke:
                st.warning("Please select at least one parameter for the reflection fit.")
            else:
                params_init = []
                bounds_lower = []
                bounds_upper = []

                if fit_ninf:
                    params_init.append(st.session_state["n_inf"])
                    bounds_lower.append(1.0)
                    bounds_upper.append(3.5)

                if fit_dicke:
                    params_init.append(st.session_state["d_film_nm"])
                    bounds_lower.append(10)
                    bounds_upper.append(2000)

                def residuals_reflection(params):
                    idx = 0
                    n_fit = st.session_state["n_inf"]
                    d_fit = st.session_state["d_film_nm"]

                    if fit_ninf:
                        n_fit = params[idx]
                        idx += 1
                    if fit_dicke:
                        d_fit = params[idx]
                        idx += 1

                    n_arr = np.full_like(lam_nm, n_fit)
                    k_zero = np.zeros_like(lam_nm)
                    _, R_sim_local = compute_TR_TMF(
                        lam_nm, n_arr, k_zero, d_fit, interp_n_sub, interp_k_sub
                    )
                    return R_sim_local - R_exp

                result = least_squares(
                    residuals_reflection,
                    params_init,
                    bounds=(bounds_lower, bounds_upper)
                )

                idx = 0
                if fit_ninf:
                    st.session_state["n_inf"] = result.x[idx]
                    idx += 1
                if fit_dicke:
                    st.session_state["d_film_nm"] = result.x[idx]
                    idx += 1

                n_arr_fit = np.full_like(lam_nm, st.session_state["n_inf"])
                k_zero = np.zeros_like(lam_nm)
                _, R_fit_best = compute_TR_TMF(
                    lam_nm, n_arr_fit, k_zero, st.session_state["d_film_nm"],
                    interp_n_sub, interp_k_sub
                )

                st.session_state["reflection_r2"] = calc_r2(R_exp, R_fit_best)
                st.session_state["reflection_fit_msg"] = (
                    f"✅ Reflection fit completed: "
                    f"n_inf = {st.session_state['n_inf']:.3f}, "
                    f"thickness = {st.session_state['d_film_nm']:.1f} nm, "
                    f"R² = {st.session_state['reflection_r2']:.5f}"
                )
                st.rerun()

    with col_fit2:
        if st.button("📉 Fit Transmission", use_container_width=True):
            def residuals_transmission(params):
                Eg_fit, Eu_fit, alpha0_fit = params
                alpha_fit = alpha_bandtail(E_eV, Eg_fit, alpha0_fit, Eu_fit)
                k_fit = alpha_fit * lam_nm / (4 * np.pi * 1e7)
                n_arr = np.full_like(lam_nm, st.session_state["n_inf"])

                T_sim_local, _ = compute_TR_TMF(
                    lam_nm, n_arr, k_fit, st.session_state["d_film_nm"],
                    interp_n_sub, interp_k_sub
                )
                return T_sim_local - T_exp

            result = least_squares(
                residuals_transmission,
                [st.session_state["Eg"], st.session_state["Eu"], st.session_state["alpha0"]],
                bounds=([0.5, 0.01, 1e4], [3.0, 0.2, 1e6])
            )

            st.session_state["Eg"] = result.x[0]
            st.session_state["Eu"] = result.x[1]
            st.session_state["alpha0"] = result.x[2]

            alpha_fit_best = alpha_bandtail(
                E_eV,
                st.session_state["Eg"],
                st.session_state["alpha0"],
                st.session_state["Eu"]
            )
            k_fit_best = alpha_fit_best * lam_nm / (4 * np.pi * 1e7)
            n_arr_fit = np.full_like(lam_nm, st.session_state["n_inf"])

            T_fit_best, _ = compute_TR_TMF(
                lam_nm, n_arr_fit, k_fit_best, st.session_state["d_film_nm"],
                interp_n_sub, interp_k_sub
            )

            st.session_state["transmission_r2"] = calc_r2(T_exp, T_fit_best)
            st.session_state["transmission_fit_msg"] = (
                f"✅ Transmission fit completed: "
                f"Eg = {st.session_state['Eg']:.3f}, "
                f"Eu = {st.session_state['Eu']:.3f}, "
                f"alpha0 = {st.session_state['alpha0']:.1f}, "
                f"R² = {st.session_state['transmission_r2']:.5f}"
            )
            st.rerun()

    if st.session_state["reflection_fit_msg"]:
        st.success(st.session_state["reflection_fit_msg"])
    if st.session_state["transmission_fit_msg"]:
        st.success(st.session_state["transmission_fit_msg"])

    # ===============================
    # Final calculation
    # ===============================
    alpha_opt = alpha_bandtail(
        E_eV,
        st.session_state["Eg"],
        st.session_state["alpha0"],
        st.session_state["Eu"]
    )
    k_opt = alpha_opt * lam_nm / (4 * np.pi * 1e7)
    n_final = np.full_like(lam_nm, st.session_state["n_inf"])
    T_final, R_final = compute_TR_TMF(
        lam_nm, n_final, k_opt, st.session_state["d_film_nm"],
        interp_n_sub, interp_k_sub
    )

    trans_filename = trans_file if isinstance(trans_file, str) else trans_file.name
    refl_filename = refl_file if isinstance(refl_file, str) else refl_file.name

    current_result_dict = make_current_result_dict(
        selected_suffix=selected_suffix,
        trans_filename=trans_filename,
        refl_filename=refl_filename,
        substrate_label=substrate_label,
        lam_nm=lam_nm,
        E_eV=E_eV,
        T_exp=T_exp,
        R_exp=R_exp,
        T_final=T_final,
        R_final=R_final,
        alpha_opt=alpha_opt,
        k_opt=k_opt,
        n_final=n_final,
        trans_offset=trans_offset,
        refl_offset=refl_offset,
        trans_factor=trans_factor,
        refl_factor=refl_factor,
    )
    st.session_state["current_result_dict"] = current_result_dict

    # ===============================
    # Keep / download current result
    # ===============================
    st.write("### Result management")
    col_keep, col_download = st.columns(2)

    with col_keep:
        if st.button("📌 Keep fitting result", use_container_width=True):
            current_meta = current_result_dict["metadata"]
            sample_name = current_meta.get("sample_name")

            kept = st.session_state["kept_results"]

            replaced = False
            for i, entry in enumerate(kept):
                if entry.get("metadata", {}).get("sample_name") == sample_name:
                    kept[i] = current_result_dict
                    replaced = True
                    break

            if not replaced:
                kept.append(current_result_dict)

            st.session_state["kept_results"] = kept
            st.session_state["keep_result_msg"] = f"Fitting result stored: {sample_name}"
            st.rerun()

    with col_download:
        st.download_button(
            "⬇️ Download complete fitting results",
            data=json.dumps(current_result_dict, indent=2),
            file_name=f"fit_result_{selected_suffix}.json",
            mime="application/json",
            use_container_width=True
        )

    if st.session_state["keep_result_msg"]:
        st.success(st.session_state["keep_result_msg"])

    # ===============================
    # Results after fitting
    # ===============================
    st.write("### Results after fitting")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(lam_nm, T_exp, "b--", label="T exp")
        ax.plot(lam_nm, R_exp, "r--", label="R exp")
        ax.plot(lam_nm, T_final, "b-", label="T final")
        ax.plot(lam_nm, R_final, "r-", label="R final")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Intensity")
        ax.legend()
        ax.grid()
        st.pyplot(fig)

    with col2:
        fig_alpha, ax_alpha = plt.subplots(figsize=(5, 4))
        ax_alpha.plot(E_eV, alpha_opt)
        ax_alpha.set_yscale("log")
        ax_alpha.set_xlabel("Photon energy (eV)")
        ax_alpha.set_ylabel("α (1/cm)")
        ax_alpha.set_title("Absorption coefficient")
        ax_alpha.grid(True, which="both")
        st.pyplot(fig_alpha)