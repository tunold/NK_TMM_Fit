# UV-Vis TMM Fitting App

Streamlit app for extracting optical parameters from UV-Vis transmission and reflection spectra using a transfer-matrix model for a thin film on a substrate.

## Features

- Fits transmission and reflection spectra with a transfer-matrix approach
- Extracts:
  - film thickness `d`
  - refractive index parameter `n_inf`
  - band gap `Eg`
  - band-tail parameter `Eu`
  - absorption prefactor `alpha0`
- Computes and exports:
  - `n`
  - `k`
  - absorption coefficient `alpha`
  - simulated `T` and `R`
- Supports:
  - default substrate loading from `./substrate/quartz.csv`
  - default transmission/reflection loading from `./data`
  - optional file upload overriding the defaults
  - storing accepted fit results in memory
  - exporting individual and combined fit results

## Expected file format

### Transmission / reflection files

Each measurement file must contain at least two columns:

1. wavelength in **nm**
2. signal

The app ignores the column names and uses only the first two columns.

Recommended ranges:
- transmission: `0 ... 1`
- reflection: `0 ... 1`

### Filename convention

Files are paired using the filename pattern:

- `sample_<sample_id>_xpos_<xpos>_transmission.csv`
- `sample_<sample_id>_xpos_<xpos>_reflection.csv`

Example:

- `sample_3925-20_xpos_23.0_transmission.csv`
- `sample_3925-20_xpos_23.0_reflection.csv`

### Substrate dispersion file

The substrate file should contain the columns:

- `wavelength_nm`
- `n`
- `k`

By default, the app looks for:

- `./substrate/quartz.csv`

An uploaded substrate file overrides the default.

## Default loading logic

- If a substrate file is uploaded, it is used.
- Otherwise, the app loads `./substrate/quartz.csv` if available.
- If neither works, fallback constants are used.

For transmission/reflection files:

- If files are uploaded, the uploaded files are used.
- Otherwise, matching file pairs are loaded from `./data`.

## Fitting workflow

Recommended workflow:

1. Load or upload transmission/reflection data
2. Select a sample
3. Fit reflection first
4. Fit transmission second
5. Inspect the preview and fitted curves
6. Press **Keep fitting result** to add the result to the summary table
7. Repeat for other samples
8. Export the summary table or complete fit results if needed

### Reflection fit

The reflection fit can optimize:

- thickness
- `n_inf`

Either parameter can also be kept fixed.

A practical approach is to estimate `n_inf` from a few representative samples first, then keep it fixed for other samples of the same material.

### Transmission fit

The transmission fit determines:

- `Eg`
- `Eu`
- `alpha0`

## Running locally

### 1. Create and activate an environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run alpha_nk_fitting_tmm_deployed.py
```

Replace the filename with your actual app filename if different.

## Repository structure

A typical setup is:

```text
.
├── alpha_nk_fitting_tmm_deployed.py
├── requirements.txt
├── README.md
├── data/
│   ├── sample_3925-20_xpos_23.0_transmission.csv
│   └── sample_3925-20_xpos_23.0_reflection.csv
└── substrate/
    └── quartz.csv
```

## Deployment notes

This app is suitable for Streamlit Community Cloud.

Recommended setup:

- keep default measurement files in `./data`
- keep the default substrate file in `./substrate/quartz.csv`
- use uploads to override defaults during a session

## License

Add your preferred license here.
