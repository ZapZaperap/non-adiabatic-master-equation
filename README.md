# Non-adiabatic master equation

Research code for driven open quantum systems, including driven harmonic oscillators and two-level systems, optical Bloch equations, and spin squeezing. This repository is a reviewed migration of the original FU Berlin GitLab project.

- `python/tools/` contains the bath-correlation, driven-system, and master-equation helpers.
- `python/driven_tls/`, `python/squeezing/`, and `python/tian/` contain the reviewed analysis notebooks and the Tian cumulant code.
- `python/qubit_reset/` contains the baseline control-ramp and energy-level example.
- `python/driven_ho.ipynb` covers the driven harmonic oscillator.
- `mathematica/` contains symbolic derivations for driven systems and spin squeezing. Generated cells were stripped from the notebook sources.

Use the same Python environment as the companion `jtools` package. With the repositories cloned side by side, install it with `python -m pip install -r ../jtools/requirements.txt ../jtools`. The cumulant notebooks use a Julia 1.10 IJulia kernel. Their import cells list the required packages. The Tian order sweep reads `parameters.json` from the directory set in `run_folder` and writes its generated CSVs there. The notebook documents the configuration fields.

Add the checkout's `python/` directory to the notebook kernel's `PYTHONPATH` so notebooks in subdirectories can import `tools`. The shaped-pulse STFT notebook uses `NAME_DATA` for its external `pump_probe/run_01/` input and defaults to `pickle/`.

Install `nbstripout` into the active environment and run `nbstripout --install --attributes .gitattributes` once per clone. The Git clean filter removes saved code outputs and execution counts when notebooks are staged.
