# Scattering order in side images of Brownian colloids

Habib Hamam · Université de Moncton · v4.1.0

Software and simulation outputs for *Which scattering order carries the circular polarization in a side image of a Brownian colloid?*

## Quick start

Use a fresh working copy. Python 3.10+ and NumPy are needed. For plots install matplotlib and reportlab. Full trajectory regeneration uses numba and a C++17 compiler named c++. Openpyxl reads the two publisher workbooks.

The simulation tallies and calculated summary statistics are included. Source maps, publisher workbooks and derived experimental profiles are excluded. Obtain the Fig. 4 and Extended Data Fig. 2 source spreadsheets from [Zhang et al., Nature Materials](https://doi.org/10.1038/s41563-025-02413-5). Retain the filenames ending in MOESM5_ESM.xlsx and MOESM8_ESM.xlsx. Place them in a subfolder named data. Run from this directory.

~~~sh
python -m pip install -r requirements.txt
mkdir -p ../Figures
python symmetry.py
python export_data.py data
python export_maps.py data
python audit.py
python angular_tests.py
python results4.py
python fig7.py
python oblique_test.py
~~~

The public notebook runs these checks with the same inputs. For an immediate look without workbooks open v4.json. Each tests entry contains estimates and batch jackknife errors. The columns are J, odd V, polarized intensity and central degree of polarization at 0 and 90 degrees, then the signed second-order fraction at 0 degrees. Mixed cases prepend halo power and normalized pedestal. Split cases report the fit parameters and three RMS errors (intensity, odd V and polarization degree) before and after fitting. The outer interval is tested first.

## Optional simulations

- python run_mechanisms.py regenerates mechanisms.npz from eight 8-million-path runs. Then rerun results4.py.
- python run_check.py regenerates transport_check.npz from 24 million paths. Then rerun audit.py.
- python validate.py, run_gold.py, run_other.py and run_sensitivity.py are computationally intensive. Run each with Python, then analysis.py, angular_tests.py, fig1_geometry.py and fig6_tests.py. The plotting programs use ../Figures. The validation script compares with stored backward-ray reference values.
- python oblique_test.py uses the stored tallies oblique_runs.npz (six beam radii, 40 million paths each). Delete that file to regenerate it with numba. The results are in oblique_test.json.
- C++ random sequences can differ across standard libraries. The original transport and C++ checks share Mie amplitudes.

The order fractions are model estimates. The uniform pedestal is unpolarized by assumption. The wall and axial-dipole cases are sensitivity tests, not calibrated wall optics or a full nonspherical solution. The split test reuses one acquisition. No paired gold contrast and intensity maps were available. The MIT license applies to this software and its original outputs only.
