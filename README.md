# AT 2019avd disc-corona model

This repository contains a cleaned implementation of the steady-state disc-corona model used to study the X-ray variability and spectral evolution of the tidal disruption event candidate AT 2019avd.

It provides the physical structure and spectrum calculation, an executable example notebook, a reproducible XSPEC additive table-model builder, and a ready-to-use XSPEC model. Observational data and source-specific fitting products are intentionally not included.

## Model origin and citation

This implementation of the disc-corona model was first applied in Xu et al. (2025) to the TDE candidate AT 2019avd:

> Xu H., Cao X., Wang Y., Zdziarski A. A., 2025, MNRAS, 544, 1748, *Evolution of accretion disc–corona in the TDE candidate AT 2019avd*. [doi:10.1093/mnras/staf1877](https://doi.org/10.1093/mnras/staf1877)

The model was inspired by the magnetically heated disc-corona frameworks of Merloni & Fabian (2002) and Cao (2009). For the original physical definitions, assumptions, and theoretical motivation of this class of model, please consult these two papers:

1. Merloni A., Fabian A. C., 2002, MNRAS, 332, 165, *Coronal outflow dominated accretion discs: a new possibility for low-luminosity black holes?* [doi:10.1046/j.1365-8711.2002.05288.x](https://doi.org/10.1046/j.1365-8711.2002.05288.x)
2. Cao X., 2009, MNRAS, 394, 207, *An accretion disc-corona model for X-ray spectra of active galactic nuclei*. [doi:10.1111/j.1365-2966.2008.14347.x](https://doi.org/10.1111/j.1365-2966.2008.14347.x)

If you use this software or the distributed XSPEC table model in scientific work, please cite Xu et al. (2025). When discussing the model construction or its theoretical origin, please also cite Merloni & Fabian (2002) and Cao (2009).

### BibTeX

```bibtex
@article{Xu2025AT2019avd,
  author  = {Xu, Haichao and Cao, Xinwu and Wang, Yanan and Zdziarski, Andrzej A.},
  title   = {Evolution of accretion disc--corona in the TDE candidate AT 2019avd},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2025},
  volume  = {544},
  number  = {2},
  pages   = {1748--1757},
  doi     = {10.1093/mnras/staf1877}
}

@article{MerloniFabian2002,
  author  = {Merloni, Andrea and Fabian, Andrew C.},
  title   = {Coronal outflow dominated accretion discs: a new possibility for low-luminosity black holes?},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2002},
  volume  = {332},
  number  = {1},
  pages   = {165--175},
  doi     = {10.1046/j.1365-8711.2002.05288.x}
}

@article{Cao2009,
  author  = {Cao, Xinwu},
  title   = {An accretion disc-corona model for X-ray spectra of active galactic nuclei},
  journal = {Monthly Notices of the Royal Astronomical Society},
  year    = {2009},
  volume  = {394},
  number  = {1},
  pages   = {207--213},
  doi     = {10.1111/j.1365-2966.2008.14347.x}
}
```

## Files

- `disk_corona.py` — radial structure and intrinsic spectrum calculation.
- `model_example.ipynb` — example calculation and diagnostic plots.
- `make_xspec_table.py` — resumable spectral-grid calculation and XSPEC table generation.
- `disk_corona.mod` — ready-to-use XSPEC additive table model.
- `CITATION.cff` — machine-readable citation metadata for GitHub and reference managers.

## Use the prebuilt XSPEC model

Replace `/path/to/disk_corona.mod` with the actual location of the downloaded model file:

```xspec
model atable{/path/to/disk_corona.mod}
```

If XSPEC is started in the directory containing the file, `model atable{disk_corona.mod}` is sufficient. XSPEC exposes the parameters `mdot`, `f`, and the automatically added additive model normalization `norm`. The tabulated ranges are `mdot = 0.01-10` and `f = 0-0.7`. The table contains 465 spectra in 299 energy bins and assumes a fixed luminosity distance of 130 Mpc. The distributed file was written with the HEASP table-model library and verified with XSPEC 12.15.1.

## Calculate one model

From the repository directory:

```bash
python disk_corona.py \
    --mdot 0.1 \
    --coronal-fraction 0.2 \
    --output outputs/disk_corona_result.npz
```

The default physical and numerical settings reproduce those used to construct the table model for the paper. The calculation includes the disc, thermal Comptonization, and bremsstrahlung components.

## Build the XSPEC table model

The table builder separates the expensive physical calculation from FITS writing.

First generate the full spectral grid:

```bash
python make_xspec_table.py grid \
    --output outputs/disk_corona_grid.npz
```

The published grid contains 31 logarithmically spaced values of `mdot = 0.01-10`, 15 linearly spaced values of `f = 0-0.7`, and 300 frequency samples. Each completed parameter pair is checkpointed. Running the same command again resumes the grid and skips completed spectra.

Then create the OGIP/XSPEC additive table:

```bash
python make_xspec_table.py table \
    --grid outputs/disk_corona_grid.npz \
    --output outputs/disk_corona.mod
```

Validate and summarize the result:

```bash
python make_xspec_table.py inspect outputs/disk_corona.mod
```

The default Astropy writer produces a standard XSPEC table model and does not require HEASoft. An optional `--backend heasp` route is also supplied for systems with a working HEASP Python binding.

### The `f = 0` endpoint

The normalized structure equation is singular at exactly `f = 0`. As in the original table-generation program, the first spectrum is calculated at `f = 0.001` but assigned the XSPEC table coordinate `f = 0`. Both the table coordinates and calculation values are stored separately in the grid archive so this approximation is explicit.

### Fixed distance

The additive table contains photon fluxes calculated for a fixed luminosity distance of 130 Mpc, matching the paper. The distance is stored in the grid metadata and can be overridden during table creation with `--distance-mpc`. Use the XSPEC normalization consistently if applying the model to another distance.

## Dependencies

The physical model requires Python, NumPy, SciPy, and Astropy. Matplotlib and Jupyter are needed for the example notebook. HEASoft/XSPEC is needed only to use the generated table in XSPEC; the default table-writing backend uses Astropy.
