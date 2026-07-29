"""Build the AT 2019avd disc-corona XSPEC additive table model.

The calculation is split into two deliberately independent steps:

1. ``grid`` computes and checkpoints the spectral-luminosity grid.
2. ``table`` converts a completed grid to an OGIP/XSPEC FITS table model.

This separation is useful because the full 31 x 15 grid is expensive.  An
interrupted calculation can be resumed without repeating completed spectra,
and the FITS table can be rebuilt without rerunning the physical model.

Examples
--------
Generate (or resume) the grid used in the paper::

    python make_xspec_table.py grid --output outputs/disk_corona_grid.npz

Create the XSPEC table model with the default Astropy backend::

    python make_xspec_table.py table \\
        --grid outputs/disk_corona_grid.npz \\
        --output outputs/disk_corona.mod

The optional HEASP backend reproduces the original writing route, but requires
a working HEASoft Python binding::

    python make_xspec_table.py table --backend heasp \\
        --grid outputs/disk_corona_grid.npz \\
        --output outputs/disk_corona.mod
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


PLANCK_CGS = 6.62607015e-27
ERG_PER_KEV = 1.602176634e-9
CM_PER_MPC = 3.085677581491367e24
GRID_FORMAT_VERSION = 1


def paper_parameter_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the parameter axes used to construct the published table.

    The structure equations are singular at exactly ``f = 0``.  The first
    spectrum was therefore calculated at ``f = 0.001`` and labelled ``f = 0``
    in the XSPEC interpolation grid, matching the original program.
    """

    mdot_values = np.geomspace(1.0e-2, 1.0e1, 31)
    table_f_values = np.linspace(0.0, 0.7, 15)
    calculation_f_values = table_f_values.copy()
    calculation_f_values[0] = 1.0e-3
    return mdot_values, table_f_values, calculation_f_values


def _atomic_save_grid(
    filename: Path,
    *,
    luminosity_lnu: np.ndarray,
    frequency_hz: np.ndarray,
    mdot_values: np.ndarray,
    table_f_values: np.ndarray,
    calculation_f_values: np.ndarray,
    config_json: str,
    include_bremsstrahlung: bool,
) -> None:
    """Atomically save a resumable spectral grid."""

    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_suffix(filename.suffix + ".tmp.npz")
    metadata = {
        "format": "at2019avd-disk-corona-grid",
        "format_version": GRID_FORMAT_VERSION,
        "luminosity_units": "erg s^-1 Hz^-1",
        "frequency_units": "Hz",
        "parameter_order": ["mdot", "f"],
        "f_zero_note": (
            "The table coordinate f=0 uses the spectrum calculated at "
            "f=0.001 because the normalized structure equation is singular "
            "at exactly zero."
        ),
    }
    np.savez_compressed(
        temporary,
        luminosity_lnu=np.asarray(luminosity_lnu, dtype=np.float64),
        frequency_hz=np.asarray(frequency_hz, dtype=np.float64),
        mdot_values=np.asarray(mdot_values, dtype=np.float64),
        table_f_values=np.asarray(table_f_values, dtype=np.float64),
        calculation_f_values=np.asarray(calculation_f_values, dtype=np.float64),
        config_json=np.asarray(config_json),
        include_bremsstrahlung=np.asarray(include_bremsstrahlung),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    temporary.replace(filename)


def load_grid(filename: str | Path) -> dict[str, Any]:
    """Load and validate a disc-corona spectral grid."""

    path = Path(filename)
    required = {
        "luminosity_lnu",
        "frequency_hz",
        "mdot_values",
        "table_f_values",
        "calculation_f_values",
        "config_json",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(
                f"{path} is missing required arrays: {sorted(missing)}"
            )
        grid = {name: np.asarray(archive[name]) for name in archive.files}

    luminosity = np.asarray(grid["luminosity_lnu"], dtype=np.float64)
    frequency = np.asarray(grid["frequency_hz"], dtype=np.float64)
    mdot_values = np.asarray(grid["mdot_values"], dtype=np.float64)
    table_f_values = np.asarray(grid["table_f_values"], dtype=np.float64)
    calculation_f_values = np.asarray(
        grid["calculation_f_values"], dtype=np.float64
    )
    expected_shape = (mdot_values.size, table_f_values.size, frequency.size)

    if luminosity.shape != expected_shape:
        raise ValueError(
            f"luminosity_lnu has shape {luminosity.shape}; expected "
            f"{expected_shape}."
        )
    for name, values in (
        ("frequency_hz", frequency),
        ("mdot_values", mdot_values),
        ("table_f_values", table_f_values),
        ("calculation_f_values", calculation_f_values),
    ):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional.")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values.")
    if calculation_f_values.shape != table_f_values.shape:
        raise ValueError(
            "calculation_f_values and table_f_values must have the same shape."
        )
    if not np.all(np.diff(frequency) > 0):
        raise ValueError("frequency_hz must be strictly increasing.")
    if not np.all(np.diff(mdot_values) > 0):
        raise ValueError("mdot_values must be strictly increasing.")
    if not np.all(np.diff(table_f_values) > 0):
        raise ValueError("table_f_values must be strictly increasing.")

    grid["luminosity_lnu"] = luminosity
    grid["frequency_hz"] = frequency
    grid["mdot_values"] = mdot_values
    grid["table_f_values"] = table_f_values
    grid["calculation_f_values"] = calculation_f_values
    grid["config_json"] = str(np.asarray(grid["config_json"]).item())
    return grid


def generate_grid(args: argparse.Namespace) -> Path:
    """Generate or resume a grid of model spectral luminosities."""

    # Importing here keeps table conversion independent of SciPy.
    from disk_corona import DiskCoronaModel, ModelConfig

    mdot_values = np.geomspace(args.mdot_min, args.mdot_max, args.n_mdot)
    table_f_values = np.linspace(args.f_min, args.f_max, args.n_f)
    calculation_f_values = table_f_values.copy()
    calculation_f_values[calculation_f_values == 0.0] = args.f_zero_floor

    config = ModelConfig(
        black_hole_mass_msun=args.black_hole_mass,
        distance_mpc=args.distance_mpc,
        radius_max_rg=args.radius_max_rg,
        n_radius=args.n_radius,
        n_frequency=args.n_frequency,
    )
    config_json = json.dumps(asdict(config), sort_keys=True)
    model = DiskCoronaModel(config)
    shape = (mdot_values.size, table_f_values.size, config.n_frequency)
    output = Path(args.output)

    if output.exists():
        previous = load_grid(output)
        checks = (
            ("frequency_hz", previous["frequency_hz"], model.frequency_hz),
            ("mdot_values", previous["mdot_values"], mdot_values),
            ("table_f_values", previous["table_f_values"], table_f_values),
            (
                "calculation_f_values",
                previous["calculation_f_values"],
                calculation_f_values,
            ),
        )
        for name, old, new in checks:
            if old.shape != new.shape or not np.allclose(old, new, rtol=0, atol=0):
                raise ValueError(
                    f"Cannot resume {output}: saved {name} does not match the "
                    "requested grid. Choose a new output filename."
                )
        if previous["config_json"] != config_json:
            raise ValueError(
                f"Cannot resume {output}: the saved ModelConfig differs from "
                "the requested configuration. Choose a new output filename."
            )
        saved_bremsstrahlung = bool(
            np.asarray(previous.get("include_bremsstrahlung", True)).item()
        )
        if saved_bremsstrahlung != (not args.skip_bremsstrahlung):
            raise ValueError(
                f"Cannot resume {output}: the saved bremsstrahlung setting "
                "differs from the requested setting."
            )
        luminosity_lnu = previous["luminosity_lnu"].copy()
        print(f"Resuming grid: {output.resolve()}")
    else:
        luminosity_lnu = np.full(shape, np.nan, dtype=np.float64)
        _atomic_save_grid(
            output,
            luminosity_lnu=luminosity_lnu,
            frequency_hz=model.frequency_hz,
            mdot_values=mdot_values,
            table_f_values=table_f_values,
            calculation_f_values=calculation_f_values,
            config_json=config_json,
            include_bremsstrahlung=not args.skip_bremsstrahlung,
        )
        print(f"Created grid checkpoint: {output.resolve()}")

    completed = np.all(np.isfinite(luminosity_lnu), axis=-1)
    total = completed.size
    done = int(np.count_nonzero(completed))
    print(f"Completed spectra: {done}/{total}")

    for mdot_index, mdot in enumerate(mdot_values):
        for f_index, calculation_f in enumerate(calculation_f_values):
            if completed[mdot_index, f_index]:
                continue
            table_f = table_f_values[f_index]
            print(
                f"[{done + 1}/{total}] mdot={mdot:.8g}, "
                f"f(table)={table_f:.8g}, f(calculation)={calculation_f:.8g}"
            )
            result = model.run(
                float(mdot),
                float(calculation_f),
                include_bremsstrahlung=not args.skip_bremsstrahlung,
                progress=args.model_progress,
            )
            spectrum = result.spectrum.total_lnu
            if not np.all(np.isfinite(spectrum)) or np.any(spectrum < 0.0):
                raise RuntimeError(
                    "The calculated spectrum is not finite and non-negative "
                    f"at mdot={mdot:.8g}, f={calculation_f:.8g}; the grid "
                    "checkpoint was not updated for this parameter pair."
                )
            luminosity_lnu[mdot_index, f_index] = spectrum
            done += 1
            _atomic_save_grid(
                output,
                luminosity_lnu=luminosity_lnu,
                frequency_hz=model.frequency_hz,
                mdot_values=mdot_values,
                table_f_values=table_f_values,
                calculation_f_values=calculation_f_values,
                config_json=config_json,
                include_bremsstrahlung=not args.skip_bremsstrahlung,
            )

    print(f"Grid complete: {output.resolve()}")
    return output


def luminosity_to_photon_flux(
    luminosity_lnu: np.ndarray,
    frequency_hz: np.ndarray,
    distance_mpc: float,
) -> np.ndarray:
    """Convert ``L_nu`` samples to photons cm^-2 s^-1 in energy bins.

    Adjacent samples are averaged and integrated over logarithmic frequency,
    exactly as in the original table-generation program.
    """

    if distance_mpc <= 0:
        raise ValueError("distance_mpc must be positive.")
    luminosity = np.asarray(luminosity_lnu, dtype=np.float64)
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    if luminosity.shape[-1] != frequency.size:
        raise ValueError(
            "The last luminosity_lnu dimension must match frequency_hz."
        )
    if not np.all(np.isfinite(luminosity)):
        raise ValueError(
            "The spectral grid is incomplete or contains non-finite values."
        )
    if np.any(luminosity < 0):
        raise ValueError("luminosity_lnu contains negative values.")

    distance_cm = distance_mpc * CM_PER_MPC
    dlog_frequency = np.log(frequency[1:] / frequency[:-1])
    return (
        0.5
        * (luminosity[..., :-1] + luminosity[..., 1:])
        * dlog_frequency
        / (4.0 * np.pi * distance_cm**2 * PLANCK_CGS)
    )


def _parameter_initial(values: np.ndarray, preferred: float) -> float:
    """Use the historical initial value when it lies inside the grid."""

    if values[0] <= preferred <= values[-1]:
        return preferred
    return float(values[len(values) // 2])


def write_table_astropy(
    output: str | Path,
    *,
    model_name: str,
    energy_edges_kev: np.ndarray,
    mdot_values: np.ndarray,
    f_values: np.ndarray,
    photon_flux: np.ndarray,
) -> Path:
    """Write an OGIP/XSPEC additive table with Astropy."""

    from astropy.io import fits

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(model_name) > 12:
        raise ValueError("XSPEC table model names must be at most 12 characters.")

    primary = fits.PrimaryHDU()
    primary.header["HDUCLASS"] = "OGIP"
    primary.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
    primary.header["HDUVERS"] = "1.1.0"
    primary.header["MODLNAME"] = (model_name, "Table model name")
    primary.header["MODLUNIT"] = (" ", "Table model units")
    primary.header["REDSHIFT"] = (False, "Add redshift parameter?")
    primary.header["ADDMODEL"] = (True, "Is model additive?")
    primary.header["LOELIMIT"] = (0.0, "Value below tabulated energies")
    primary.header["HIELIMIT"] = (0.0, "Value above tabulated energies")

    axes = (np.asarray(mdot_values), np.asarray(f_values))
    maximum_axis_length = max(axis.size for axis in axes)
    variable_values = np.empty(2, dtype=object)
    variable_values[0] = axes[0].astype(np.float32)
    variable_values[1] = axes[1].astype(np.float32)
    parameter_columns = [
        fits.Column(name="NAME", format="12A", array=np.asarray(["mdot", "f"])),
        fits.Column(name="UNITS", format="12A", array=np.asarray(["", ""])),
        fits.Column(
            name="METHOD",
            format="J",
            array=np.asarray([0, 0], dtype=np.int32),
        ),
        fits.Column(
            name="INITIAL",
            format="E",
            array=np.asarray(
                [
                    _parameter_initial(axes[0], 0.4),
                    _parameter_initial(axes[1], 0.15),
                ],
                dtype=np.float32,
            ),
        ),
        fits.Column(
            name="DELTA",
            format="E",
            array=np.asarray([0.01, 0.01], dtype=np.float32),
        ),
        fits.Column(
            name="MINIMUM",
            format="E",
            array=np.asarray([axis[0] for axis in axes], dtype=np.float32),
        ),
        fits.Column(
            name="BOTTOM",
            format="E",
            array=np.asarray([axis[0] for axis in axes], dtype=np.float32),
        ),
        fits.Column(
            name="TOP",
            format="E",
            array=np.asarray([axis[-1] for axis in axes], dtype=np.float32),
        ),
        fits.Column(
            name="MAXIMUM",
            format="E",
            array=np.asarray([axis[-1] for axis in axes], dtype=np.float32),
        ),
        fits.Column(
            name="NUMBVALS",
            format="J",
            array=np.asarray([axis.size for axis in axes], dtype=np.int32),
        ),
        fits.Column(
            name="VALUE",
            format=f"PE({maximum_axis_length})",
            array=variable_values,
        ),
    ]
    parameters = fits.BinTableHDU.from_columns(
        parameter_columns, name="PARAMETERS"
    )
    parameters.header["HDUCLASS"] = "OGIP"
    parameters.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
    parameters.header["HDUCLAS2"] = "PARAMETERS"
    parameters.header["HDUVERS"] = "1.0.0"
    parameters.header["NINTPARM"] = 2
    parameters.header["NADDPARM"] = 0

    energy_edges = np.asarray(energy_edges_kev, dtype=np.float64)
    energy_columns = [
        fits.Column(name="ENERG_LO", format="D", array=energy_edges[:-1]),
        fits.Column(name="ENERG_HI", format="D", array=energy_edges[1:]),
    ]
    energies = fits.BinTableHDU.from_columns(energy_columns, name="ENERGIES")
    energies.header["HDUCLASS"] = "OGIP"
    energies.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
    energies.header["HDUCLAS2"] = "ENERGIES"
    energies.header["HDUVERS"] = "1.0.0"

    parameter_pairs = np.asarray(
        [(mdot, f) for mdot in axes[0] for f in axes[1]], dtype=np.float32
    )
    flattened_flux = np.asarray(
        photon_flux.reshape(-1, energy_edges.size - 1), dtype=np.float32
    )
    spectrum_columns = [
        fits.Column(name="PARAMVAL", format="2E", array=parameter_pairs),
        fits.Column(
            name="INTPSPEC",
            format=f"{energy_edges.size - 1}E",
            array=flattened_flux,
        ),
    ]
    spectra = fits.BinTableHDU.from_columns(spectrum_columns, name="SPECTRA")
    spectra.header["HDUCLASS"] = "OGIP"
    spectra.header["HDUCLAS1"] = "XSPEC TABLE MODEL"
    spectra.header["HDUCLAS2"] = "MODEL SPECTRA"
    spectra.header["HDUVERS"] = "1.0.0"

    fits.HDUList([primary, parameters, energies, spectra]).writeto(
        output, overwrite=True, checksum=True
    )
    return output


def write_table_heasp(
    output: str | Path,
    *,
    model_name: str,
    energy_edges_kev: np.ndarray,
    mdot_values: np.ndarray,
    f_values: np.ndarray,
    photon_flux: np.ndarray,
) -> Path:
    """Write the table through HEASP, following the original program."""

    try:
        from heasp import table, tableParameter, tableSpectrum
    except ImportError as exc:
        raise RuntimeError(
            "The HEASP Python module is unavailable. Activate a working "
            "HEASoft environment or use '--backend astropy'."
        ) from exc

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = table()
    model.setModelName(model_name)
    model.setModelUnits(" ")
    model.setisRedshift(False)
    model.setisAdditive(True)
    model.setisError(False)
    model.setEnergies(np.asarray(energy_edges_kev, dtype=np.float64))
    model.setNumIntParams(2)
    model.setNumAddParams(0)

    mdot_parameter = tableParameter(
        "mdot",
        0,
        _parameter_initial(mdot_values, 0.4),
        0.01,
        mdot_values[0],
        mdot_values[0],
        mdot_values[-1],
        mdot_values[-1],
    )
    mdot_parameter.setTabulatedValues(mdot_values)
    model.pushParameter(mdot_parameter)

    f_parameter = tableParameter(
        "f",
        0,
        _parameter_initial(f_values, 0.15),
        0.01,
        f_values[0],
        f_values[0],
        f_values[-1],
        f_values[-1],
    )
    f_parameter.setTabulatedValues(f_values)
    model.pushParameter(f_parameter)

    for mdot_index, mdot in enumerate(mdot_values):
        for f_index, f_value in enumerate(f_values):
            spectrum = tableSpectrum()
            spectrum.setParameterValues(
                np.asarray([mdot, f_value], dtype=np.float64)
            )
            spectrum.setFlux(photon_flux[mdot_index, f_index])
            model.pushSpectrum(spectrum)
    status = model.write(str(output))
    if status not in (None, 0):
        raise RuntimeError(f"HEASP failed to write {output} (status={status}).")
    return output


def create_table(args: argparse.Namespace) -> Path:
    """Convert a completed luminosity grid to an XSPEC table model."""

    grid = load_grid(args.grid)
    config = json.loads(grid["config_json"])
    distance_mpc = (
        float(args.distance_mpc)
        if args.distance_mpc is not None
        else float(config["distance_mpc"])
    )
    energy_edges_kev = grid["frequency_hz"] * PLANCK_CGS / ERG_PER_KEV
    photon_flux = luminosity_to_photon_flux(
        grid["luminosity_lnu"], grid["frequency_hz"], distance_mpc
    )

    writer = (
        write_table_astropy if args.backend == "astropy" else write_table_heasp
    )
    output = writer(
        args.output,
        model_name=args.model_name,
        energy_edges_kev=energy_edges_kev,
        mdot_values=grid["mdot_values"],
        f_values=grid["table_f_values"],
        photon_flux=photon_flux,
    )
    print(f"XSPEC table: {output.resolve()}")
    print(
        f"Grid: {grid['mdot_values'].size} mdot x "
        f"{grid['table_f_values'].size} f x "
        f"{energy_edges_kev.size - 1} energy bins"
    )
    print(f"Fixed luminosity distance: {distance_mpc:g} Mpc")
    return output


def inspect_table(args: argparse.Namespace) -> None:
    """Check the basic OGIP table structure and print a compact summary."""

    from astropy.io import fits

    path = Path(args.table)
    with fits.open(path, checksum=True) as hdus:
        expected = ["PRIMARY", "PARAMETERS", "ENERGIES", "SPECTRA"]
        actual = [hdu.name for hdu in hdus]
        if actual != expected:
            raise ValueError(f"Expected HDUs {expected}; found {actual}.")
        if hdus[0].header.get("HDUCLAS1") != "XSPEC TABLE MODEL":
            raise ValueError("The primary HDU is not an XSPEC table model.")
        parameters = hdus["PARAMETERS"].data
        energies = hdus["ENERGIES"].data
        spectra = hdus["SPECTRA"].data
        n_expected = int(np.prod(parameters["NUMBVALS"]))
        if len(spectra) != n_expected:
            raise ValueError(
                f"Expected {n_expected} spectra from the parameter axes; "
                f"found {len(spectra)}."
            )
        if spectra["INTPSPEC"].shape[1] != len(energies):
            raise ValueError("Spectrum and energy-bin lengths do not match.")
        if not np.all(np.isfinite(spectra["INTPSPEC"])):
            raise ValueError("The table contains non-finite fluxes.")

        print(f"File: {path.resolve()}")
        print(f"Model: {hdus[0].header['MODLNAME']}")
        for row in parameters:
            print(
                f"Parameter {row['NAME'].strip()}: {row['NUMBVALS']} values, "
                f"{row['VALUE'][0]:.8g} to {row['VALUE'][-1]:.8g}"
            )
        print(
            f"Energy bins: {len(energies)}, "
            f"{energies['ENERG_LO'][0]:.8g} to "
            f"{energies['ENERG_HI'][-1]:.8g} keV"
        )
        print(f"Spectra: {len(spectra)}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate the disc-corona spectral grid and XSPEC table."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    grid = subparsers.add_parser(
        "grid", help="Generate or resume the spectral-luminosity grid."
    )
    grid.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/disk_corona_grid.npz"),
        help="Checkpoint/output NPZ file.",
    )
    grid.add_argument("--mdot-min", type=float, default=1.0e-2)
    grid.add_argument("--mdot-max", type=float, default=1.0e1)
    grid.add_argument("--n-mdot", type=int, default=31)
    grid.add_argument("--f-min", type=float, default=0.0)
    grid.add_argument("--f-max", type=float, default=0.7)
    grid.add_argument("--n-f", type=int, default=15)
    grid.add_argument(
        "--f-zero-floor",
        type=float,
        default=1.0e-3,
        help="Calculation value used for a table coordinate of f=0.",
    )
    grid.add_argument("--black-hole-mass", type=float, default=10**6.3)
    grid.add_argument("--distance-mpc", type=float, default=130.0)
    grid.add_argument(
        "--radius-max-rg",
        type=float,
        default=100.0,
        help="Outer disc/corona radius in gravitational radii (default: 100).",
    )
    grid.add_argument("--n-radius", type=int, default=300)
    grid.add_argument("--n-frequency", type=int, default=300)
    grid.add_argument(
        "--skip-bremsstrahlung",
        action="store_true",
        help="Omit bremsstrahlung (for quick tests, not the published model).",
    )
    grid.add_argument(
        "--model-progress",
        action="store_true",
        help="Print progress inside each radial model calculation.",
    )
    grid.set_defaults(function=generate_grid)

    table_parser = subparsers.add_parser(
        "table", help="Convert a completed grid to an XSPEC table model."
    )
    table_parser.add_argument("--grid", type=Path, required=True)
    table_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/disk_corona.mod"),
    )
    table_parser.add_argument("--model-name", default="disk_corona")
    table_parser.add_argument(
        "--distance-mpc",
        type=float,
        default=None,
        help="Override the distance stored in the grid metadata.",
    )
    table_parser.add_argument(
        "--backend",
        choices=("astropy", "heasp"),
        default="astropy",
        help="FITS writing backend (default: astropy).",
    )
    table_parser.set_defaults(function=create_table)

    inspect_parser = subparsers.add_parser(
        "inspect", help="Validate and summarize an XSPEC table model."
    )
    inspect_parser.add_argument("table", type=Path)
    inspect_parser.set_defaults(function=inspect_table)
    return parser


def main() -> None:
    """Command-line entry point."""

    args = _build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
