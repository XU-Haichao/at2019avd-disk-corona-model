"""Steady-state disc-corona model used for AT 2019avd.

This module computes the radial structure and intrinsic spectrum of the
plane-parallel ("sandwich") disc-corona model described in:

    Xu et al., "A Disk-Corona Model for the X-ray Variability and Spectral
    Evolution of the TDE Candidate AT 2019avd", MNRAS.

The implementation follows the code used to construct the XSPEC table model
for the paper.  It contains no observational data or source-specific fitting
workflow.  The public interface is intentionally small:

    config = ModelConfig()
    model = DiskCoronaModel(config)
    result = model.run(mdot=0.1, coronal_fraction=0.2)

All internal calculations use cgs units.  Frequencies are in Hz, radii are
reported in both cm and gravitational radii, temperatures are in K, and
spectral luminosities are in erg s^-1 Hz^-1.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from math import factorial
from pathlib import Path

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.integrate import quad
from scipy.optimize import root
from scipy.special import kn


# Physical constants in cgs units.
C_LIGHT = const.c.cgs.value
K_BOLTZMANN = const.k_B.cgs.value
M_PROTON = const.m_p.cgs.value
M_ELECTRON = const.m_e.cgs.value
G_GRAVITATIONAL = const.G.cgs.value
SIGMA_THOMSON = const.sigma_T.cgs.value
SIGMA_STEFAN_BOLTZMANN = const.sigma_sb.cgs.value
M_SUN = const.M_sun.cgs.value
PLANCK = const.h.cgs.value
FINE_STRUCTURE = const.alpha.value
ERG_PER_EV = (1.0 * u.eV).to_value("erg")
CM_PER_MPC = (1.0 * u.Mpc).to_value("cm")


@dataclass(frozen=True)
class ModelConfig:
    """Physical assumptions and numerical grids.

    Defaults reproduce the setup used to generate the AT 2019avd XSPEC table
    model.  ``mdot`` itself is supplied when calling :meth:`run` and is defined
    through ``Mdot_Edd = L_Edd / (radiative_efficiency * c^2)``.
    """

    black_hole_mass_msun: float = 10**6.3
    distance_mpc: float = 130.0
    radiative_efficiency: float = 0.1

    radius_min_rg: float = 6.01
    radius_max_rg: float = 100.0
    n_radius: int = 300

    frequency_min_hz: float = 1.0e12
    frequency_max_hz: float = 1.0e21
    n_frequency: int = 300

    albedo: float = 0.2
    direct_electron_heating_fraction: float = 0.5
    magnetic_to_gas_pressure_ratio: float = 1.0
    ion_temperature_virial_fraction: float = 0.9
    coulomb_logarithm: float = 20.0
    compton_scattering_orders: int = 7
    root_solver_factor: float = 1.0e-5
    residual_warning_threshold: float = 1.0e-4

    def __post_init__(self) -> None:
        if self.black_hole_mass_msun <= 0:
            raise ValueError("black_hole_mass_msun must be positive.")
        if self.distance_mpc <= 0:
            raise ValueError("distance_mpc must be positive.")
        if not 0 < self.radiative_efficiency <= 1:
            raise ValueError("radiative_efficiency must lie in (0, 1].")
        if not 6.0 < self.radius_min_rg < self.radius_max_rg:
            raise ValueError(
                "Require 6 < radius_min_rg < radius_max_rg for this model."
            )
        if self.n_radius < 3:
            raise ValueError("n_radius must be at least 3.")
        if not 0 < self.frequency_min_hz < self.frequency_max_hz:
            raise ValueError("Require 0 < frequency_min_hz < frequency_max_hz.")
        if self.n_frequency < 3:
            raise ValueError("n_frequency must be at least 3.")
        if not 0 <= self.albedo <= 1:
            raise ValueError("albedo must lie in [0, 1].")
        if not 0 <= self.direct_electron_heating_fraction < 1:
            raise ValueError("direct_electron_heating_fraction must lie in [0, 1).")
        if self.magnetic_to_gas_pressure_ratio < 0:
            raise ValueError("magnetic_to_gas_pressure_ratio cannot be negative.")
        if self.ion_temperature_virial_fraction <= 0:
            raise ValueError("ion_temperature_virial_fraction must be positive.")
        if self.coulomb_logarithm <= 0:
            raise ValueError("coulomb_logarithm must be positive.")
        if self.compton_scattering_orders < 1:
            raise ValueError("compton_scattering_orders must be at least 1.")


@dataclass(frozen=True)
class StructureResult:
    """Radial solution of the disc and corona."""

    radius_rg: np.ndarray
    radius_cm: np.ndarray
    ion_temperature_k: np.ndarray
    electron_temperature_k: np.ndarray
    disc_temperature_k: np.ndarray
    optical_depth: np.ndarray
    electron_density_cm3: np.ndarray
    scale_height_cm: np.ndarray
    residual_norm: np.ndarray


@dataclass(frozen=True)
class SpectrumResult:
    """Intrinsic, one-sided spectral luminosity components."""

    frequency_hz: np.ndarray
    energy_kev: np.ndarray
    disc_lnu: np.ndarray
    compton_lnu: np.ndarray
    bremsstrahlung_lnu: np.ndarray
    total_lnu: np.ndarray

    @property
    def nu_lnu(self) -> np.ndarray:
        """Return the total ``nu L_nu`` spectrum in erg s^-1."""

        return self.frequency_hz * self.total_lnu


@dataclass(frozen=True)
class ModelResult:
    """Complete model output for one pair of ``mdot`` and ``f``."""

    mdot: float
    coronal_fraction: float
    eddington_luminosity_erg_s: float
    structure: StructureResult
    spectrum: SpectrumResult
    config: ModelConfig

    def save_npz(self, filename: str | Path) -> Path:
        """Save all arrays and model metadata to a compressed NumPy archive."""

        output = Path(filename)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            mdot=self.mdot,
            coronal_fraction=self.coronal_fraction,
            eddington_luminosity_erg_s=self.eddington_luminosity_erg_s,
            radius_rg=self.structure.radius_rg,
            radius_cm=self.structure.radius_cm,
            ion_temperature_k=self.structure.ion_temperature_k,
            electron_temperature_k=self.structure.electron_temperature_k,
            disc_temperature_k=self.structure.disc_temperature_k,
            optical_depth=self.structure.optical_depth,
            electron_density_cm3=self.structure.electron_density_cm3,
            scale_height_cm=self.structure.scale_height_cm,
            residual_norm=self.structure.residual_norm,
            frequency_hz=self.spectrum.frequency_hz,
            energy_kev=self.spectrum.energy_kev,
            disc_lnu=self.spectrum.disc_lnu,
            compton_lnu=self.spectrum.compton_lnu,
            bremsstrahlung_lnu=self.spectrum.bremsstrahlung_lnu,
            total_lnu=self.spectrum.total_lnu,
            config_json=json.dumps(asdict(self.config), sort_keys=True),
        )
        return output


class DiskCoronaModel:
    """Numerical solver for the steady-state disc-corona model."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()

        self.black_hole_mass_g = self.config.black_hole_mass_msun * M_SUN
        self.gravitational_radius_cm = (
            G_GRAVITATIONAL * self.black_hole_mass_g / C_LIGHT**2
        )
        self.eddington_luminosity_erg_s = (
            4.0
            * np.pi
            * G_GRAVITATIONAL
            * self.black_hole_mass_g
            * M_PROTON
            * C_LIGHT
            / SIGMA_THOMSON
        )
        self.eddington_accretion_rate_g_s = (
            self.eddington_luminosity_erg_s
            / self.config.radiative_efficiency
            / C_LIGHT**2
        )

        self.radius_rg = np.geomspace(
            self.config.radius_min_rg,
            self.config.radius_max_rg,
            self.config.n_radius,
        )
        self.radius_cm = self.radius_rg * self.gravitational_radius_cm
        self.dlog_radius = np.log(self.radius_cm[1] / self.radius_cm[0])

        self.frequency_hz = np.geomspace(
            self.config.frequency_min_hz,
            self.config.frequency_max_hz,
            self.config.n_frequency,
        )
        self.dlog_frequency = np.log(self.frequency_hz[1] / self.frequency_hz[0])

        virial_temperature = (
            G_GRAVITATIONAL
            * self.black_hole_mass_g
            * M_PROTON
            / (3.0 * K_BOLTZMANN * self.radius_cm)
        )
        self.ion_temperature_k = (
            self.config.ion_temperature_virial_fraction * virial_temperature
        )

    def scale_height(
        self,
        ion_temperature_k: float | np.ndarray,
        electron_temperature_k: float | np.ndarray,
        radius_cm: float | np.ndarray,
    ) -> float | np.ndarray:
        """Return the coronal scale height in cm."""

        gas_term = K_BOLTZMANN * ion_temperature_k / (
            1.23 * M_PROTON
        ) + K_BOLTZMANN * electron_temperature_k / (1.14 * M_PROTON)
        sound_speed = np.sqrt(
            gas_term * (1.0 + self.config.magnetic_to_gas_pressure_ratio)
        )
        omega_kepler = np.sqrt(G_GRAVITATIONAL * self.black_hole_mass_g / radius_cm**3)
        return sound_speed / omega_kepler

    def electron_density(
        self,
        ion_temperature_k: float | np.ndarray,
        electron_temperature_k: float | np.ndarray,
        radius_cm: float | np.ndarray,
        optical_depth: float | np.ndarray,
    ) -> float | np.ndarray:
        """Return the electron number density in cm^-3."""

        height = self.scale_height(ion_temperature_k, electron_temperature_k, radius_cm)
        return optical_depth / (SIGMA_THOMSON * height)

    def _compton_cooling(
        self,
        disc_temperature_k: float,
        electron_temperature_k: float,
        optical_depth: float,
    ) -> float:
        theta_e = K_BOLTZMANN * electron_temperature_k / (M_ELECTRON * C_LIGHT**2)
        seed_energy = (
            2.82 * K_BOLTZMANN * disc_temperature_k / (M_ELECTRON * C_LIGHT**2)
        )

        if theta_e < 0.003:
            amplification = 1.0 + 4.0 * theta_e + 16.0 * theta_e**2
        else:
            amplification = (
                1.0
                + (4.0 * theta_e - 3.0 * (1.0 + 42.0 * theta_e**2) * seed_energy)
                * kn(1, 1.0 / theta_e)
                / kn(2, 1.0 / theta_e)
                + 16.0 * theta_e**2
            )

        eta = sum(
            np.exp(-optical_depth)
            * (amplification * optical_depth) ** order
            / factorial(order)
            for order in range(self.config.compton_scattering_orders)
        )
        return (eta - 1.0) * SIGMA_STEFAN_BOLTZMANN * disc_temperature_k**4

    def _coulomb_heating(
        self,
        electron_temperature_k: float,
        ion_temperature_k: float,
        electron_density_cm3: float,
        ion_density_cm3: float,
        charge: int,
        mass_number: int,
    ) -> float:
        theta_e = K_BOLTZMANN * electron_temperature_k / (M_ELECTRON * C_LIGHT**2)
        theta_i = (
            K_BOLTZMANN * ion_temperature_k / (M_PROTON * C_LIGHT**2 * mass_number)
        )
        mass_ratio = M_PROTON * mass_number / M_ELECTRON
        x = 1.0 / theta_e + 1.0 / theta_i
        y = 1.0 / theta_e
        z = 1.0 / theta_i

        if theta_i < 0.003:
            if theta_e < 0.003:
                temperature_factor = (
                    np.sqrt(2.0 / np.pi)
                    * (theta_i - theta_e / mass_ratio)
                    * np.sqrt(y * z)
                    * (
                        (2.0 * (theta_e + theta_i) ** 2 + 1.0)
                        / ((theta_e + theta_i) * np.sqrt(x))
                        + 2.0 / np.sqrt(x)
                    )
                )
            else:
                temperature_factor = (
                    (theta_i - theta_e / mass_ratio)
                    / kn(2, y)
                    * np.exp(z - x)
                    * np.sqrt(z)
                    * (
                        (2.0 * (theta_e + theta_i) ** 2 + 1.0)
                        / ((theta_e + theta_i) * np.sqrt(x))
                        + 2.0 / np.sqrt(x)
                    )
                )
        else:
            temperature_factor = (
                (theta_i - theta_e / mass_ratio)
                / (kn(2, y) * kn(2, z))
                * (
                    (2.0 * (theta_e + theta_i) ** 2 + 1.0)
                    / (theta_e + theta_i)
                    * kn(1, x)
                    + 2.0 * kn(0, x)
                )
            )

        return (
            1.5
            * M_ELECTRON
            * C_LIGHT**2
            * charge**2
            * electron_density_cm3
            * ion_density_cm3
            * SIGMA_THOMSON
            * C_LIGHT
            * self.config.coulomb_logarithm
            * temperature_factor
        )

    def _energy_transfer(
        self,
        ion_temperature_k: float,
        electron_temperature_k: float,
        radius_cm: float,
        optical_depth: float,
    ) -> float:
        electron_density = self.electron_density(
            ion_temperature_k,
            electron_temperature_k,
            radius_cm,
            optical_depth,
        )
        height = self.scale_height(ion_temperature_k, electron_temperature_k, radius_cm)
        hydrogen = self._coulomb_heating(
            electron_temperature_k,
            ion_temperature_k,
            electron_density,
            (12.0 / 14.0) * electron_density,
            charge=1,
            mass_number=1,
        )
        helium = self._coulomb_heating(
            electron_temperature_k,
            ion_temperature_k,
            electron_density,
            (1.0 / 14.0) * electron_density,
            charge=2,
            mass_number=4,
        )
        return (hydrogen + helium) * height

    def _balance_equations(
        self,
        variables: np.ndarray,
        ion_temperature_k: float,
        radius_cm: float,
        accretion_rate_g_s: float,
        coronal_fraction: float,
    ) -> np.ndarray:
        electron_temperature_k, disc_temperature_k, optical_depth = variables
        radius_rg = radius_cm / self.gravitational_radius_cm

        dissipated_flux = (
            3.0
            / (8.0 * np.pi)
            * G_GRAVITATIONAL
            * self.black_hole_mass_g
            * accretion_rate_g_s
            / radius_cm**3
            * (1.0 - np.sqrt(6.0 / radius_rg))
        )
        disc_flux = SIGMA_STEFAN_BOLTZMANN * disc_temperature_k**4

        electron_density = self.electron_density(
            ion_temperature_k,
            electron_temperature_k,
            radius_cm,
            optical_depth,
        )
        height = self.scale_height(ion_temperature_k, electron_temperature_k, radius_cm)
        bremsstrahlung_cooling = (
            1.4e-27
            * np.sqrt(electron_temperature_k)
            * electron_density**2
            * (12.0 / 14.0 + 4.0 / 14.0)
            * 1.15
            * height
        )
        coronal_cooling = (
            self._compton_cooling(
                disc_temperature_k,
                electron_temperature_k,
                optical_depth,
            )
            + bremsstrahlung_cooling
        )
        ion_electron_transfer = self._energy_transfer(
            ion_temperature_k,
            electron_temperature_k,
            radius_cm,
            optical_depth,
        )

        return np.array(
            [
                (
                    dissipated_flux
                    - disc_flux
                    - coronal_cooling
                    + 0.5 * (1.0 - self.config.albedo) * coronal_cooling
                )
                / dissipated_flux,
                (
                    (1.0 - self.config.direct_electron_heating_fraction)
                    * coronal_cooling
                    - ion_electron_transfer
                )
                / coronal_cooling,
                (coronal_fraction * dissipated_flux - coronal_cooling)
                / (dissipated_flux * coronal_fraction),
            ]
        )

    @staticmethod
    def _show_progress(label: str, index: int, total: int) -> None:
        stride = max(1, total // 10)
        if index == 0 or (index + 1) % stride == 0 or index + 1 == total:
            print(f"{label}: {index + 1}/{total}")

    def solve_structure(
        self,
        mdot: float,
        coronal_fraction: float,
        *,
        progress: bool = False,
    ) -> StructureResult:
        """Solve the radial disc and corona structure.

        Parameters
        ----------
        mdot
            Dimensionless accretion rate in units of ``Mdot_Edd``.
        coronal_fraction
            Fraction ``f`` of locally dissipated power released in the corona.
            It must be non-zero because ``f`` appears in a normalized residual.
        progress
            Print coarse progress updates when ``True``.
        """

        if mdot <= 0:
            raise ValueError("mdot must be positive.")
        if not 0 < coronal_fraction <= 1:
            raise ValueError("coronal_fraction must lie in (0, 1].")

        accretion_rate = mdot * self.eddington_accretion_rate_g_s
        electron_temperature = np.zeros(self.config.n_radius)
        disc_temperature = np.zeros(self.config.n_radius)
        optical_depth = np.zeros(self.config.n_radius)
        residual_norm = np.zeros(self.config.n_radius)

        for index, (ion_temperature, radius) in enumerate(
            zip(self.ion_temperature_k, self.radius_cm, strict=True)
        ):
            if index == 0:
                initial_guess = np.array([1.0e9, 4.0e5, 0.4])
            elif index == 1:
                initial_guess = np.array(
                    [
                        electron_temperature[index - 1],
                        disc_temperature[index - 1],
                        optical_depth[index - 1],
                    ]
                )
            else:
                initial_guess = np.array(
                    [
                        electron_temperature[index - 1] ** 2
                        / electron_temperature[index - 2],
                        disc_temperature[index - 1] ** 2 / disc_temperature[index - 2],
                        optical_depth[index - 1] ** 2 / optical_depth[index - 2],
                    ]
                )

            solution = root(
                self._balance_equations,
                initial_guess,
                args=(
                    ion_temperature,
                    radius,
                    accretion_rate,
                    coronal_fraction,
                ),
                method="lm",
                options={"factor": self.config.root_solver_factor},
            )
            (
                electron_temperature[index],
                disc_temperature[index],
                optical_depth[index],
            ) = solution.x
            residual_norm[index] = np.max(
                np.abs(
                    self._balance_equations(
                        solution.x,
                        ion_temperature,
                        radius,
                        accretion_rate,
                        coronal_fraction,
                    )
                )
            )
            if progress:
                self._show_progress("Structure", index, self.config.n_radius)

        physical = (
            np.isfinite(electron_temperature)
            & np.isfinite(disc_temperature)
            & np.isfinite(optical_depth)
            & (electron_temperature > 0)
            & (disc_temperature > 0)
            & (optical_depth > 0)
        )
        if not np.all(physical):
            bad = np.flatnonzero(~physical)
            raise RuntimeError(
                "The structure solver produced non-physical values at radial "
                f"indices {bad.tolist()}."
            )

        worst_residual = float(np.max(residual_norm))
        if worst_residual > self.config.residual_warning_threshold:
            warnings.warn(
                "The largest normalized balance residual is "
                f"{worst_residual:.3e}, above the configured threshold "
                f"{self.config.residual_warning_threshold:.3e}.",
                RuntimeWarning,
                stacklevel=2,
            )

        height = self.scale_height(
            self.ion_temperature_k,
            electron_temperature,
            self.radius_cm,
        )
        density = optical_depth / (SIGMA_THOMSON * height)

        return StructureResult(
            radius_rg=self.radius_rg.copy(),
            radius_cm=self.radius_cm.copy(),
            ion_temperature_k=self.ion_temperature_k.copy(),
            electron_temperature_k=electron_temperature,
            disc_temperature_k=disc_temperature,
            optical_depth=optical_depth,
            electron_density_cm3=density,
            scale_height_cm=height,
            residual_norm=residual_norm,
        )

    @staticmethod
    def _blackbody_intensity(
        temperature_k: float, frequency_hz: np.ndarray
    ) -> np.ndarray:
        exponent = PLANCK * frequency_hz / (K_BOLTZMANN * temperature_k)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return 2.0 * PLANCK * frequency_hz**3 / C_LIGHT**2 / np.expm1(exponent)

    @staticmethod
    def _color_corrected_disc_flux(
        temperature_k: float, frequency_hz: np.ndarray
    ) -> np.ndarray:
        hardening_limit = 2.3
        transition_width_hz = 5.0e15
        transition_frequency_hz = 5.0e15
        peak_frequency_hz = 2.82 * K_BOLTZMANN * temperature_k / PLANCK
        hardening = hardening_limit - (hardening_limit - 1.0) * (
            1.0 + np.exp(-transition_frequency_hz / transition_width_hz)
        ) / (
            1.0
            + np.exp(
                (peak_frequency_hz - transition_frequency_hz) / transition_width_hz
            )
        )
        exponent = PLANCK * frequency_hz / (K_BOLTZMANN * temperature_k * hardening)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            return (
                2.0
                * np.pi
                * PLANCK
                * frequency_hz**3
                / C_LIGHT**2
                / hardening**4
                / np.expm1(exponent)
            )

    @staticmethod
    def _maxwell_juttner_distribution(lorentz_factor: float, theta_e: float) -> float:
        beta = np.sqrt(1.0 - 1.0 / lorentz_factor**2)
        if theta_e > 0.003:
            normalization = 1.0 / (theta_e * kn(2, 1.0 / theta_e))
            exponential = np.exp(-lorentz_factor / theta_e)
        else:
            normalization = (
                np.sqrt(2.0 / np.pi)
                * (
                    1.0
                    - 15.0 / 8.0 * theta_e
                    + 345.0 / 128.0 * theta_e**2
                    - 3285.0 / 1024.0 * theta_e**3
                )
                / theta_e**1.5
            )
            exponential = np.exp(-(lorentz_factor - 1.0) / theta_e)
        return normalization * lorentz_factor**2 * beta * exponential

    def _single_compton_scattering(
        self,
        incident_flux: np.ndarray,
        electron_temperature_k: float,
    ) -> np.ndarray:
        theta_e = K_BOLTZMANN * electron_temperature_k / (M_ELECTRON * C_LIGHT**2)
        seed_energy = PLANCK * self.frequency_hz / (M_ELECTRON * C_LIGHT**2)
        shifted_energy = np.zeros_like(seed_energy)

        # The high-frequency seed spectrum eventually underflows to zero.
        # Continue the shifted energy grid geometrically in that region so
        # that np.interp always receives a monotonic x-coordinate.  This is
        # also the treatment used to construct the spectra in the paper.
        for index, energy in enumerate(seed_energy):
            if incident_flux[index] == 0.0:
                if index == 0:
                    shifted_energy[index] = energy
                else:
                    shifted_energy[index] = (
                        shifted_energy[index - 1]
                        * self.frequency_hz[index]
                        / self.frequency_hz[index - 1]
                    )
                continue

            if theta_e < 0.003:
                amplification = (
                    1.0
                    + (4.0 * theta_e - 3.0 * (1.0 + 42.0 * theta_e**2) * energy)
                    + 16.0 * theta_e**2
                    - 3.0 * theta_e * (11.0 + 168.0 * theta_e**2) * energy
                )
            else:
                amplification = (
                    1.0
                    + (4.0 * theta_e - 3.0 * (1.0 + 42.0 * theta_e**2) * energy)
                    * kn(1, 1.0 / theta_e)
                    / kn(2, 1.0 / theta_e)
                    + 16.0 * theta_e**2
                    - 3.0 * theta_e * (11.0 + 168.0 * theta_e**2) * energy
                )
            shifted_energy[index] = amplification * energy

        return np.interp(seed_energy, shifted_energy, incident_flux)

    def _comptonized_flux(
        self,
        seed_flux: np.ndarray,
        electron_temperature_k: float,
        optical_depth: float,
    ) -> np.ndarray:
        total = np.zeros_like(seed_flux)
        scattered = seed_flux.copy()
        order_factorial = 1
        for order in range(1, self.config.compton_scattering_orders + 1):
            scattered = self._single_compton_scattering(
                scattered, electron_temperature_k
            )
            order_factorial *= order
            total += (
                scattered
                * optical_depth**order
                / order_factorial
                * np.exp(-optical_depth)
            )
        return total

    @staticmethod
    def _bethe_heitler_cross_section(
        charge: int,
        lorentz_factor: float,
        photon_energy: float,
    ) -> float:
        momentum_initial = np.sqrt(lorentz_factor**2 - 1.0)
        lorentz_final = lorentz_factor - photon_energy
        momentum_final = np.sqrt(lorentz_final**2 - 1.0)

        reference_cross_section = (
            3.0 / (8.0 * np.pi) * charge**2 * FINE_STRUCTURE * SIGMA_THOMSON
        )
        logarithmic_energy = 2.0 * np.log(
            (lorentz_factor * lorentz_final + momentum_initial * momentum_final - 1.0)
            / photon_energy
        )
        epsilon_initial = np.log(
            (lorentz_factor + momentum_initial) / (lorentz_factor - momentum_initial)
        )
        epsilon_final = np.log(
            (lorentz_final + momentum_final) / (lorentz_final - momentum_final)
        )

        term_1 = (
            4.0 / 3.0
            - 2.0
            * lorentz_factor
            * lorentz_final
            * (momentum_initial**2 + momentum_final**2)
            / (momentum_initial**2 * momentum_final**2)
            + (
                epsilon_initial * lorentz_final / momentum_initial**3
                + epsilon_final * lorentz_factor / momentum_final**3
                - epsilon_initial * epsilon_final / (momentum_initial * momentum_final)
            )
        )
        term_2 = (
            8.0
            / 3.0
            * lorentz_factor
            * lorentz_final
            / (momentum_initial * momentum_final)
            + photon_energy**2
            / (momentum_initial**3 * momentum_final**3)
            * (
                lorentz_factor**2 * lorentz_final**2
                + momentum_initial**2 * momentum_final**2
            )
        ) * logarithmic_energy
        term_3 = (
            photon_energy
            / (2.0 * momentum_initial * momentum_final)
            * (
                (lorentz_factor * lorentz_final + momentum_initial**2)
                / momentum_initial**3
                * epsilon_initial
                - (lorentz_factor * lorentz_final + momentum_final**2)
                / momentum_final**3
                * epsilon_final
                + 2.0
                * photon_energy
                * lorentz_factor
                * lorentz_final
                / (momentum_initial**2 * momentum_final**2)
            )
            * logarithmic_energy
        )
        return (
            reference_cross_section
            / photon_energy
            * momentum_final
            / momentum_initial
            * (term_1 + term_2 + term_3)
        )

    def _bremsstrahlung_integrand(
        self,
        lorentz_factor: float,
        theta_e: float,
        photon_energy: float,
        charge: int,
    ) -> float:
        beta = np.sqrt(1.0 - 1.0 / lorentz_factor**2)
        return (
            C_LIGHT
            * self._bethe_heitler_cross_section(charge, lorentz_factor, photon_energy)
            * beta
            * self._maxwell_juttner_distribution(lorentz_factor, theta_e)
        )

    def _bremsstrahlung_emissivity(
        self,
        electron_temperature_k: float,
        electron_density_cm3: float,
        ion_density_cm3: float,
        charge: int,
    ) -> np.ndarray:
        theta_e = K_BOLTZMANN * electron_temperature_k / (M_ELECTRON * C_LIGHT**2)
        photon_energy = PLANCK * self.frequency_hz / (M_ELECTRON * C_LIGHT**2)
        integral = np.zeros_like(self.frequency_hz)

        for index, energy in enumerate(photon_energy):
            lower = 1.0 + energy
            upper = max(1.0 + 10.0 * energy, 1.0 + 30.0 * theta_e)
            integral[index] = quad(
                self._bremsstrahlung_integrand,
                lower,
                upper,
                args=(theta_e, energy, charge),
            )[0]

        return (
            integral
            * electron_density_cm3
            * ion_density_cm3
            * PLANCK
            * self.frequency_hz
            * PLANCK
            / (M_ELECTRON * C_LIGHT**2)
        )

    def _bremsstrahlung_flux(
        self,
        ion_temperature_k: float,
        electron_temperature_k: float,
        radius_cm: float,
        optical_depth: float,
    ) -> np.ndarray:
        electron_density = self.electron_density(
            ion_temperature_k,
            electron_temperature_k,
            radius_cm,
            optical_depth,
        )
        blackbody = self._blackbody_intensity(electron_temperature_k, self.frequency_hz)
        emissivity = self._bremsstrahlung_emissivity(
            electron_temperature_k,
            electron_density,
            (12.0 / 14.0) * electron_density,
            charge=1,
        ) + self._bremsstrahlung_emissivity(
            electron_temperature_k,
            electron_density,
            (1.0 / 14.0) * electron_density,
            charge=2,
        )
        # At the extreme high-frequency end, both the thermal emissivity and
        # the Planck function can underflow to exactly zero.  Their direct
        # ratio would then be NaN even though the representable emergent flux
        # is zero.  Restrict the division to frequencies where the Planck
        # function is non-zero and retain the correct zero-flux limit outside
        # that range.
        absorption = np.zeros_like(emissivity)
        np.divide(
            emissivity,
            4.0 * np.pi * blackbody,
            out=absorption,
            where=blackbody > 0.0,
        )
        optical_depth_frequency = (
            np.sqrt(np.pi)
            / 2.0
            * absorption
            * self.scale_height(ion_temperature_k, electron_temperature_k, radius_cm)
        )
        z = 2.0 * np.sqrt(3.0) * optical_depth_frequency
        escape_factor = -np.expm1(-z)
        small = z < 1.0e-15
        escape_factor[small] = z[small]
        return 2.0 * np.pi / np.sqrt(3.0) * blackbody * escape_factor

    def calculate_spectrum(
        self,
        structure: StructureResult,
        *,
        include_bremsstrahlung: bool = True,
        progress: bool = False,
    ) -> SpectrumResult:
        """Integrate the disc, Compton, and bremsstrahlung spectra over radius."""

        if len(structure.radius_rg) != self.config.n_radius:
            raise ValueError("The structure grid does not match this model.")

        disc_lnu = np.zeros(self.config.n_frequency)
        compton_lnu = np.zeros(self.config.n_frequency)
        bremsstrahlung_lnu = np.zeros(self.config.n_frequency)

        rows = zip(
            structure.radius_cm,
            structure.ion_temperature_k,
            structure.electron_temperature_k,
            structure.disc_temperature_k,
            structure.optical_depth,
            strict=True,
        )
        for index, (
            radius,
            ion_temperature,
            electron_temperature,
            disc_temperature,
            optical_depth,
        ) in enumerate(rows):
            seed_flux = self._color_corrected_disc_flux(
                disc_temperature, self.frequency_hz
            )
            annulus_area = 2.0 * np.pi * radius**2 * self.dlog_radius

            disc_lnu += seed_flux * np.exp(-optical_depth) * annulus_area
            compton_lnu += (
                self._comptonized_flux(seed_flux, electron_temperature, optical_depth)
                * annulus_area
                * (1.0 + self.config.albedo)
                / 2.0
            )
            if include_bremsstrahlung:
                bremsstrahlung_lnu += (
                    self._bremsstrahlung_flux(
                        ion_temperature,
                        electron_temperature,
                        radius,
                        optical_depth,
                    )
                    * annulus_area
                )
            if progress:
                self._show_progress("Spectrum", index, self.config.n_radius)

        total_lnu = disc_lnu + compton_lnu + bremsstrahlung_lnu
        energy_kev = PLANCK * self.frequency_hz / (1.0e3 * ERG_PER_EV)
        return SpectrumResult(
            frequency_hz=self.frequency_hz.copy(),
            energy_kev=energy_kev,
            disc_lnu=disc_lnu,
            compton_lnu=compton_lnu,
            bremsstrahlung_lnu=bremsstrahlung_lnu,
            total_lnu=total_lnu,
        )

    def run(
        self,
        mdot: float,
        coronal_fraction: float,
        *,
        include_bremsstrahlung: bool = True,
        progress: bool = False,
    ) -> ModelResult:
        """Compute the radial structure and spectrum for one parameter pair."""

        structure = self.solve_structure(mdot, coronal_fraction, progress=progress)
        spectrum = self.calculate_spectrum(
            structure,
            include_bremsstrahlung=include_bremsstrahlung,
            progress=progress,
        )
        return ModelResult(
            mdot=mdot,
            coronal_fraction=coronal_fraction,
            eddington_luminosity_erg_s=self.eddington_luminosity_erg_s,
            structure=structure,
            spectrum=spectrum,
            config=self.config,
        )

    def bolometric_luminosity(self, spectrum: SpectrumResult) -> float:
        """Integrate ``L_nu`` over the model frequency grid."""

        return float(
            np.sum(spectrum.total_lnu * spectrum.frequency_hz * self.dlog_frequency)
        )

    def band_luminosity(
        self,
        spectrum: SpectrumResult,
        energy_min_kev: float,
        energy_max_kev: float,
    ) -> float:
        """Integrate the luminosity in an observed-energy band."""

        if not 0 < energy_min_kev < energy_max_kev:
            raise ValueError("Require 0 < energy_min_kev < energy_max_kev.")
        selected = (spectrum.energy_kev >= energy_min_kev) & (
            spectrum.energy_kev <= energy_max_kev
        )
        if not np.any(selected):
            raise ValueError("The requested band lies outside the model grid.")
        return float(
            np.sum(
                spectrum.total_lnu[selected]
                * spectrum.frequency_hz[selected]
                * self.dlog_frequency
            )
        )


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute one AT 2019avd disc-corona model spectrum."
    )
    parser.add_argument(
        "--mdot",
        type=float,
        default=0.1,
        help="Dimensionless accretion rate (default: 0.1).",
    )
    parser.add_argument(
        "--coronal-fraction",
        type=float,
        default=0.2,
        help="Fraction f of dissipated power released in the corona (default: 0.2).",
    )
    parser.add_argument(
        "--black-hole-mass",
        type=float,
        default=10**6.3,
        help="Black-hole mass in solar masses (default: 10^6.3).",
    )
    parser.add_argument(
        "--radius-max-rg",
        type=float,
        default=100.0,
        help="Outer disc/corona radius in gravitational radii (default: 100).",
    )
    parser.add_argument(
        "--n-radius",
        type=int,
        default=300,
        help="Number of radial grid points (default: 300).",
    )
    parser.add_argument(
        "--n-frequency",
        type=int,
        default=300,
        help="Number of frequency grid points (default: 300).",
    )
    parser.add_argument(
        "--skip-bremsstrahlung",
        action="store_true",
        help="Skip the expensive bremsstrahlung calculation.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("disk_corona_result.npz"),
        help="Output NPZ file (default: disk_corona_result.npz).",
    )
    return parser


def main() -> None:
    """Command-line entry point."""

    args = _build_argument_parser().parse_args()
    config = ModelConfig(
        black_hole_mass_msun=args.black_hole_mass,
        radius_max_rg=args.radius_max_rg,
        n_radius=args.n_radius,
        n_frequency=args.n_frequency,
    )
    model = DiskCoronaModel(config)
    result = model.run(
        args.mdot,
        args.coronal_fraction,
        include_bremsstrahlung=not args.skip_bremsstrahlung,
        progress=True,
    )
    output = result.save_npz(args.output)
    bolometric = model.bolometric_luminosity(result.spectrum)
    xray = model.band_luminosity(result.spectrum, 0.3, 2.0)

    print(f"Saved: {output.resolve()}")
    print("L_bol / L_Edd = " f"{bolometric / result.eddington_luminosity_erg_s:.6g}")
    print("L_0.3-2keV / L_Edd = " f"{xray / result.eddington_luminosity_erg_s:.6g}")


if __name__ == "__main__":
    main()
