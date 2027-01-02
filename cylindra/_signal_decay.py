"""Decay of the signal in the tilt images by the radiation damage.

This is the only place where the model of the decay is defined. The simulation, the
weights of the tilt images and the correction of the mirror image must use the functions
in this module. The estimation of the noise level does not use the dose, and describes the
decay in the images by the increase of the B-factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable

import numpy as np
from numpy.typing import NDArray

from cylindra.const import nm

if TYPE_CHECKING:
    from acryo.projection import TiltSeries

# The critical dose (e/A^2) at the spatial frequency k (1/A) measured at 300 kV, which is
# A * k**-Q + C (Grant & Grigorieff, eLife 4:e06980, 2015).
_CRITICAL_A = 0.245
_CRITICAL_Q = 1.665
_CRITICAL_C = 2.81


def damage_exponent(
    freq: NDArray[np.floating], dose: float = 1.0
) -> NDArray[np.floating]:
    """The exponent of the decay of the signal by the radiation damage.

    The amplitude of the signal decays by `exp(-damage_exponent(freq, dose))`, which is
    `exp(-dose / (2 * Ne))` using the critical dose `Ne` of each frequency (Grant &
    Grigorieff, 2015). It is proportional to the dose.

    Parameters
    ----------
    freq : array
        Spatial frequency in 1/nm.
    dose : float, default 1.0
        Cumulative electron dose in e/A^2.
    """
    # multiplied by k**Q, because the critical dose is infinite at the frequency of 0
    k_q = (freq / 10) ** _CRITICAL_Q
    return dose / 2 * k_q / (_CRITICAL_A + _CRITICAL_C * k_q)


@dataclass(frozen=True)
class SignalDecay:
    """Decay of the signal amplitude in each tilt image.

    The amplitude in the image is `exp(-B * k**2 / 4 - damage_exponent(k, dose))`, where
    `B` is the `bfactor` and `k` is the frequency.

    Parameters
    ----------
    doses : tuple of float
        Cumulative electron dose (e/A^2) before each tilt image was taken.
    bfactor : float, default 0.0
        B-factor (nm^2) common to all the images.
    """

    doses: tuple[float, ...]
    bfactor: float = 0.0

    def __post_init__(self):
        if self.bfactor < 0:
            raise ValueError(f"B-factor must be non-negative, got {self.bfactor}.")
        if min(self.doses) < 0:
            raise ValueError("Cumulative dose must be non-negative.")

    @classmethod
    def from_tilt_series(
        cls, tilt_series: TiltSeries, bfactor: float = 0.0
    ) -> SignalDecay:
        """The decay by the cumulative dose of the tilt series.

        The radiation damage is ignored if the dose is unknown.
        """
        if (doses := tilt_series.cumulative_dose) is None:
            doses = np.zeros(tilt_series.ntilts)
        return cls(tuple(doses.tolist()), float(bfactor))

    def __call__(self, freq: NDArray[np.floating], index: int) -> NDArray[np.floating]:
        """Amplitude of the signal in the `index`-th image at the frequencies (1/nm)."""
        damage = damage_exponent(freq, self.doses[index])
        return np.exp(-self.bfactor / 4 * freq**2 - damage)

    def select_tilts(self, indices: Iterable[int]) -> SignalDecay:
        """The decay in the selected tilt images."""
        return replace(self, doses=tuple(self.doses[int(i)] for i in indices))

    def mean_square(self, freq: NDArray[np.floating]) -> NDArray[np.floating]:
        """Mean of the squared amplitudes of all the tilts at the frequencies (1/nm)."""
        damage = damage_exponent(freq)
        out = np.zeros_like(freq)
        for dose in self.doses:
            out += np.exp(-2 * dose * damage)
        return out / len(self.doses) * np.exp(-self.bfactor / 2 * freq**2)

    def has_decay(self, index: int) -> bool:
        """False if the signal does not decay in the `index`-th image."""
        return self.bfactor != 0 or self.doses[index] != 0

    def blur_size(self) -> nm:
        """Distance at which signals are blurred in the images.

        It is 4 sigma for the B-factor. The blur by the radiation damage is not
        Gaussian, and the distance is that outside of which 1% of the signal is.
        """
        gaussian = 4 * math.sqrt(self.bfactor / 8) / math.pi
        return math.hypot(gaussian, 0.28 * max(self.doses) ** (1 / _CRITICAL_Q))
