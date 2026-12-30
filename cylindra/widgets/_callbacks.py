from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from acryo.ctf import CTFModel
from magicclass.logging import getLogger
from magicclass.utils import thread_worker

if TYPE_CHECKING:
    from cylindra._layer_line import LayerLineFit
    from cylindra._thon_rings import ThonRingFit

_Logger = getLogger("cylindra")


@thread_worker.callback
def on_ctf_finished(ctf_model: CTFModel | None = None, scale: float = 1.0):
    """Plot the simulated CTF image."""
    import matplotlib.pyplot as plt

    if ctf_model is None:
        return
    with _Logger.set_plt():
        ctf_image = ctf_model.simulate_image((128, 128), scale=scale)
        _Logger.print_html(
            f"CTF was simulated with parameters:<br>"
            f"Spherical aberration = {ctf_model.spherical_aberration:.2f} mm<br>"
            f"Defocus = {ctf_model.defocus:.2f} μm<br>"
            f"Amplitude contrast = {ctf_model.amplitude:.2f}"
        )
        plt.figure()
        plt.imshow(np.fft.fftshift(ctf_image), cmap="gray")
        plt.title("Simulated CTF")
        plt.show()


@thread_worker.callback
def on_thon_rings_measured(result: ThonRingFit):
    """Show the B-factor and the contrast of the Thon rings."""
    import matplotlib.pyplot as plt

    _Logger.print_html(
        f"bfactor = <b>{result.bfactor:.1f}</b> "
        f"&plusmn; {result.bfactor_error:.1f} nm<sup>2</sup><br>"
        f"Input defocus = {result.defocus_input:.2f} μm<br>"
        f"Refined defocus = {result.defocus:.2f} μm"
    )
    with _Logger.set_plt():
        plt.figure()
        plt.errorbar(result.freq, result.contrast, result.contrast_error, fmt="o", ms=4)
        freq = np.linspace(0, result.freq.max(), 100)
        plt.plot(freq, result.contrast_at(freq), color="gray", ls="--")
        plt.title(f"Thon rings at {result.tilt_angle:.1f} deg")
        plt.xlabel("Spatial frequency (1/nm)")
        plt.ylabel("Contrast / background")
        plt.tight_layout()
        plt.show()


@thread_worker.callback
def on_bfactor_increment_measured(result: LayerLineFit, splines: list[int]):
    """Show the B-factor increment and the decay of the layer line."""
    import matplotlib.pyplot as plt

    _Logger.print_html(
        "<br>".join(
            f"spline-{i}: {value:.1f} &plusmn; {error:.1f} nm<sup>2</sup>"
            for i, value, error in zip(
                splines,
                result.bfactor_increment_per_spline,
                result.bfactor_increment_per_spline_error,
                strict=True,
            )
        )
    )
    if not result.has_ctf:
        _Logger.warning(
            "The tilt series has no CTF parameters, so the CTF was not considered. The "
            "result is not accurate if the defocus differs between the tilt images."
        )
    with _Logger.set_plt():
        order = np.argsort(result.rank)
        rank = result.rank[order]
        plt.figure()
        plt.axhline(0, color="gray", lw=0.8)
        plt.errorbar(
            rank, result.power[order], result.power_error[order], fmt="o", ms=4,
            elinewidth=0.8,
        )  # fmt: skip
        plt.plot(rank, result.power_fit[order], color="gray", ls="--")
        plt.xlabel("Order of acquisition (0: first, 1: last)")
        plt.ylabel("Relative power of the layer line")
        plt.tight_layout()
        plt.show()
