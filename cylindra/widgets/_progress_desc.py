from __future__ import annotations

from typing import TYPE_CHECKING

from napari.layers import Layer

from cylindra.const import ImageFilter

if TYPE_CHECKING:
    from cylindra.template_free import AlignmentState
    from cylindra.widgets.sta import SubtomogramAveraging


def _get_name(layer) -> str:
    if isinstance(layer, str):
        return layer
    elif isinstance(layer, Layer):
        return layer.name
    elif isinstance(layer, list):
        if len(layer) == 0:
            return "no layer"
        elif len(layer) == 1:
            return _get_name(layer[0])
        else:
            return f"{_get_name(layer[0])} etc."
    return repr(layer)


# functions
def fmt_layer(fmt: str):
    """Define a formatter for progressbar description."""
    return lambda layer: fmt.format(_get_name(layer))


def fmt_layers(fmt: str):
    """Define a formatter for progressbar description."""

    def _formatter(layers: list[Layer]):
        if len(layers) == 1:
            return fmt.format(_get_name(layers[0]))
        return fmt.format(f"{len(layers)} layers")

    return _formatter


def filter_image_fmt(method: ImageFilter):
    return f"Running {ImageFilter(method).name} filter"


def _tilt_cache_needed(self: SubtomogramAveraging):
    main = self._get_main()
    if ts := main.tomogram.tilt_series:
        return not ts.is_cache_enabled
    return False


def align_all_fmt(self: SubtomogramAveraging, layers: list[Layer]):
    name = _get_name(layers)
    yield f"(0/2) Preparing template images for {name!r}"
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield f"(1/2) Alignment of {name!r}"


def align_template_free_fmt(self: SubtomogramAveraging, layers: list[Layer]):
    name = _get_name(layers)
    yield f"(0/3) Preparing template images for {name!r}"
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield f"(1/3) Averaging subtomograms of {name!r}"
    yield f"(2/3) Aligning subtomograms of {name!r}"
    yield "(4/4) Finishing"


def align_viterbi_fmt(self: SubtomogramAveraging, layer: Layer):
    name = _get_name(layer)
    yield f"(0/3) Preparing template images for {name!r}"
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield f"(1/3) Calculating the correlation landscape of {name!r}"
    yield f"(2/3) Running Viterbi alignment of {name!r}"
    yield "(3/3) Finishing"


def align_rma_fmt(self: SubtomogramAveraging, layer: Layer):
    yield from _align_rma_or_rfa_fmt(self, layer, "RMA")


def align_rfa_fmt(self: SubtomogramAveraging, layer: Layer):
    yield from _align_rma_or_rfa_fmt(self, layer, "RFA")


def _align_rma_or_rfa_fmt(self: SubtomogramAveraging, layer: Layer, method: str):
    name = _get_name(layer)
    yield f"(0/3) Preparing template images for {name!r}"
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield f"(1/3) Calculating the correlation landscape of {name!r}"
    yield f"(2/3) Running {method} of {name!r}"
    yield "(3/3) Finishing"


def construct_landscape_fmt(self: SubtomogramAveraging, layer: Layer):
    name = _get_name(layer)
    yield f"(0/3) Preparing template images for {name!r}"
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield f"(1/3) Calculating the correlation landscape of {name!r}"
    yield f"(2/3) Building the surface of {name!r}"
    yield "(3/3) Finishing"


def fit_spline_rfa_fmt(self: SubtomogramAveraging):
    if _tilt_cache_needed(self):
        yield "Preprocessing tilt series"
    yield "(0/6) Preparing template images"
    yield "(1/6) Calculating the correlation landscape for forward fitting"
    yield "(2/6) Running forward RFA"
    yield "(3/6) Preparing template images"
    yield "(4/6) Calculating the correlation landscape for reverse fitting"
    yield "(5/6) Running reverse RFA"
    yield "(6/6) Finishing"


def align_averaged_0(total: int):
    return f"(0/{total}) Preparing template images for alignment"


def align_averaged_1(i: int, total: int, layer: Layer):
    return f"({i * 2 + 1}/{total}) Subtomogram averaging of {layer.name!r}"


def align_averaged_2(i: int, total: int, layer: Layer):
    return f"({i * 2 + 2}/{total}) Aligning template to the average image of {layer.name!r}"


def align_tf_0(alignment_state: AlignmentState):
    return f"Calculating FSC for iteration {alignment_state.num_iter + 1}"


def align_tf_1(alignment_state: AlignmentState):
    return f"Alignment for iteration {alignment_state.num_iter + 1}"
