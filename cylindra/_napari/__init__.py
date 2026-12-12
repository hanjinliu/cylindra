from cylindra._napari._layers import InteractionVector, LandscapeSurface, MoleculesLayer

__all__ = ["MoleculesLayer", "LandscapeSurface", "InteractionVector"]

try:
    # Here, a private files are used.
    from ._layer_controls import install_custom_layers

    install_custom_layers()
    del install_custom_layers
except ImportError as e:  # pragma: no cover
    import warnings

    warnings.warn(
        f"Failed to install custom layer controls of cylindra: {e}. This is "
        "probably due to the incompatible napari version.",
        RuntimeWarning,
        stacklevel=2,
    )
