"""The feature atlas: an interactive Streamlit explorer over one SAE's ``feature_analysis.h5``."""

from zeitgeist.atlas.explorer import InteractiveAtlas

__all__ = ["GUI_CONFIG_ENV", "InteractiveAtlas"]

# The environment variable `zeitgeist atlas` hands the app its configuration through.
GUI_CONFIG_ENV = "ZEITGEIST_ATLAS_GUI_CONFIG"
