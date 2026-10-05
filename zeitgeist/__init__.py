"""Zeitgeist project package."""

import warnings

from dotenv import load_dotenv

load_dotenv()

# Third-party noise on every entry point: sae_lens 6.x (`sae_lens/load_model.py`) still imports
# `transformer_lens.utils`, which TransformerLens 3.x deprecated in favour of
# `transformer_lens.utilities`, so every command that loads an SAE prints this once. Not ours to
# fix; drop the filter once sae_lens moves to `transformer_lens.utilities`. Registered here, the
# first module every `zeitgeist` import path runs, so it is in place before sae_lens loads.
warnings.filterwarnings(
    "ignore",
    message=r"The 'utils' module has been deprecated",
    category=DeprecationWarning,
    module=r"sae_lens(\.|$)",
)
