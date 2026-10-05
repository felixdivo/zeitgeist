"""The human caption study: raters score each feature caption against the real patches it describes.

- :mod:`~zeitgeist.study.items`: which features a study holds and what a rater sees of each;
- :mod:`~zeitgeist.study.ratings`: the SQLite store of ratings;
- :mod:`~zeitgeist.study.agreement`: score statistics and Krippendorff's alpha over the ratings;
- :mod:`~zeitgeist.study.app`: the Streamlit rating page (``zeitgeist study rate``).
"""

# The environment variable `zeitgeist study rate` hands the rating page its configuration through.
GUI_CONFIG_ENV = "ZEITGEIST_STUDY_GUI_CONFIG"
