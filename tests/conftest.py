"""Shared pytest configuration."""

import os

from hypothesis import settings

# Property tests run the same examples on every machine and in CI: derandomize fixes the
# examples, and no example database means a local failure cannot change what CI runs.
# Use HYPOTHESIS_PROFILE=thorough to search far more random examples locally.
settings.register_profile(
    "ci", derandomize=True, database=None, deadline=None, max_examples=60, print_blob=True
)
settings.register_profile("thorough", deadline=None, max_examples=2_000, print_blob=True)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
