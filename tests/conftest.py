"""Shared CUDA regression checks."""

from contextlib import contextmanager
from unittest.mock import patch

import pytest


@pytest.fixture
def scalar_readbacks_only():
    @contextmanager
    def guard():
        import cupy as cp

        original_get = cp.ndarray.get

        def checked_get(array, *args, **kwargs):
            if array.size > 1:
                pytest.fail(f"unexpected device readback of shape {array.shape}")
            return original_get(array, *args, **kwargs)

        with patch.object(cp.ndarray, "get", checked_get), patch.object(
            cp, "asnumpy", side_effect=AssertionError("unexpected host conversion")
        ):
            yield

    return guard
