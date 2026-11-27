import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tryon.body_model import BodyModel  # noqa: E402
from tryon.garment import inpaint  # noqa: E402

inpaint.ENABLED = False     # LaMa takes seconds per garment; test_texture_fill turns it back on


@pytest.fixture(scope="session")
def model() -> BodyModel:
    return BodyModel()
