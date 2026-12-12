"""One adapter per pose model. Each one converts its model into the common format."""

from typing import Protocol

import numpy as np

from freethrow.pose import Keypoint


class PoseAdapter(Protocol):
    """What every adapter must provide. Use a new adapter for every clip."""

    name: str

    def infer(self, image_bgr: np.ndarray, time_ms: float) -> dict[str, Keypoint]:
        """Return joints in original-image pixels, or {} if nobody is detected."""
        ...

    def close(self) -> None: ...
