"""
Base Color Transform Class - Abstract base class for reversible color transforms
"""

from abc import ABC, abstractmethod
from typing import Tuple, Union

# numpy is optional - only needed for block operations
try:
    import numpy as np
    HAS_NUMPY = True
    Array = np.ndarray
except ImportError:
    HAS_NUMPY = False
    Array = object  # fallback for type hints


class ColorTransform(ABC):
    """
    Abstract base class for reversible color space transforms.

    Color transforms decorrelate color channels for better compression.
    All transforms must be perfectly reversible (lossless).
    """

    def __init__(self, bit_depth: int = 8):
        """
        Initialize transform.

        Args:
            bit_depth: Bit depth per channel (8, 10, 12, 16)
        """
        self.bit_depth = bit_depth
        self.max_val = (1 << bit_depth) - 1

    @abstractmethod
    def forward(self,
                r: Union[int, Array],
                g: Union[int, Array],
                b: Union[int, Array]) -> Tuple[Union[int, Array], ...]:
        """
        Forward transform: RGB -> transformed color space.

        Args:
            r: Red channel
            g: Green channel
            b: Blue channel

        Returns:
            Tuple of transformed components (e.g., Y, Co, Cg)
        """
        pass

    @abstractmethod
    def inverse(self,
                c0: Union[int, Array],
                c1: Union[int, Array],
                c2: Union[int, Array]) -> Tuple[Union[int, Array], ...]:
        """
        Inverse transform: transformed color space -> RGB.

        Args:
            c0: First component
            c1: Second component
            c2: Third component

        Returns:
            Tuple of (R, G, B) channels
        """
        pass

    def forward_block(self, rgb: Array) -> Array:
        """
        Apply forward transform to an RGB image block (requires numpy).

        Args:
            rgb: Array of shape (H, W, 3) or (3, H, W)

        Returns:
            Transformed array of same shape
        """
        if not HAS_NUMPY:
            raise RuntimeError("numpy required for block operations")
        if rgb.shape[0] == 3 and rgb.ndim == 3:
            r, g, b = rgb[0], rgb[1], rgb[2]
            c0, c1, c2 = self.forward(r, g, b)
            return np.stack([c0, c1, c2], axis=0)
        else:
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            c0, c1, c2 = self.forward(r, g, b)
            return np.stack([c0, c1, c2], axis=-1)

    def inverse_block(self, transformed: Array) -> Array:
        """
        Apply inverse transform to a transformed image block (requires numpy).

        Args:
            transformed: Array of shape (H, W, 3) or (3, H, W)

        Returns:
            RGB array of same shape
        """
        if not HAS_NUMPY:
            raise RuntimeError("numpy required for block operations")
        if transformed.shape[0] == 3 and transformed.ndim == 3:
            c0, c1, c2 = transformed[0], transformed[1], transformed[2]
            r, g, b = self.inverse(c0, c1, c2)
            return np.stack([r, g, b], axis=0)
        else:
            c0, c1, c2 = transformed[..., 0], transformed[..., 1], transformed[..., 2]
            r, g, b = self.inverse(c0, c1, c2)
            return np.stack([r, g, b], axis=-1)

    def clip(self, value: Union[int, Array]) -> Union[int, Array]:
        """Clip values to valid range for bit depth."""
        if HAS_NUMPY and isinstance(value, np.ndarray):
            return np.clip(value, 0, self.max_val)
        return max(0, min(self.max_val, value))