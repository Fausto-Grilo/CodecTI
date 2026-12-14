"""
RCT - Reversible Color Transform (JPEG 2000 compliant)

Simple, clean implementation for RGB <-> YCbCr reversible transform.
"""

from .base import ColorTransform
from typing import Tuple, Union

# numpy optional for type hints
try:
    import numpy as np
    Array = np.ndarray
except ImportError:
    Array = object


class RCT(ColorTransform):
    """
    Reversible Color Transform (RCT) - JPEG 2000 standard.

    Forward:  RGB -> (Y, Cb, Cr)
    Inverse:  (Y, Cb, Cr) -> RGB

    All operations use integer arithmetic for perfect reversibility.
    """

    def forward(self,
                r: Union[int, Array],
                g: Union[int, Array],
                b: Union[int, Array]) -> Tuple[Union[int, Array], ...]:
        """
        RGB to YCbCr (reversible).

        Y  = (R + 2*G + B) // 4
        Cb = B - G
        Cr = R - G
        """
        # Cast to int32 to prevent uint8/uint16 wrapping during arithmetic
        r_i = np.asarray(r, dtype=np.int32)
        g_i = np.asarray(g, dtype=np.int32)
        b_i = np.asarray(b, dtype=np.int32)

        y  = (r_i + 2 * g_i + b_i) // 4
        cb = b_i - g_i
        cr = r_i - g_i
        return y, cb, cr

    def inverse(self,
                y: Union[int, Array],
                cb: Union[int, Array],
                cr: Union[int, Array]) -> Tuple[Union[int, Array], ...]:
        """
        YCbCr to RGB (reversible).

        G  = Y - (Cb + Cr) // 4
        R  = Cr + G
        B  = Cb + G
        """
        y_i = np.asarray(y, dtype=np.int32)
        cb_i = np.asarray(cb, dtype=np.int32)
        cr_i = np.asarray(cr, dtype=np.int32)

        g = y_i - (cb_i + cr_i) // 4
        r = cr_i + g
        b = cb_i + g
        return r, g, b