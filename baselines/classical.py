"""Local Census and ZNCC matching with O(height * width) working memory."""

import cv2
import numpy as np


def _hamming(codes):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(codes)
    # NumPy 1.x also supports this three-byte lookup for a 24-bit word.
    counts = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)
    return counts[codes & 255] + counts[(codes >> 8) & 255] + counts[codes >> 16]


def _census(image):
    """Encode the 24 strict neighbor-to-center comparisons with complete 5x5 support."""
    h, w = image.shape
    center = image[2:-2, 2:-2]
    signature = np.zeros(center.shape, np.uint32)
    for y in range(5):
        for x in range(5):
            if (y, x) != (2, 2):
                signature <<= 1
                signature |= image[y:y + h - 4, x:x + w - 4] < center
    return signature


def _sum(image, size):
    return cv2.boxFilter(image, cv2.CV_64F, (size, size), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)


def _census_scores(left, right, size):
    # Each 24-bit code is exactly representable in float32. A spatially
    # constant code supplies no structure for distinguishing translations.
    def textured(image):
        codes = image.astype(np.float32)
        kernel = np.ones((size, size), np.uint8)
        return cv2.dilate(codes, kernel) != cv2.erode(codes, kernel)

    a, b = _census(left), _census(right)
    ok_a, ok_b = textured(a), textured(b)

    def scores(x, u):
        distances = _hamming(a[:, x] ^ b[:, u])
        cost = _sum(distances, size)
        return np.where(ok_a[:, x] & ok_b[:, u], -cost, -np.inf)

    return scores


def _zncc_scores(left, right, size):
    # Use integer-valued sums in float64 until the final normalization.
    n = size * size

    def moments(image):
        values = image.astype(np.float64)
        sums = _sum(values, size)
        norm = np.sqrt(np.maximum(0, n * _sum(values * values, size) - sums * sums))
        return values, sums, norm

    a, sum_a, norm_a = moments(left)
    b, sum_b, norm_b = moments(right)

    def scores(x, u):
        numerator = n * _sum(a[:, x] * b[:, u], size) - sum_a[:, x] * sum_b[:, u]
        denominator = norm_a[:, x] * norm_b[:, u]
        return np.divide(numerator, denominator, out=np.full_like(numerator, -np.inf), where=denominator > 0)

    return scores


def predictor(method, min_disp, num_disp, block_size):
    """Return integer left-minus-right disparities in [min_disp, min_disp + num_disp).

    Invalid pixels are NaN. Each candidate needs a complete textured window
    in each view. The best score must beat the runner-up by more than 1e-12.
    """
    if method not in ("census", "zncc"):
        raise ValueError("Expected census or zncc")
    if not all(isinstance(v, (int, np.integer)) for v in (min_disp, num_disp, block_size)):
        raise ValueError("Use integer disparities and an integer block size")
    if num_disp < 1 or block_size % 2 != 1 or not 3 <= block_size <= 255:
        raise ValueError("Use a positive disparity count and an odd block size from 3 to 255")
    size = int(block_size)
    radius = size // 2
    margin = radius + (2 if method == "census" else 0)

    def predict(left, right):
        if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3
                or left.dtype != np.uint8 or right.dtype != np.uint8):
            raise ValueError("Expected equal-sized uint8 RGB images")
        height, width = left.shape[:2]
        disparity = np.full((height, width), np.nan, dtype=np.float32)
        span = width - 2 * margin
        start = max(int(min_disp), 1 - span)
        stop = min(int(min_disp) + int(num_disp), span)
        if height <= 2 * margin or start >= stop:
            return disparity

        a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right))
        scores = (_census_scores if method == "census" else _zncc_scores)(a, b, size)
        winner = disparity[margin:-margin, margin:-margin]
        best = np.full(winner.shape, -np.inf)
        second = np.full_like(best, -np.inf)
        # Align only the overlapping columns. Trim the filter radius on both
        # sides so padding never enters the candidate comparison.
        w = span + 2 * radius
        for d in range(start, stop):
            lo, hi = max(0, d), min(w, w + d)
            values = scores(slice(lo, hi), slice(lo - d, hi - d))[radius:-radius, radius:-radius]
            cols = slice(lo, hi - 2 * radius)
            top = best[:, cols]
            runner_up = second[:, cols]
            np.copyto(winner[:, cols], np.float32(d), where=values > top)
            np.maximum(runner_up, np.minimum(top, values), out=runner_up)
            np.maximum(top, values, out=top)
        winner[best <= second + 1e-12] = np.nan
        return disparity

    return predict
