package kmeans

import "math"

// NormalizePoints applies min-max normalization to a set of points.
// Each coordinate of the point is scaled to the range [0, 1] using the formula:
//
//	normalized = (x - min) / (max - min)
//
// If max == min (no spread on a given axis), the result is set to 0.
// This indicates all points have the same value in that dimension. Ranges too large for float64
// (for example a dimension spanning -math.MaxFloat64 to math.MaxFloat64) are handled without overflow.
//
// It validates its input and never panics. It returns nil and the first error found, in the same order
// as ValidatePoints (without the k checks): ErrNoPoints, ErrInvalidNumberOfDimensions,
// ErrInconsistentDimensions, ErrInvalidNumericValue. The input is not modified.
func NormalizePoints(points []Point) ([]Point, error) {
	if err := validateShape(points); err != nil {
		return nil, err
	}

	normalized := make([]Point, len(points))
	minValue := findMin(points)
	maxValue := findMax(points)

	for i, point := range points {
		n := make(Point, len(point))
		for j, val := range point {
			n[j] = scale(val, minValue[j], maxValue[j])
		}
		normalized[i] = n
	}

	return normalized, nil
}

// scale maps val from [lo, hi] to [0, 1]; a zero-width range maps to 0.
func scale(val, lo, hi float64) float64 {
	width := hi - lo
	if width == 0 {
		return 0
	}

	if math.IsInf(width, 0) {
		// hi - lo overflowed: halve every term so the width fits. Rounding is monotonic, so the result
		// still lies in [0, 1].
		return (val/2 - lo/2) / (hi/2 - lo/2)
	}

	return (val - lo) / width
}
