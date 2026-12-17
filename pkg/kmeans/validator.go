package kmeans

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Sentinel errors returned by ValidatePoints, NormalizePoints, KMeans, CalculateSSE and CalculateMSE. Use errors.Is to
// check for them; they may be wrapped with details.
var (
	// ErrNoPoints is returned when the dataset is empty.
	ErrNoPoints = errors.New("no points provided")
	// ErrInvalidNumberOfClusters is returned when k <= 0.
	ErrInvalidNumberOfClusters = errors.New("number of clusters must be positive")
	// ErrNotEnoughPoints is returned when the dataset has fewer points than k.
	ErrNotEnoughPoints = errors.New("not enough points for clusters")
	// ErrInvalidNumberOfDimensions is returned when the points have zero dimensions.
	ErrInvalidNumberOfDimensions = errors.New("points must have at least one dimension")
	// ErrInconsistentDimensions is returned when the points do not all have the same number of dimensions,
	// or by CalculateSSE when a point and its assigned centroid have different dimensions.
	ErrInconsistentDimensions = errors.New("points must all have the same number of dimensions")
	// ErrInvalidNumericValue is returned when a coordinate is NaN or ±Inf (by ValidatePoints, NormalizePoints,
	// CalculateSSE and CalculateMSE).
	ErrInvalidNumericValue = errors.New("points contain invalid numeric values (NaN or Inf)")
	// ErrInvalidAssignments is returned by CalculateSSE and CalculateMSE when assignments does not have
	// exactly one entry per point, or an entry is not a valid centroid index.
	ErrInvalidAssignments = errors.New("assignments do not match points and centroids")
	// ErrInvalidIterations is returned by KMeans when the number of iterations is negative.
	ErrInvalidIterations = errors.New("number of iterations must not be negative")
	// ErrNilInitializer is returned by KMeans when no centroid initializer is given.
	ErrNilInitializer = errors.New("centroid initializer must not be nil")
	// ErrNotEnoughDistinctPoints is returned by KMeans when the dataset has fewer than k distinct points,
	// so k different centroids cannot exist. KMeans wraps it with the counts.
	ErrNotEnoughDistinctPoints = errors.New("not enough distinct points for clusters")
	// ErrInvalidInitialCentroids is returned by KMeans when the initializer does not return exactly k
	// finite centroids with the same number of dimensions as the points.
	ErrInvalidInitialCentroids = errors.New("initializer returned invalid centroids")
)

// ValidatePoints checks that points can be clustered into k clusters.
//
// The checks run in this order and the first failure is returned:
// ErrNoPoints, ErrInvalidNumberOfClusters (k <= 0), ErrNotEnoughPoints (len(points) < k),
// ErrInvalidNumberOfDimensions, ErrInconsistentDimensions, ErrInvalidNumericValue.
// It returns nil when the input is valid. KMeans calls it automatically.
func ValidatePoints(points []Point, k int) error {
	if len(points) == 0 {
		return ErrNoPoints
	}

	if k <= 0 {
		return ErrInvalidNumberOfClusters
	}

	if len(points) < k {
		return ErrNotEnoughPoints
	}

	return validateShape(points)
}

// validateShape checks the part of ValidatePoints that does not depend on k: the dataset is not empty,
// the points have at least one dimension, all the same, and only finite coordinates.
// ValidatePoints and NormalizePoints share it so their errors stay in the same order.
func validateShape(points []Point) error {
	if len(points) == 0 {
		return ErrNoPoints
	}

	dim := len(points[0])
	if dim == 0 {
		return ErrInvalidNumberOfDimensions
	}

	for _, p := range points {
		if len(p) != dim {
			return ErrInconsistentDimensions
		}
		if !allFinite(p) {
			return ErrInvalidNumericValue
		}
	}

	return nil
}

// validateInitialCentroids checks that an initializer returned exactly k finite centroids of dimension dim.
// The returned error wraps ErrInvalidInitialCentroids.
func validateInitialCentroids(centroids []Point, k, dim int) error {
	if len(centroids) != k {
		return fmt.Errorf("%w: got %d centroids, want %d", ErrInvalidInitialCentroids, len(centroids), k)
	}

	for i, c := range centroids {
		if len(c) != dim {
			return fmt.Errorf("%w: centroid %d has %d dimensions, want %d", ErrInvalidInitialCentroids, i, len(c), dim)
		}
		if !allFinite(c) {
			return fmt.Errorf("%w: centroid %d contains NaN or Inf", ErrInvalidInitialCentroids, i)
		}
	}

	return nil
}

// countDistinctPoints returns the number of distinct points, but stops counting once limit is reached.
// Coordinates are compared by value, so -0 and +0 are equal. Points must be finite (see ValidatePoints).
func countDistinctPoints(points []Point, limit int) int {
	seen := make(map[string]struct{}, limit)
	var key []byte

	for _, p := range points {
		key = key[:0]
		for _, val := range p {
			if val == 0 {
				val = 0 // normalize -0 to +0
			}
			key = binary.LittleEndian.AppendUint64(key, math.Float64bits(val))
		}

		seen[string(key)] = struct{}{}
		if len(seen) >= limit {
			break
		}
	}

	return len(seen)
}

// allFinite reports whether every coordinate of p is neither NaN nor ±Inf.
func allFinite(p Point) bool {
	for _, val := range p {
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return false
		}
	}

	return true
}
