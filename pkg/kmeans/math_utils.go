package kmeans

import "fmt"

// clonePoint returns a copy of p that does not share memory with it.
// A nil point stays nil.
func clonePoint(p Point) Point {
	if p == nil {
		return nil
	}

	return append(make(Point, 0, len(p)), p...)
}

// clonePoints returns a deep copy of points: both the outer slice and every point are copied.
// A nil slice stays nil.
func clonePoints(points []Point) []Point {
	if points == nil {
		return nil
	}

	clones := make([]Point, len(points))
	for i, p := range points {
		clones[i] = clonePoint(p)
	}

	return clones
}

// distanceSquared calculates the squared Euclidean distance between two n-dimensional points p and q.
//
// Formula: Σ (p_i - q_i)^2  for i = 1..n
//
// Parameters:
// - p: the first n-dimensional point.
// - q: the second n-dimensional point.
//
// Returns:
//   - the sum of squared differences between corresponding coordinates, or an error wrapping
//     ErrInconsistentDimensions (with both dimensions) when p and q have different dimensions.
func distanceSquared(p, q Point) (float64, error) {
	if len(p) != len(q) {
		return 0, fmt.Errorf("%w: %d and %d dimensions", ErrInconsistentDimensions, len(p), len(q))
	}

	return distanceSquaredSameDim(p, q), nil
}

// distanceSquaredSameDim is distanceSquared without the dimension check, for hot loops over data whose
// dimensions were already validated (KMeans, SmartCentroids). p and q must have the same length.
func distanceSquaredSameDim(p, q Point) float64 {
	var sum float64 = 0
	for i := range p {
		diff := p[i] - q[i]
		sum += diff * diff
	}

	return sum
}

// mean computes the centroid (average point) of a group of points.
// Each coordinate of the centroid is the average of the corresponding coordinates of the points.
func mean(points []Point) Point {
	n := len(points[0]) // Number of dimensions
	mean := make(Point, n)

	// Sum all points dimension-wise
	for _, p := range points {
		for i := 0; i < n; i++ {
			mean[i] += p[i]
		}
	}

	// Divide by number of points to get the average
	for i := 0; i < n; i++ {
		mean[i] /= float64(len(points))
	}

	return mean
}

// findMin finds the minimum value for each coordinate (column) of the point set.
// For 2D points: returns min separately for X and Y.
// For n-dimensional points: returns min per axis.
func findMin(points []Point) Point {
	minValue := make(Point, len(points[0]))
	copy(minValue, points[0]) // initialize with the first point

	for _, point := range points[1:] {
		for j, p := range point {
			if minValue[j] > p {
				minValue[j] = p
			}
		}
	}

	return minValue
}

// findMax finds the maximum value for each coordinate (column) of the point set.
// Works analogously to findMin but finds the highest values.
func findMax(points []Point) Point {
	maxValue := make(Point, len(points[0]))
	copy(maxValue, points[0]) // initialize with the first point

	for _, point := range points {
		for j, p := range point {
			if maxValue[j] < p {
				maxValue[j] = p
			}
		}
	}

	return maxValue
}
