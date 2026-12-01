package kmeans

import (
	"math"
	"math/rand"
)

// RandomCentroids selects k random points from the dataset to serve as initial centroids.
// It randomly permutes the indices and picks the first k points.
//
// It expects input that passes ValidatePoints(points, k) (KMeans checks this before calling it);
// called directly with k < 0 or k > len(points) it panics.
func RandomCentroids(points []Point, k int) []Point {
	centroids := make([]Point, k)
	// #nosec G404 -- Random permutation of indices
	perm := rand.Perm(len(points))

	for i := 0; i < k; i++ {
		centroids[i] = points[perm[i]] // Randomly chosen points
	}

	return centroids
}

// sameDimensions reports whether all points have the same number of dimensions.
func sameDimensions(points []Point) bool {
	for _, p := range points {
		if len(p) != len(points[0]) {
			return false
		}
	}

	return true
}

// SmartCentroids initializes centroids using the k-means++ method.
// It selects centroids that are spread out across the data to improve clustering performance.
//
// It always returns exactly k centroids. When the dataset has fewer than k distinct points, the
// remaining centroids repeat ones already chosen (KMeans rejects such data with
// ErrNotEnoughDistinctPoints before calling it). It expects input that passes ValidatePoints(points, k)
// (KMeans checks this before calling it); called directly it returns nil when the points do not all have
// the same number of dimensions, and panics when there are no points.
func SmartCentroids(points []Point, k int) []Point {
	nPoints := len(points)
	if !sameDimensions(points) {
		return nil
	}

	// Initialize centroids slice
	centroids := make([]Point, 0, k)

	// #nosec G404 -- Step 1: Randomly pick the first centroid
	firstIndex := rand.Intn(nPoints)
	centroids = append(centroids, points[firstIndex])

	// Step 2: Select the remaining k-1 centroids
	for len(centroids) < k {
		distances := make([]float64, nPoints)
		total := 0.0

		// For each point, calculate the squared distance to the nearest existing centroid
		for i, point := range points {
			minDistance := math.MaxFloat64
			for _, centroid := range centroids {
				d := distanceSquaredSameDim(point, centroid)
				if d < minDistance {
					minDistance = d
				}
			}
			distances[i] = minDistance
			total += minDistance // total must be the sum of distances!
		}

		if total == 0 {
			// Fewer than k distinct points: repeat the chosen centroids to return exactly k.
			for i := 0; len(centroids) < k; i++ {
				centroids = append(centroids, centroids[i])
			}

			break
		}

		// #nosec G404 -- Pick a new point with probability proportional to distance squared
		randomPoint := rand.Float64() * total
		cumulative := 0.0

		for i, d := range distances {
			cumulative += d
			if cumulative >= randomPoint {
				centroids = append(centroids, points[i])
				break
			}
		}
	}

	return centroids
}
