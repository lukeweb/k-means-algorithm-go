package kmeans

import (
	"math"
	"math/rand/v2"
)

// randSource is the subset of *rand.Rand used by the initializers.
type randSource interface {
	Perm(n int) []int
	IntN(n int) int
	Float64() float64
}

// globalRand is a randSource backed by the global math/rand/v2 source, which is safe for concurrent use.
type globalRand struct{}

func (globalRand) Perm(n int) []int { return rand.Perm(n) }   // #nosec G404 -- non-crypto centroid seeding
func (globalRand) IntN(n int) int   { return rand.IntN(n) }   // #nosec G404 -- non-crypto centroid seeding
func (globalRand) Float64() float64 { return rand.Float64() } // #nosec G404 -- non-crypto centroid seeding

// sourceOrGlobal returns r, or the global source when r is nil.
func sourceOrGlobal(r *rand.Rand) randSource {
	if r == nil {
		return globalRand{}
	}

	return r
}

// RandomCentroids selects k random points from the dataset to serve as initial centroids.
// It randomly permutes the indices and picks the first k points.
//
// It uses the global math/rand/v2 source, so results differ between runs; use NewRandomCentroids
// for reproducible results.
//
// It expects input that passes ValidatePoints(points, k) (KMeans checks this before calling it);
// called directly with k < 0 or k > len(points) it panics.
func RandomCentroids(points []Point, k int) []Point {
	return randomCentroids(globalRand{}, points, k)
}

// NewRandomCentroids returns an InitializeCentroidsFunction that works like RandomCentroids but draws
// its random numbers from r, so the same r state, points and k always give the same centroids.
// A nil r uses the global source, like RandomCentroids.
//
// A *rand.Rand is not safe for concurrent use: do not call the returned function from several
// goroutines at once, and do not use r elsewhere at the same time.
func NewRandomCentroids(r *rand.Rand) InitializeCentroidsFunction {
	src := sourceOrGlobal(r)

	return func(points []Point, k int) []Point {
		return randomCentroids(src, points, k)
	}
}

func randomCentroids(src randSource, points []Point, k int) []Point {
	centroids := make([]Point, k)
	perm := src.Perm(len(points))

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
// It uses the global math/rand/v2 source, so results differ between runs; use NewSmartCentroids
// for reproducible results.
//
// It always returns exactly k centroids. When the dataset has fewer than k distinct points, the
// remaining centroids repeat ones already chosen (KMeans rejects such data with
// ErrNotEnoughDistinctPoints before calling it). It expects input that passes ValidatePoints(points, k)
// (KMeans checks this before calling it); called directly it returns nil when the points do not all have
// the same number of dimensions, and panics when there are no points.
func SmartCentroids(points []Point, k int) []Point {
	return smartCentroids(globalRand{}, points, k)
}

// NewSmartCentroids returns an InitializeCentroidsFunction that works like SmartCentroids (k-means++)
// but draws its random numbers from r, so the same r state, points and k always give the same centroids.
// A nil r uses the global source, like SmartCentroids.
//
// A *rand.Rand is not safe for concurrent use: do not call the returned function from several
// goroutines at once, and do not use r elsewhere at the same time.
func NewSmartCentroids(r *rand.Rand) InitializeCentroidsFunction {
	src := sourceOrGlobal(r)

	return func(points []Point, k int) []Point {
		return smartCentroids(src, points, k)
	}
}

func smartCentroids(src randSource, points []Point, k int) []Point {
	nPoints := len(points)
	if !sameDimensions(points) {
		return nil
	}

	// Initialize centroids slice
	centroids := make([]Point, 0, k)

	// Step 1: Randomly pick the first centroid
	firstIndex := src.IntN(nPoints)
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

		// Pick a new point with probability proportional to distance squared
		randomPoint := src.Float64() * total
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
