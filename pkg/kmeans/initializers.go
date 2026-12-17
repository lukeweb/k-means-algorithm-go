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

// RandomCentroids selects k distinct random points from the dataset as initial centroids.
// The returned centroids alias the input points.
//
// It uses the global math/rand/v2 source, so results differ between runs; use NewRandomCentroids
// for reproducible results.
//
// It returns nil, instead of panicking, when the input fails ValidatePoints(points, k): no points,
// k <= 0, k > len(points), zero or mixed dimensions, or NaN/Inf coordinates.
func RandomCentroids(points []Point, k int) []Point {
	return randomCentroids(globalRand{}, points, k)
}

// NewRandomCentroids returns an InitializeCentroidsFunction that works like RandomCentroids but draws
// its random numbers from r, so the same r state, points and k always give the same centroids.
// A nil r uses the global source, like RandomCentroids. It returns nil for invalid input, like RandomCentroids.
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
	if ValidatePoints(points, k) != nil {
		return nil
	}

	centroids := make([]Point, k)
	perm := src.Perm(len(points))

	for i := range centroids {
		centroids[i] = points[perm[i]]
	}

	return centroids
}

// SmartCentroids initializes centroids using the k-means++ method.
// It selects centroids that are spread out across the data to improve clustering performance.
// The returned centroids alias the input points.
//
// It uses the global math/rand/v2 source, so results differ between runs; use NewSmartCentroids
// for reproducible results.
//
// For valid input it always returns exactly k centroids. A point at zero distance from an already chosen
// centroid is never picked while a point at positive distance exists; when the dataset has fewer than k
// distinct points, the remaining centroids repeat ones already chosen (KMeans rejects such data with
// ErrNotEnoughDistinctPoints before calling it). It returns nil, instead of panicking, when the input
// fails ValidatePoints(points, k).
func SmartCentroids(points []Point, k int) []Point {
	return smartCentroids(globalRand{}, points, k)
}

// NewSmartCentroids returns an InitializeCentroidsFunction that works like SmartCentroids (k-means++)
// but draws its random numbers from r, so the same r state, points and k always give the same centroids.
// A nil r uses the global source, like SmartCentroids. It returns nil for invalid input, like SmartCentroids.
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
	if ValidatePoints(points, k) != nil {
		return nil
	}

	centroids := make([]Point, 1, k)
	centroids[0] = points[src.IntN(len(points))]

	// minDist[i] is the squared distance from point i to its nearest chosen centroid. Only the newest
	// centroid can change it, so each round costs O(n) instead of O(n*len(centroids)).
	minDist := make([]float64, len(points))
	for i, p := range points {
		minDist[i] = distanceSquaredSameDim(p, centroids[0])
	}

	for len(centroids) < k {
		total := 0.0
		for _, d := range minDist {
			total += d
		}

		if total == 0 {
			// Fewer than k distinct points: repeat the chosen centroids to return exactly k.
			for i := 0; len(centroids) < k; i++ {
				centroids = append(centroids, centroids[i])
			}

			break
		}

		next := points[pickWeighted(src, minDist, total)]
		centroids = append(centroids, next)

		if len(centroids) < k {
			for i, p := range points {
				if d := distanceSquaredSameDim(p, next); d < minDist[i] {
					minDist[i] = d
				}
			}
		}
	}

	return centroids
}

// pickWeighted returns the index of a point drawn with probability proportional to its weight in dists.
// total is the sum of dists and must be positive. It never returns an index whose weight is zero.
func pickWeighted(src randSource, dists []float64, total float64) int {
	// Overflowed squared distances make proportions meaningless: fall back to a uniform pick.
	if math.IsInf(total, 0) || math.IsNaN(total) {
		return pickUniformPositive(src, dists)
	}

	threshold := src.Float64() * total
	cumulative := 0.0
	last := -1

	for i, d := range dists {
		if d <= 0 {
			continue
		}

		last = i
		cumulative += d
		if cumulative >= threshold {
			break
		}
	}

	return last
}

// pickUniformPositive returns the index of a uniformly chosen element of dists that is greater than zero.
// At least one element must be positive.
func pickUniformPositive(src randSource, dists []float64) int {
	positive := 0
	for _, d := range dists {
		if d > 0 {
			positive++
		}
	}

	n := src.IntN(positive)
	picked := -1

	for i, d := range dists {
		if d > 0 {
			picked = i
			if n == 0 {
				break
			}
			n--
		}
	}

	return picked
}
