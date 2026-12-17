package kmeans

import (
	"math"
	"slices"
)

// Point represents a point in n-dimensional space.
// Example: [2.5, 3.1, 0.8] is a 3-dimensional point.
type Point []float64

// InitializeCentroidsFunction chooses the k initial centroids for KMeans.
//
// KMeans only calls it with input that passed ValidatePoints. It must return exactly k
// finite centroids with the same number of dimensions as the points; otherwise KMeans
// returns ErrInvalidInitialCentroids.
//
// An implementation must not modify points. It may return centroids that share memory
// with points (RandomCentroids and SmartCentroids do); KMeans copies them before use.
type InitializeCentroidsFunction func(points []Point, k int) []Point

// KMeans performs k-means clustering on the given dataset.
//
// Parameters:
// - points: a slice of n-dimensional data points to cluster.
// - k: the number of clusters to form.
// - iterations: the maximum number of centroid updates. KMeans stops earlier once an update changes
// no assignment and relocates no empty cluster (the centroids can no longer move). 0 returns the
// initial centroids.
// - initializeCentroids: a function that initializes the initial cluster centroids.
//
// Returns:
// - centroids: the final positions of the cluster centroids.
// - assignments: for each point, the index of its nearest returned centroid (ties → lowest index).
// - err: nil on success. Otherwise an error matching (errors.Is) one of the ValidatePoints
// errors, ErrInvalidIterations, ErrNilInitializer, ErrNotEnoughDistinctPoints (fewer than k
// distinct points; checked before initializeCentroids is called) or ErrInvalidInitialCentroids;
// centroids and assignments are nil in that case.
//
// KMeans does not modify points, provided initializeCentroids does not modify them
// either (see InitializeCentroidsFunction). The centroids returned by initializeCentroids
// are deep-copied before use, so the returned centroids never share memory with points.
//
// Fit does the same and also reports the SSE, the iterations that ran and whether they converged.
func KMeans(
	points []Point,
	k, iterations int,
	initializeCentroids InitializeCentroidsFunction,
) ([]Point, []int, error) {
	result, err := fit(points, k, config{
		maxIterations: iterations,
		initializer:   initializeCentroids,
		restarts:      1,
	})
	if err != nil {
		return nil, nil, err
	}

	return result.Centroids, result.Assignments, nil
}

// assignPoints sets assignments[i] to the index of the centroid nearest to points[i]
// and reports whether any assignment changed.
func assignPoints(points, centroids []Point, assignments []int) bool {
	changed := false

	for i, point := range points {
		if closest := findClosestIndex(point, centroids); closest != assignments[i] {
			assignments[i] = closest
			changed = true
		}
	}

	return changed
}

// findClosestIndex returns the index of the centroid closest to the given point.
//
// Parameters:
// - point: the n-dimensional data point to assign.
// - centroids: a slice of current centroids.
//
// Returns:
//   - the index of the nearest centroid (ties → lowest index), or -1 if centroids is empty.
//     Returns 0 if all distances are infinite, or if the distance to centroid 0 is NaN.
func findClosestIndex(point Point, centroids []Point) int {
	if len(centroids) == 0 {
		return -1
	}

	minDist := distanceSquaredSameDim(point, centroids[0])
	closestIndex := 0

	for index, centroid := range centroids[1:] {
		distance := distanceSquaredSameDim(point, centroid)
		if distance < minDist {
			minDist = distance
			closestIndex = index + 1
		}
	}

	return closestIndex
}

// clusterMeans computes cluster means. Its buffers are reused between updates.
type clusterMeans struct {
	sums   []Point
	counts []int
}

func newClusterMeans(k, dimensions int) *clusterMeans {
	sums := make([]Point, k)
	for j := range sums {
		sums[j] = make(Point, dimensions)
	}

	return &clusterMeans{sums: sums, counts: make([]int, k)}
}

// update overwrites every centroid with the mean of the points assigned to it and returns the indexes of
// the clusters without points, whose centroids it leaves unchanged, and the longest distance any centroid
// moved. The means of finite points are finite.
func (m *clusterMeans) update(points, centroids []Point, assignments []int) (empty []int, moved float64) {
	for j := range m.sums {
		clear(m.sums[j])
	}
	clear(m.counts)

	for i, point := range points {
		sum := m.sums[assignments[i]]
		for d, val := range point {
			sum[d] += val
		}
		m.counts[assignments[i]]++
	}

	for j, centroid := range centroids {
		if m.counts[j] == 0 {
			empty = append(empty, j)
			continue
		}

		mean := m.sums[j]
		for d := range mean {
			mean[d] /= float64(m.counts[j])
		}

		if !allFinite(mean) {
			scaledMean(mean, points, assignments, j, m.counts[j])
		}

		moved = max(moved, distanceSquaredSameDim(mean, centroid))
		copy(centroid, mean)
	}

	return empty, math.Sqrt(moved)
}

// scaledMean sets mean to the mean of the count points assigned to cluster. It divides before adding, so
// unlike the plain sum it cannot overflow; it is slower and only needed when the sum did overflow.
func scaledMean(mean Point, points []Point, assignments []int, cluster, count int) {
	clear(mean)

	for i, point := range points {
		if assignments[i] != cluster {
			continue
		}

		for d, val := range point {
			// Rounding can still push the sum just past the largest float, hence the clamp.
			sum := mean[d] + val/float64(count)
			mean[d] = max(-math.MaxFloat64, min(math.MaxFloat64, sum))
		}
	}
}

// relocateEmptyCentroids moves the centroids of empty clusters onto data points and reports whether
// any of them moved.
//
// Each one becomes a copy of the point farthest from its nearest centroid in use, where already relocated
// centroids count as in use. Clusters that become empty in the same update therefore get different locations.
// A centroid keeps its position when every point is at distance 0 from a centroid in use; with at least
// len(centroids) distinct points this only happens when tiny distances underflow to 0.
//
// empty holds the indexes of the empty clusters. At least one cluster must not be empty.
func relocateEmptyCentroids(points, centroids []Point, empty []int) bool {
	if len(empty) == 0 {
		return false
	}

	inUse := make([]Point, 0, len(centroids))
	for j, centroid := range centroids {
		if !slices.Contains(empty, j) {
			inUse = append(inUse, centroid)
		}
	}

	nearest := make([]float64, len(points))
	for i, point := range points {
		nearest[i] = distanceSquaredSameDim(point, inUse[findClosestIndex(point, inUse)])
	}

	relocated := false

	for _, j := range empty {
		farthest := 0
		for i, distance := range nearest {
			if distance > nearest[farthest] {
				farthest = i
			}
		}

		if nearest[farthest] == 0 {
			break
		}

		centroids[j] = clonePoint(points[farthest])
		relocated = true

		for i, point := range points {
			nearest[i] = min(nearest[i], distanceSquaredSameDim(point, centroids[j]))
		}
	}

	return relocated
}
