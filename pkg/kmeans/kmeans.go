package kmeans

import "fmt"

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
// no assignment and leaves no cluster empty (the centroids can no longer move). 0 returns the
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
func KMeans(
	points []Point,
	k, iterations int,
	initializeCentroids InitializeCentroidsFunction,
) ([]Point, []int, error) {
	if err := ValidatePoints(points, k); err != nil {
		return nil, nil, err
	}

	if iterations < 0 {
		return nil, nil, ErrInvalidIterations
	}

	if initializeCentroids == nil {
		return nil, nil, ErrNilInitializer
	}

	if distinct := countDistinctPoints(points, k); distinct < k {
		return nil, nil, fmt.Errorf("%w: %d distinct points, k=%d", ErrNotEnoughDistinctPoints, distinct, k)
	}

	initial := initializeCentroids(points, k)
	if err := validateInitialCentroids(initial, k, len(points[0])); err != nil {
		return nil, nil, err
	}

	centroids := clonePoints(initial)
	assignments := make([]int, len(points))
	assignPoints(points, centroids, assignments)

	for iter := 0; iter < iterations; iter++ {
		clusters := make([][]Point, k)
		for i, point := range points {
			clusters[assignments[i]] = append(clusters[assignments[i]], point)
		}

		// Update centroids by calculating the mean of assigned points
		hadEmptyCluster := false
		for j := range centroids {
			if len(clusters[j]) > 0 {
				centroids[j] = mean(clusters[j])
			} else {
				hadEmptyCluster = true
				handleEmptyCentroid(j, centroids, points)
			}
		}

		// Reassign after every update, so the returned assignments always match the returned centroids.
		// Unchanged assignments without an empty cluster mean the next update gives the same centroids.
		if changed := assignPoints(points, centroids, assignments); !changed && !hadEmptyCluster {
			break
		}
	}

	return centroids, assignments, nil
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
//   - the index of the nearest centroid. Returns -1 if centroids slice is empty.
//     If distances are all infinite or NaN, returns 0.
func findClosestIndex(point Point, centroids []Point) int {
	if len(centroids) == 0 {
		return -1 // no centroids to compare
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

// handleEmptyCentroid reinitializes an empty cluster centroid.
//
// Parameters:
// - centroidIdx: the index of the empty centroid to reinitialize.
// - centroids: the slice of current centroid positions.
// - points: the dataset used for clustering.
//
// The centroid is relocated to the data point farthest from it in order
// to reduce clustering error and allow the algorithm to continue.
// The new centroid is a copy of that point, so the centroid never shares memory
// with points and later updates cannot modify the caller's data.
func handleEmptyCentroid(
	centroidIdx int,
	centroids []Point,
	points []Point,
) {
	var (
		furthestPointIdx = -1
		maxDist          = -1.0
	)

	for idx, point := range points {
		d := distanceSquaredSameDim(point, centroids[centroidIdx])
		if d > maxDist {
			maxDist = d
			furthestPointIdx = idx
		}
	}

	if furthestPointIdx >= 0 {
		centroids[centroidIdx] = clonePoint(points[furthestPointIdx])
	}
}
