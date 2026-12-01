package kmeans

// CalculateSSE calculates the total within-cluster sum of squared errors (SSE).
//
// Arguments:
//   - points: dataset of n-dimensional points
//   - centroids: final centroids after k-means clustering
//   - assignments: index of the centroid assigned to each point
//
// Returns:
//   - SSE: float64, the total error measuring compactness of clusters
//
// Formula:
//
//	SSE = Σ ||x_i - c_{a_i}||^2
//
// CalculateSSE does not validate its input: assignments must have at least len(points) entries,
// each in [0, len(centroids)), and each point must have the same dimensions as its assigned centroid;
// otherwise it panics. Use it with the output of KMeans.
func CalculateSSE(points, centroids []Point, assignments []int) float64 {
	sse := 0.0

	// Iterate over all points
	for i, point := range points {
		centroid := centroids[assignments[i]]    // Get the assigned centroid
		dist := distanceSquared(point, centroid) // Squared Euclidean distance between point and centroid
		sse += dist                              // Add the squared distance to the total error
	}

	return sse
}

// CalculateMSE calculates the Mean Squared Error (MSE) for the clustering result.
// MSE is computed by averaging the squared Euclidean distances between each point
// and its assigned cluster centroid.
//
// Mathematics:
// SSE = Σ ||x_i - μ_c_i||²   (Sum of Squared Errors for all points)
// MSE = SSE / n              (Mean Squared Error, where n is the number of points)
//
// Arguments:
//   - points: the original dataset (slice of points, each a float64 vector)
//   - assignments: a slice where each index corresponds to the cluster ID assigned to the point
//   - centroids: current centroid positions for each cluster
//
// Returns:
//   - Mean Squared Error (float64)
//
// It has the same preconditions as CalculateSSE and returns NaN when points is empty.
func CalculateMSE(points, centroids []Point, assignments []int) float64 {
	return CalculateSSE(points, centroids, assignments) / float64(len(points)) // Return Mean Squared Error
}
