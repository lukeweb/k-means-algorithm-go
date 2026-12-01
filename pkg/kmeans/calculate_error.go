package kmeans

import "fmt"

// CalculateSSE calculates the total within-cluster sum of squared errors (SSE).
//
// Arguments:
//   - points: dataset of n-dimensional points
//   - centroids: final centroids after k-means clustering
//   - assignments: index of the centroid assigned to each point
//
// Returns:
//   - SSE: float64, the total error measuring compactness of clusters (0 for no points)
//   - err: nil on success; otherwise an error matching (errors.Is) ErrInvalidAssignments
//     (assignments must have exactly len(points) entries, each in [0, len(centroids))) or
//     ErrInconsistentDimensions (a point and its assigned centroid differ in dimensions) or
//     ErrInvalidNumericValue (a point or its assigned centroid contains NaN or ±Inf), and SSE is 0.
//
// Formula:
//
//	SSE = Σ ||x_i - c_{a_i}||^2
//
// CalculateSSE never panics.
func CalculateSSE(points, centroids []Point, assignments []int) (float64, error) {
	if len(assignments) != len(points) {
		return 0, fmt.Errorf("%w: %d assignments for %d points", ErrInvalidAssignments, len(assignments), len(points))
	}

	sse := 0.0

	for i, point := range points {
		assigned := assignments[i]
		if assigned < 0 || assigned >= len(centroids) {
			return 0, fmt.Errorf("%w: point %d is assigned to centroid %d, want [0, %d)",
				ErrInvalidAssignments, i, assigned, len(centroids))
		}

		if !allFinite(point) || !allFinite(centroids[assigned]) {
			return 0, fmt.Errorf("%w: point %d or its centroid %d", ErrInvalidNumericValue, i, assigned)
		}

		dist, err := distanceSquared(point, centroids[assigned])
		if err != nil {
			return 0, fmt.Errorf("point %d and centroid %d: %w", i, assigned, err)
		}

		sse += dist
	}

	return sse, nil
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
//   - err: the errors of CalculateSSE, or ErrNoPoints when points is empty; the MSE is then 0.
func CalculateMSE(points, centroids []Point, assignments []int) (float64, error) {
	if len(points) == 0 {
		return 0, ErrNoPoints
	}

	sse, err := CalculateSSE(points, centroids, assignments)
	if err != nil {
		return 0, err
	}

	return sse / float64(len(points)), nil
}
