// Package kmeans implements k-means clustering for points in n-dimensional space.
//
// The usual flow is to check and prepare the data, cluster it and evaluate the result:
//
//   - ValidatePoints checks that the points are usable: the dataset is not empty, k is positive, there are
//     at least k points, they all have the same non-zero number of dimensions and every coordinate is
//     finite. KMeans runs the same check itself and also rejects data with fewer than k distinct points.
//   - NormalizePoints rescales every dimension to the range [0, 1], which helps when dimensions use very
//     different units.
//   - KMeans groups the points into k clusters. It returns the centroids and, for each point, the index of
//     its nearest centroid.
//   - CalculateSSE and CalculateMSE measure how compact the clusters are.
//
// # Initial centroids
//
// KMeans takes an InitializeCentroidsFunction that picks the starting centroids. RandomCentroids chooses
// k random points. SmartCentroids uses k-means++, which spreads the starting centroids across the data and
// usually gives better results. Any function with the same signature can be used, for example to start
// from known positions.
//
// # Reproducible results
//
// RandomCentroids and SmartCentroids draw from the global math/rand/v2 source, so results differ between
// runs. NewRandomCentroids and NewSmartCentroids take a *rand.Rand instead; with the same seed, points and
// k they return the same centroids:
//
//	init := kmeans.NewSmartCentroids(rand.New(rand.NewPCG(1, 2)))
//	centroids, assignments, err := kmeans.KMeans(points, 3, 100, init)
//
// # Errors
//
// KMeans, ValidatePoints, CalculateSSE and CalculateMSE report invalid input as an error that is or wraps
// one of the exported Err* values, so callers can check it with errors.Is. KMeans returns nil centroids and
// assignments together with the error.
//
// # Concurrency
//
// KMeans keeps no shared mutable state, so it can run in several goroutines at once on the same points as
// long as none of them modifies the points and the initializer is safe for such use. A *rand.Rand is not
// safe for concurrent use: give each goroutine its own, and do not share the function returned by
// NewRandomCentroids or NewSmartCentroids between goroutines. RandomCentroids and SmartCentroids use the
// global source, which is safe for concurrent use.
package kmeans
