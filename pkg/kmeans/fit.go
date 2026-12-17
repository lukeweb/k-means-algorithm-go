package kmeans

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

const defaultMaxIterations = 300

var (
	// ErrInvalidTolerance is returned by Fit when the tolerance is negative, NaN or infinite.
	ErrInvalidTolerance = errors.New("tolerance must be finite and not negative")
	// ErrInvalidRestarts is returned by Fit when the number of runs is less than 1.
	ErrInvalidRestarts = errors.New("number of restarts must be at least 1")
	// ErrNilOption is returned by Fit when one of the options is nil.
	ErrNilOption = errors.New("option must not be nil")
)

// Result is the outcome of Fit.
type Result struct {
	// Centroids are the final cluster centroids. They never share memory with the input points.
	Centroids []Point
	// Assignments holds, for each point, the index of its nearest centroid (ties → lowest index).
	Assignments []int
	// SSE is the sum of squared distances between the points and their centroids, as CalculateSSE returns it.
	// It is +Inf when the squared distances are too large for a float64.
	SSE float64
	// Iterations is the number of centroid updates that ran.
	Iterations int
	// Converged reports whether the run stopped because the centroids settled (see WithTolerance), rather
	// than because it reached the maximum number of iterations. Only a run that did not converge can have a
	// cluster without points, unless points differ only in coordinates so small that they count as zero (below
	// about 1e-313, in data that also has coordinates above about 1e298).
	Converged bool
}

// Option changes a default setting of Fit.
type Option func(*config)

type config struct {
	maxIterations int
	tolerance     float64
	initializer   InitializeCentroidsFunction
	restarts      int
}

// WithMaxIterations sets the maximum number of centroid updates per run. The default is 300.
// With 0, Fit returns the initial centroids and the assignments to them.
func WithMaxIterations(n int) Option {
	return func(c *config) { c.maxIterations = n }
}

// WithTolerance stops a run once an update moves no centroid farther than tolerance (Euclidean distance, in
// the units of the points) and every cluster has points. The default, 0, runs until no assignment changes.
func WithTolerance(tolerance float64) Option {
	return func(c *config) { c.tolerance = tolerance }
}

// WithInitializer sets how the initial centroids are chosen. The default is SmartCentroids.
// Use NewSmartCentroids or NewRandomCentroids with a seeded source for reproducible results.
func WithInitializer(initializer InitializeCentroidsFunction) Option {
	return func(c *config) { c.initializer = initializer }
}

// WithRestarts sets the total number of runs, each with newly chosen initial centroids. Fit returns the run
// with the lowest SSE (the earliest one on a tie). The default is 1. More than one run only helps when the
// initializer is random.
func WithRestarts(n int) Option {
	return func(c *config) { c.restarts = n }
}

// Fit groups points into k clusters and returns the centroids and assignments with details about the run.
// Without options it uses SmartCentroids, at most 300 iterations, no tolerance and a single run.
//
// The error is nil on success. Otherwise it matches (errors.Is) one of the ValidatePoints errors,
// ErrNilOption, ErrInvalidIterations, ErrNilInitializer, ErrInvalidTolerance, ErrInvalidRestarts,
// ErrNotEnoughDistinctPoints or ErrInvalidInitialCentroids, and the Result is empty.
//
// Like KMeans, Fit does not modify points as long as the initializer does not.
func Fit(points []Point, k int, opts ...Option) (Result, error) {
	cfg := config{
		maxIterations: defaultMaxIterations,
		initializer:   SmartCentroids,
		restarts:      1,
	}
	for _, opt := range opts {
		if opt == nil {
			return Result{}, ErrNilOption
		}
		opt(&cfg)
	}

	return fit(points, k, cfg)
}

func fit(points []Point, k int, cfg config) (Result, error) {
	if err := ValidatePoints(points, k); err != nil {
		return Result{}, err
	}

	if err := cfg.validate(); err != nil {
		return Result{}, err
	}

	if distinct := countDistinctPoints(points, k); distinct < k {
		return Result{}, fmt.Errorf("%w: %d distinct points, k=%d", ErrNotEnoughDistinctPoints, distinct, k)
	}

	var (
		best     Result
		bestRoot scaledRoot
	)

	for run := range cfg.restarts {
		initial := cfg.initializer(points, k)
		if err := validateInitialCentroids(initial, k, len(points[0])); err != nil {
			return Result{}, err
		}

		// The root decides between runs whose SSE overflows to +Inf or underflows to 0.
		result, root := lloyd(newDataset(points, initial), clonePoints(initial), cfg.maxIterations, cfg.tolerance)
		if run == 0 || result.SSE < best.SSE || (result.SSE == best.SSE && root.less(bestRoot)) {
			best, bestRoot = result, root
		}
	}

	return best, nil
}

func (c *config) validate() error {
	switch {
	case c.maxIterations < 0:
		return ErrInvalidIterations
	case c.initializer == nil:
		return ErrNilInitializer
	case !(c.tolerance >= 0) || math.IsInf(c.tolerance, 1): // the negated form also catches NaN
		return ErrInvalidTolerance
	case c.restarts < 1:
		return ErrInvalidRestarts
	default:
		return nil
	}
}

// lloyd runs the k-means iterations, starting from centroids, which it modifies and returns. It also returns
// the square root of the SSE.
func lloyd(data dataset, centroids []Point, maxIterations int, tolerance float64) (result Result, root scaledRoot) {
	result = Result{Centroids: centroids, Assignments: make([]int, len(data.points))}
	assignPoints(data, centroids, result.Assignments)

	means := newClusterMeans(len(centroids), len(data.points[0]))

	for !result.Converged && result.Iterations < maxIterations {
		empty, moved := means.update(data.points, centroids, result.Assignments)
		relocated := relocateEmptyCentroids(data, centroids, empty)

		// Reassign after every update, so the returned assignments always match the returned centroids.
		changed := assignPoints(data, centroids, result.Assignments)
		result.Iterations++

		// Unchanged assignments without a relocation mean the next update gives the same centroids. With a
		// tolerance, the reassignment can have emptied a cluster, which the next update then relocates.
		settled := !changed ||
			(tolerance > 0 && moved <= tolerance && !hasEmptyCluster(result.Assignments, len(centroids)))
		result.Converged = settled && !relocated
	}

	result.SSE, root = data.sse(centroids, result.Assignments)

	return result, root
}

// hasEmptyCluster reports whether any of the k clusters has no points.
func hasEmptyCluster(assignments []int, k int) bool {
	used := make([]bool, k)
	for _, j := range assignments {
		used[j] = true
	}

	return slices.Contains(used, false)
}
