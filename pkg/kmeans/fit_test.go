package kmeans_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

type FitSuite struct {
	suite.Suite
}

func TestFitSuite(t *testing.T) {
	suite.Run(t, new(FitSuite))
}

// startingFrom returns an initializer that uses the given sets of centroids in turn, one per run.
func startingFrom(runs ...[]kmeans.Point) kmeans.InitializeCentroidsFunction {
	run := -1

	return func([]kmeans.Point, int) []kmeans.Point {
		run++
		return runs[run%len(runs)]
	}
}

// rectangle has two stable clusterings for k = 2: left/right (SSE 4) and the worse bottom/top (SSE 100).
func rectangle() []kmeans.Point {
	return []kmeans.Point{{0, 0}, {0, 2}, {10, 0}, {10, 2}}
}

func leftRight() []kmeans.Point { return []kmeans.Point{{0, 1}, {10, 1}} }
func bottomTop() []kmeans.Point { return []kmeans.Point{{5, 0}, {5, 2}} }

func (s *FitSuite) TestDefaultsClusterSeparatedGroups() {
	points := []kmeans.Point{{0, 0}, {0, 2}, {100, 0}, {100, 2}}

	result, err := kmeans.Fit(points, 2)
	s.Require().NoError(err)

	s.ElementsMatch([]kmeans.Point{{0, 1}, {100, 1}}, result.Centroids)
	s.Equal(result.Assignments[0], result.Assignments[1])
	s.Equal(result.Assignments[2], result.Assignments[3])
	s.InDelta(4, result.SSE, 1e-9)
	s.True(result.Converged)
	s.Positive(result.Iterations)
}

func (s *FitSuite) TestReportsIterationsAndConvergence() {
	points := []kmeans.Point{{0}, {2}, {3}, {10}}
	start := kmeans.WithInitializer(startingFrom([]kmeans.Point{{0}, {3}}))

	testCases := map[string]struct {
		maxIterations int
		iterations    int
		converged     bool
		centroids     []kmeans.Point
		sse           float64
	}{
		"no iterations":              {0, 0, false, []kmeans.Point{{0}, {3}}, 50},
		"stopped by the maximum":     {1, 1, false, []kmeans.Point{{0}, {5}}, 33},
		"settled before the maximum": {100, 3, true, []kmeans.Point{{5.0 / 3}, {10}}, 14.0 / 3},
	}

	for name, testCase := range testCases {
		s.Run(name, func() {
			result, err := kmeans.Fit(points, 2, start, kmeans.WithMaxIterations(testCase.maxIterations))
			s.Require().NoError(err)

			s.Equal(testCase.iterations, result.Iterations)
			s.Equal(testCase.converged, result.Converged)
			s.InDelta(testCase.sse, result.SSE, 1e-9)
			for j, expected := range testCase.centroids {
				s.InDeltaSlice(expected, result.Centroids[j], 1e-9)
			}
		})
	}
}

func (s *FitSuite) TestToleranceStopsOnceCentroidsMoveLess() {
	points := []kmeans.Point{{0}, {2}, {3}, {10}}
	start := kmeans.WithInitializer(startingFrom([]kmeans.Point{{0}, {3}}))

	// The first update moves the second centroid by exactly 2 and changes an assignment.
	result, err := kmeans.Fit(points, 2, start, kmeans.WithTolerance(2))
	s.Require().NoError(err)
	s.Equal(1, result.Iterations)
	s.True(result.Converged)
	s.Equal([]int{0, 0, 1, 1}, result.Assignments, "assignments match the returned centroids")

	result, err = kmeans.Fit(points, 2, start, kmeans.WithTolerance(1.99))
	s.Require().NoError(err)
	s.Greater(result.Iterations, 1)
}

func (s *FitSuite) TestToleranceDoesNotStopRightAfterRelocation() {
	points := []kmeans.Point{{0}, {1}, {2}}
	start := kmeans.WithInitializer(startingFrom([]kmeans.Point{{0}, {100}, {101}}))

	result, err := kmeans.Fit(points, 3, start, kmeans.WithTolerance(1000))
	s.Require().NoError(err)

	s.Equal(2, result.Iterations, "the update that relocated centroids cannot be the last one")
	s.True(result.Converged)
	s.InDelta(0, result.SSE, 1e-9)
}

func (s *FitSuite) TestRestartsKeepTheRunWithTheLowestSSE() {
	testCases := map[string][][]kmeans.Point{
		"best run first":  {leftRight(), bottomTop(), bottomTop()},
		"best run middle": {bottomTop(), leftRight(), bottomTop()},
		"best run last":   {bottomTop(), bottomTop(), leftRight()},
	}

	for name, runs := range testCases {
		s.Run(name, func() {
			result, err := kmeans.Fit(rectangle(), 2,
				kmeans.WithInitializer(startingFrom(runs...)), kmeans.WithRestarts(len(runs)))
			s.Require().NoError(err)

			s.InDelta(4, result.SSE, 1e-9)
			s.Equal([]int{0, 0, 1, 1}, result.Assignments)
			s.Equal(leftRight(), result.Centroids)
		})
	}
}

func (s *FitSuite) TestMoreRestartsNeverIncreaseSSEForTheSameSeed() {
	r := rand.New(rand.NewPCG(7, 7)) // #nosec G404 -- reproducible test data
	points := make([]kmeans.Point, 60)
	for i := range points {
		points[i] = kmeans.Point{r.Float64(), r.Float64()}
	}

	fit := func(restarts int) kmeans.Result {
		seeded := rand.New(rand.NewPCG(1, 2)) // #nosec G404 -- reproducible test
		result, err := kmeans.Fit(points, 6,
			kmeans.WithInitializer(kmeans.NewRandomCentroids(seeded)), kmeans.WithRestarts(restarts))
		s.Require().NoError(err)

		return result
	}

	previous := math.Inf(1)
	for _, restarts := range []int{1, 2, 5, 20} {
		result := fit(restarts)
		s.LessOrEqual(result.SSE, previous, "restarts=%d", restarts)
		s.Equal(result, fit(restarts), "same seed, same result")
		previous = result.SSE
	}
}

func (s *FitSuite) TestResultAgreesWithKMeansAndCalculateSSE() {
	points := rectangle()

	result, err := kmeans.Fit(points, 2, kmeans.WithInitializer(startingFrom(bottomTop())), kmeans.WithMaxIterations(5))
	s.Require().NoError(err)
	centroids, assignments, err := kmeans.KMeans(points, 2, 5, startingFrom(bottomTop()))
	s.Require().NoError(err)
	sse, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)

	s.Equal(centroids, result.Centroids)
	s.Equal(assignments, result.Assignments)
	s.InDelta(sse, result.SSE, 1e-9)
}

func (s *FitSuite) TestInvalidInputReturnsErrorAndEmptyResult() {
	valid := rectangle()

	testCases := map[string]struct {
		points   []kmeans.Point
		k        int
		opts     []kmeans.Option
		expected error
	}{
		"no points":           {nil, 2, nil, kmeans.ErrNoPoints},
		"k too large":         {valid, 5, nil, kmeans.ErrNotEnoughPoints},
		"too few distinct":    {[]kmeans.Point{{1}, {1}}, 2, nil, kmeans.ErrNotEnoughDistinctPoints},
		"negative iterations": {valid, 2, []kmeans.Option{kmeans.WithMaxIterations(-1)}, kmeans.ErrInvalidIterations},
		"nil initializer":     {valid, 2, []kmeans.Option{kmeans.WithInitializer(nil)}, kmeans.ErrNilInitializer},
		"negative tolerance":  {valid, 2, []kmeans.Option{kmeans.WithTolerance(-1e-9)}, kmeans.ErrInvalidTolerance},
		"NaN tolerance":       {valid, 2, []kmeans.Option{kmeans.WithTolerance(math.NaN())}, kmeans.ErrInvalidTolerance},
		"infinite tolerance":  {valid, 2, []kmeans.Option{kmeans.WithTolerance(math.Inf(1))}, kmeans.ErrInvalidTolerance},
		"no runs":             {valid, 2, []kmeans.Option{kmeans.WithRestarts(0)}, kmeans.ErrInvalidRestarts},
		"invalid centroids in a later run": {
			valid, 2,
			[]kmeans.Option{kmeans.WithInitializer(startingFrom(leftRight(), nil)), kmeans.WithRestarts(2)},
			kmeans.ErrInvalidInitialCentroids,
		},
	}

	for name, testCase := range testCases {
		s.Run(name, func() {
			result, err := kmeans.Fit(testCase.points, testCase.k, testCase.opts...)

			s.Require().ErrorIs(err, testCase.expected)
			s.Equal(kmeans.Result{}, result)
		})
	}
}

func (s *FitSuite) TestDoesNotModifyOrAliasInput() {
	points := rectangle()
	aliasing := func(p []kmeans.Point, k int) []kmeans.Point { return p[:k] }

	result, err := kmeans.Fit(points, 2, kmeans.WithInitializer(aliasing), kmeans.WithRestarts(3))
	s.Require().NoError(err)
	for _, c := range result.Centroids {
		c[0] = -1
	}

	s.Equal(rectangle(), points)
}
