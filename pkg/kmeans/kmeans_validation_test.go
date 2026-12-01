package kmeans_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

type KMeansValidationSuite struct {
	suite.Suite
}

func TestKMeansValidationSuite(t *testing.T) {
	suite.Run(t, new(KMeansValidationSuite))
}

// returning builds an initializer that always returns the given centroids.
func returning(centroids ...kmeans.Point) kmeans.InitializeCentroidsFunction {
	return func(_ []kmeans.Point, _ int) []kmeans.Point {
		return centroids
	}
}

func validPoints() []kmeans.Point {
	return []kmeans.Point{{0, 0}, {1, 1}, {10, 10}, {11, 11}}
}

// assertKMeansError checks that KMeans returns err (via errors.Is), nil results and does not panic.
func (s *KMeansValidationSuite) assertKMeansError(
	want error,
	points []kmeans.Point,
	k, iterations int,
	initializer kmeans.InitializeCentroidsFunction,
) {
	s.T().Helper()

	var (
		centroids   []kmeans.Point
		assignments []int
		err         error
	)

	s.Require().NotPanics(func() {
		centroids, assignments, err = kmeans.KMeans(points, k, iterations, initializer)
	})
	s.Require().ErrorIs(err, want)
	s.Nil(centroids)
	s.Nil(assignments)
}

func (s *KMeansValidationSuite) TestInvalidPointsReturnValidationErrors() {
	testCases := []struct {
		name   string
		points []kmeans.Point
		k      int
		want   error
	}{
		{"nil points", nil, 1, kmeans.ErrNoPoints},
		{"empty points", []kmeans.Point{}, 1, kmeans.ErrNoPoints},
		{"k = 0", validPoints(), 0, kmeans.ErrNegativeNumberOfClusters},
		{"negative k", validPoints(), -1, kmeans.ErrNegativeNumberOfClusters},
		{"k > len(points)", []kmeans.Point{{1, 1}}, 2, kmeans.ErrNotEnoughPoints},
		{"zero dimensions", []kmeans.Point{{}, {}}, 1, kmeans.ErrInvalidNumberOfDimensions},
		{"ragged points", []kmeans.Point{{1, 1}, {1}}, 1, kmeans.ErrInconsistentDimensions},
		{"NaN", []kmeans.Point{{1, math.NaN()}}, 1, kmeans.ErrInvalidNumericValue},
		{"+Inf", []kmeans.Point{{math.Inf(1), 1}}, 1, kmeans.ErrInvalidNumericValue},
	}

	for _, tc := range testCases {
		s.Run(tc.name, func() {
			// Each built-in initializer used to panic on some of these inputs.
			s.assertKMeansError(tc.want, tc.points, tc.k, 5, kmeans.RandomCentroids)
			s.assertKMeansError(tc.want, tc.points, tc.k, 5, kmeans.SmartCentroids)
		})
	}
}

func (s *KMeansValidationSuite) TestNegativeIterationsReturnError() {
	s.assertKMeansError(kmeans.ErrInvalidIterations, validPoints(), 2, -1, kmeans.RandomCentroids)
}

func (s *KMeansValidationSuite) TestNilInitializerReturnsError() {
	s.assertKMeansError(kmeans.ErrNilInitializer, validPoints(), 2, 5, nil)
}

func (s *KMeansValidationSuite) TestInvalidInitializerOutputReturnsError() {
	testCases := []struct {
		name        string
		initializer kmeans.InitializeCentroidsFunction
	}{
		{"nil centroids", returning()},
		{"fewer than k", returning(kmeans.Point{0, 0})},
		{"more than k", returning(kmeans.Point{0, 0}, kmeans.Point{5, 5}, kmeans.Point{10, 10})},
		{"too few dimensions", returning(kmeans.Point{0, 0}, kmeans.Point{10})},
		{"too many dimensions", returning(kmeans.Point{0, 0}, kmeans.Point{10, 10, 10})},
		{"nil centroid", returning(kmeans.Point{0, 0}, nil)},
		{"NaN centroid", returning(kmeans.Point{0, 0}, kmeans.Point{math.NaN(), 1})},
		{"-Inf centroid", returning(kmeans.Point{0, 0}, kmeans.Point{1, math.Inf(-1)})},
	}

	for _, tc := range testCases {
		s.Run(tc.name, func() {
			s.assertKMeansError(kmeans.ErrInvalidInitialCentroids, validPoints(), 2, 5, tc.initializer)
		})
	}
}

func (s *KMeansValidationSuite) TestInvalidInitializerErrorHasDetails() {
	_, _, err := kmeans.KMeans(validPoints(), 2, 5, returning(kmeans.Point{0, 0}))

	s.Require().ErrorIs(err, kmeans.ErrInvalidInitialCentroids)
	s.Contains(err.Error(), "got 1 centroids, want 2")
}

func (s *KMeansValidationSuite) TestTooFewDistinctPointsReturnsError() {
	testCases := []struct {
		name        string
		initializer kmeans.InitializeCentroidsFunction
	}{
		{"SmartCentroids", kmeans.SmartCentroids},
		{"RandomCentroids", kmeans.RandomCentroids},
	}

	// Four points but only two distinct ones, so three different centroids cannot exist.
	points := []kmeans.Point{{1, 1}, {1, 1}, {math.Copysign(0, -1), 2}, {0, 2}}

	for _, tc := range testCases {
		s.Run(tc.name, func() {
			s.assertKMeansError(kmeans.ErrNotEnoughDistinctPoints, points, 3, 5, tc.initializer)
		})
	}
}

func (s *KMeansValidationSuite) TestTooFewDistinctPointsErrorHasDetailsAndSkipsInitializer() {
	called := false
	initializer := func(points []kmeans.Point, k int) []kmeans.Point {
		called = true
		return points[:k]
	}

	_, _, err := kmeans.KMeans([]kmeans.Point{{1}, {1}, {1}}, 2, 5, initializer)

	s.Require().ErrorIs(err, kmeans.ErrNotEnoughDistinctPoints)
	s.Contains(err.Error(), "1 distinct points, k=2")
	s.False(called, "the initializer must not run when KMeans already knows the input is invalid")
}

func (s *KMeansValidationSuite) TestExactlyKDistinctPointsWithDuplicatesIsValid() {
	points := []kmeans.Point{{1, 1}, {1, 1}, {9, 9}, {9, 9}}

	centroids, assignments, err := kmeans.KMeans(points, 2, 5, kmeans.SmartCentroids)

	s.Require().NoError(err)
	s.Len(centroids, 2)
	s.Equal(assignments[0], assignments[1])
	s.Equal(assignments[2], assignments[3])
	s.NotEqual(assignments[0], assignments[2])
}

func (s *KMeansValidationSuite) TestValidInputReturnsNoError() {
	for _, iterations := range []int{0, 1, 10} {
		centroids, assignments, err := kmeans.KMeans(validPoints(), 2, iterations, kmeans.SmartCentroids)

		s.Require().NoError(err, "iterations=%d", iterations)
		s.Len(centroids, 2)
		s.Len(assignments, len(validPoints()))
	}
}
