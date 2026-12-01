package kmeans_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

type CalculateErrorSuite struct {
	suite.Suite
}

func TestCalculateErrorSuite(t *testing.T) {
	suite.Run(t, new(CalculateErrorSuite))
}

func (s *CalculateErrorSuite) TestCalculatingSSE_2DPerfectClustering() {
	points := []kmeans.Point{{1, 1}, {1, 1}}
	centroids := []kmeans.Point{{1, 1}}
	assignments := []int{0, 0}
	expected := 0.0

	actual, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingSSE_2DSimpleError() {
	points := []kmeans.Point{{0, 0}, {2, 2}}
	centroids := []kmeans.Point{{1, 1}}
	assignments := []int{0, 0}
	expected := 4.0

	actual, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingSSE_3DTwoClusters() {
	points := []kmeans.Point{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
	centroids := []kmeans.Point{{2, 3, 4}, {6, 7, 8}}
	assignments := []int{0, 0, 1}
	expected := 18.0 // 3 + 12 + 3

	actual, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingMSE_2DPerfectClustering() {
	points := []kmeans.Point{{1, 1}, {1, 1}}
	centroids := []kmeans.Point{{1, 1}}
	assignments := []int{0, 0}
	expected := 0.0

	actual, err := kmeans.CalculateMSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingMSE_2DUniformError() {
	points := []kmeans.Point{{0, 0}, {2, 2}}
	centroids := []kmeans.Point{{1, 1}}
	assignments := []int{0, 0}
	expected := 2.0

	actual, err := kmeans.CalculateMSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingMSE_3DTwoClusters() {
	points := []kmeans.Point{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
	centroids := []kmeans.Point{{2, 3, 4}, {6, 7, 8}}
	assignments := []int{0, 0, 1}
	expected := 6.0 // SSE 18 / 3 points

	actual, err := kmeans.CalculateMSE(points, centroids, assignments)
	s.Require().NoError(err)
	s.InDelta(expected, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingSSE_EmptyInputIsZero() {
	actual, err := kmeans.CalculateSSE(nil, nil, nil)
	s.Require().NoError(err)

	s.InDelta(0.0, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingMSE_EmptyInputReturnsErrNoPoints() {
	actual, err := kmeans.CalculateMSE(nil, nil, nil)

	s.Require().ErrorIs(err, kmeans.ErrNoPoints)
	s.Zero(actual)
}

func (s *CalculateErrorSuite) TestInvalidInputReturnsErrorWithoutPanicking() {
	points := []kmeans.Point{{0, 0}, {2, 2}}
	centroids := []kmeans.Point{{1, 1}, {5, 5}}

	testCases := []struct {
		name        string
		points      []kmeans.Point
		centroids   []kmeans.Point
		assignments []int
		want        error
		details     string
	}{
		{"too few assignments", points, centroids, []int{0}, kmeans.ErrInvalidAssignments, "1 assignments for 2 points"},
		{"too many assignments", points, centroids, []int{0, 1, 1},
			kmeans.ErrInvalidAssignments, "3 assignments for 2 points"},
		{"negative assignment", points, centroids, []int{0, -1}, kmeans.ErrInvalidAssignments, "centroid -1, want [0, 2)"},
		{"assignment out of range", points, centroids, []int{2, 0}, kmeans.ErrInvalidAssignments, "centroid 2, want [0, 2)"},
		{"no centroids", points, nil, []int{0, 0}, kmeans.ErrInvalidAssignments, "centroid 0, want [0, 0)"},
		{"point has more dimensions", []kmeans.Point{{1, 1}, {1, 2, 3}}, centroids, []int{0, 1},
			kmeans.ErrInconsistentDimensions, "point 1 and centroid 1: points must all have the same number of " +
				"dimensions: 3 and 2 dimensions"},
		{"centroid has fewer dimensions", points, []kmeans.Point{{1, 1}, {100}}, []int{0, 1},
			kmeans.ErrInconsistentDimensions, "point 1 and centroid 1"},
		{"NaN in point", []kmeans.Point{{0, 0}, {math.NaN(), 2}}, centroids, []int{0, 0},
			kmeans.ErrInvalidNumericValue, "point 1 or its centroid 0"},
		{"+Inf in point", []kmeans.Point{{math.Inf(1), 0}, {2, 2}}, centroids, []int{0, 0},
			kmeans.ErrInvalidNumericValue, "point 0 or its centroid 0"},
		{"-Inf in assigned centroid", points, []kmeans.Point{{1, 1}, {math.Inf(-1), 5}}, []int{0, 1},
			kmeans.ErrInvalidNumericValue, "point 1 or its centroid 1"},
	}

	for _, tc := range testCases {
		s.Run(tc.name, func() {
			var (
				sse, mse       float64
				sseErr, mseErr error
			)

			s.Require().NotPanics(func() {
				sse, sseErr = kmeans.CalculateSSE(tc.points, tc.centroids, tc.assignments)
				mse, mseErr = kmeans.CalculateMSE(tc.points, tc.centroids, tc.assignments)
			})
			s.Require().ErrorIs(sseErr, tc.want)
			s.Require().ErrorIs(mseErr, tc.want)
			s.Contains(sseErr.Error(), tc.details)
			s.Zero(sse)
			s.Zero(mse)
		})
	}
}

func (s *CalculateErrorSuite) TestCalculatingSSE_2DMultipleClusters() {
	points := []kmeans.Point{{0, 0}, {0, 2}, {10, 10}, {10, 14}}
	centroids := []kmeans.Point{{0, 1}, {10, 12}}
	assignments := []int{0, 0, 1, 1}

	actual, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)

	s.InDelta(10.0, actual, 1e-9) // 1 + 1 + 4 + 4
}

func (s *CalculateErrorSuite) TestCalculatingMSE_2DMultipleClusters() {
	points := []kmeans.Point{{0, 0}, {0, 2}, {10, 10}, {10, 14}}
	centroids := []kmeans.Point{{0, 1}, {10, 12}}
	assignments := []int{0, 0, 1, 1}

	actual, err := kmeans.CalculateMSE(points, centroids, assignments)
	s.Require().NoError(err)

	s.InDelta(2.5, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingSSE_1D() {
	points := []kmeans.Point{{1}, {3}, {8}}
	centroids := []kmeans.Point{{2}, {8}}
	assignments := []int{0, 0, 1}

	actual, err := kmeans.CalculateSSE(points, centroids, assignments)
	s.Require().NoError(err)

	s.InDelta(2.0, actual, 1e-9)
}

func (s *CalculateErrorSuite) TestCalculatingMSE_1D() {
	points := []kmeans.Point{{1}, {3}, {8}}
	centroids := []kmeans.Point{{2}, {8}}
	assignments := []int{0, 0, 1}

	actual, err := kmeans.CalculateMSE(points, centroids, assignments)
	s.Require().NoError(err)

	s.InDelta(2.0/3.0, actual, 1e-9)
}
