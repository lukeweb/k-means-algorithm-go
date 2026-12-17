package kmeans_test

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

type NormalizersSuite struct {
	suite.Suite
}

func TestNormalizersSuite(t *testing.T) {
	suite.Run(t, new(NormalizersSuite))
}

func (s *NormalizersSuite) TestNormalize2D_LinearSpread() {
	points := []kmeans.Point{
		{2, 4},
		{6, 8},
		{10, 12},
	}

	expected := []kmeans.Point{
		{0.0, 0.0},
		{0.5, 0.5},
		{1.0, 1.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)

	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalize2D_UnevenSpread() {
	points := []kmeans.Point{
		{1, 2},
		{5, 10},
		{9, 6},
	}

	expected := []kmeans.Point{
		{0.0, 0.0},
		{0.5, 1.0},
		{1.0, 0.5},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalize3D_LinearSpread() {
	points := []kmeans.Point{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
	}

	expected := []kmeans.Point{
		{0.0, 0.0, 0.0},
		{0.5, 0.5, 0.5},
		{1.0, 1.0, 1.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalize3D_MixedSpread() {
	points := []kmeans.Point{
		{1, 100, 3},
		{4, 200, 6},
		{7, 150, 9},
	}

	expected := []kmeans.Point{
		{0.0, 0.0, 0.0},
		{0.5, 1.0, 0.5},
		{1.0, 0.5, 1.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalize5D_VariedSpread() {
	points := []kmeans.Point{
		{1, 2, 3, 4, 5},
		{6, 7, 8, 9, 10},
		{11, 12, 13, 14, 15},
	}

	expected := []kmeans.Point{
		{0.0, 0.0, 0.0, 0.0, 0.0},
		{0.5, 0.5, 0.5, 0.5, 0.5},
		{1.0, 1.0, 1.0, 1.0, 1.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalize2D_ZeroVariance() {
	points := []kmeans.Point{
		{5, 5},
		{5, 5},
		{5, 5},
	}

	expected := []kmeans.Point{
		{0.0, 0.0},
		{0.0, 0.0},
		{0.0, 0.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalizeSinglePointIsAllZeros() {
	actual, err := kmeans.NormalizePoints([]kmeans.Point{{3, -7, 42}})
	s.Require().NoError(err)

	s.assertPointsInDelta([]kmeans.Point{{0, 0, 0}}, actual)
}

func (s *NormalizersSuite) TestNormalize1D() {
	actual, err := kmeans.NormalizePoints([]kmeans.Point{{2}, {4}, {6}})
	s.Require().NoError(err)

	s.assertPointsInDelta([]kmeans.Point{{0}, {0.5}, {1}}, actual)
}

func (s *NormalizersSuite) TestNormalizeNegativeValues() {
	points := []kmeans.Point{{-10, -1}, {0, -3}, {10, -2}}

	expected := []kmeans.Point{
		{0.0, 1.0},
		{0.5, 0.0},
		{1.0, 0.5},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalizeMixedZeroVarianceAndSpreadDimensions() {
	points := []kmeans.Point{{5, 1}, {5, 3}}

	expected := []kmeans.Point{
		{0.0, 0.0},
		{0.0, 1.0},
	}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	s.assertPointsInDelta(expected, actual)
}

func (s *NormalizersSuite) TestNormalizeDoesNotModifyOrAliasInput() {
	points := []kmeans.Point{{1, 2}, {3, 4}}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)
	actual[0][0] = 99

	s.Equal([]kmeans.Point{{1, 2}, {3, 4}}, points)
}

func (s *NormalizersSuite) assertPointsInDelta(expected, actual []kmeans.Point) {
	s.Require().Len(actual, len(expected))

	for i := range expected {
		s.Require().Len(actual[i], len(expected[i]), "point %d", i)

		for j := range expected[i] {
			s.InDelta(expected[i][j], actual[i][j], 1e-9, "point %d, dimension %d", i, j)
		}
	}
}

func (s *NormalizersSuite) TestNormalizeInvalidInputReturnsNilAndError() {
	testCases := []struct {
		name   string
		points []kmeans.Point
		want   error
	}{
		{"nil points", nil, kmeans.ErrNoPoints},
		{"empty points", []kmeans.Point{}, kmeans.ErrNoPoints},
		{"zero dimensions", []kmeans.Point{{}, {}}, kmeans.ErrInvalidNumberOfDimensions},
		{"mixed dimensions", []kmeans.Point{{1, 2}, {1}}, kmeans.ErrInconsistentDimensions},
		{"NaN", []kmeans.Point{{1, 2}, {math.NaN(), 2}}, kmeans.ErrInvalidNumericValue},
		{"+Inf", []kmeans.Point{{1, math.Inf(1)}, {1, 2}}, kmeans.ErrInvalidNumericValue},
		{"-Inf", []kmeans.Point{{1, 2}, {1, math.Inf(-1)}}, kmeans.ErrInvalidNumericValue},
		{"dimension mismatch before NaN", []kmeans.Point{{1, 2}, {1}, {math.NaN(), 1}}, kmeans.ErrInconsistentDimensions},
	}

	for _, tc := range testCases {
		s.Run(tc.name, func() {
			var (
				actual []kmeans.Point
				err    error
			)

			s.Require().NotPanics(func() { actual, err = kmeans.NormalizePoints(tc.points) })
			s.Nil(actual)
			s.ErrorIs(err, tc.want)
		})
	}
}

func (s *NormalizersSuite) TestNormalizeHugeRangeStaysInUnitInterval() {
	const huge = math.MaxFloat64

	points := []kmeans.Point{{-huge, -huge, 0}, {0, huge, 1}, {huge, 0, 2}, {huge / 2, -huge / 2, 3}}

	actual, err := kmeans.NormalizePoints(points)
	s.Require().NoError(err)

	for i, p := range actual {
		for j, v := range p {
			s.False(math.IsNaN(v) || math.IsInf(v, 0), "point %d, dimension %d = %v", i, j, v)
			s.GreaterOrEqual(v, 0.0, "point %d, dimension %d", i, j)
			s.LessOrEqual(v, 1.0, "point %d, dimension %d", i, j)
		}
	}

	s.assertPointsInDelta([]kmeans.Point{{0, 0, 0}, {0.5, 1, 1.0 / 3}, {1, 0.5, 2.0 / 3}, {0.75, 0.25, 1}}, actual)
}
