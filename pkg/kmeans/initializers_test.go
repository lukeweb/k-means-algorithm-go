package kmeans_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"testing"

	"github.com/stretchr/testify/suite"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

type InitializersSuite struct {
	suite.Suite
}

func TestInitializersSuite(t *testing.T) {
	suite.Run(t, new(InitializersSuite))
}

func (s *InitializersSuite) TestRandomCentroids2D() {
	points := []kmeans.Point{
		{3.2, 7.1},
		{8.5, 2.4},
		{1.0, 9.9},
		{6.6, 3.3},
		{0.5, 4.7},
	}
	centroids := kmeans.RandomCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func (s *InitializersSuite) TestRandomCentroids3D() {
	points := []kmeans.Point{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
		{10, 11, 12},
		{13, 14, 15},
	}
	centroids := kmeans.RandomCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func (s *InitializersSuite) TestRandomCentroids5D() {
	points := []kmeans.Point{
		{1.1, 9.2, 3.3, 4.4, 5.5},
		{6.6, 7.7, 8.8, 0.1, 2.2},
		{3.3, 4.4, 5.5, 6.6, 7.7},
		{8.8, 9.9, 1.1, 2.2, 3.3},
		{0.4, 1.5, 2.6, 3.7, 4.8},
	}
	centroids := kmeans.RandomCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func (s *InitializersSuite) TestSmartCentroids2D() {
	points := []kmeans.Point{
		{3.2, 7.1},
		{8.5, 2.4},
		{1.0, 9.9},
		{6.6, 3.3},
		{0.5, 4.7},
	}
	centroids := kmeans.SmartCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func (s *InitializersSuite) TestSmartCentroids3D() {
	points := []kmeans.Point{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
		{10, 11, 12},
		{13, 14, 15},
	}
	centroids := kmeans.SmartCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func (s *InitializersSuite) TestSmartCentroids5D() {
	points := []kmeans.Point{
		{1.1, 9.2, 3.3, 4.4, 5.5},
		{6.6, 7.7, 8.8, 0.1, 2.2},
		{3.3, 4.4, 5.5, 6.6, 7.7},
		{8.8, 9.9, 1.1, 2.2, 3.3},
		{0.4, 1.5, 2.6, 3.7, 4.8},
	}
	centroids := kmeans.SmartCentroids(points, 3)
	s.Len(centroids, 3)

	for _, c := range centroids {
		s.True(pointInSlice(c, points), "centroid %+v not in dataset", c)
	}
}

func pointInSlice(p kmeans.Point, list []kmeans.Point) bool {
	for _, el := range list {
		if reflect.DeepEqual(p, el) {
			return true
		}
	}
	return false
}

func (s *InitializersSuite) TestRandomCentroidsSingleCluster() {
	points := []kmeans.Point{{1, 1}, {2, 2}, {3, 3}}

	centroids := kmeans.RandomCentroids(points, 1)

	s.Require().Len(centroids, 1)
	s.True(pointInSlice(centroids[0], points))
}

func (s *InitializersSuite) TestRandomCentroidsKEqualsNumberOfPointsReturnsEachPointOnce() {
	points := []kmeans.Point{{1, 1}, {2, 2}, {3, 3}, {4, 4}}

	centroids := kmeans.RandomCentroids(points, len(points))

	s.Require().Len(centroids, len(points))

	for _, p := range points {
		s.Equal(1, countPoint(p, centroids), "point %v must appear exactly once", p)
	}
}

func (s *InitializersSuite) TestRandomCentroidsAreDistinct() {
	points := []kmeans.Point{{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}}

	for run := 0; run < 100; run++ {
		centroids := kmeans.RandomCentroids(points, 3)

		for _, c := range centroids {
			s.Equal(1, countPoint(c, centroids), "run %d: duplicate centroid %v", run, c)
		}
	}
}

func (s *InitializersSuite) TestSmartCentroidsSingleCluster() {
	points := []kmeans.Point{{1, 1}, {2, 2}, {3, 3}}

	centroids := kmeans.SmartCentroids(points, 1)

	s.Require().Len(centroids, 1)
	s.True(pointInSlice(centroids[0], points))
}

func (s *InitializersSuite) TestSmartCentroidsKEqualsNumberOfDistinctPointsReturnsEachPointOnce() {
	points := []kmeans.Point{{1, 1}, {2, 2}, {3, 3}, {4, 4}}

	for run := 0; run < 50; run++ {
		centroids := kmeans.SmartCentroids(points, len(points))

		s.Require().Len(centroids, len(points), "run %d", run)

		for _, p := range points {
			s.Equal(1, countPoint(p, centroids), "run %d: point %v must appear exactly once", run, p)
		}
	}
}

func (s *InitializersSuite) TestSmartCentroidsIdenticalPointsReturnsKRepeatedCentroids() {
	points := []kmeans.Point{{1, 1}, {1, 1}, {1, 1}}

	centroids := kmeans.SmartCentroids(points, 3)

	s.Require().Len(centroids, 3)
	for _, c := range centroids {
		s.Equal(kmeans.Point{1, 1}, c)
	}
}

func (s *InitializersSuite) TestSmartCentroidsFewerDistinctPointsThanKReturnsKWithEveryDistinctPoint() {
	points := []kmeans.Point{{1, 1}, {1, 1}, {5, 5}, {5, 5}}

	for run := 0; run < 50; run++ {
		centroids := kmeans.SmartCentroids(points, 3)

		s.Require().Len(centroids, 3, "run %d", run)
		s.True(pointInSlice(kmeans.Point{1, 1}, centroids), "run %d: %v", run, centroids)
		s.True(pointInSlice(kmeans.Point{5, 5}, centroids), "run %d: %v", run, centroids)
	}
}

func invalidInitializerInputs() []struct {
	name   string
	points []kmeans.Point
	k      int
} {
	return []struct {
		name   string
		points []kmeans.Point
		k      int
	}{
		{"nil points", nil, 1},
		{"empty points", []kmeans.Point{}, 1},
		{"k is zero", []kmeans.Point{{1, 1}, {2, 2}}, 0},
		{"k is negative", []kmeans.Point{{1, 1}, {2, 2}}, -1},
		{"k exceeds number of points", []kmeans.Point{{1, 1}, {2, 2}}, 3},
		{"zero dimensions", []kmeans.Point{{}, {}}, 1},
		{"mixed dimensions", []kmeans.Point{{1, 1}, {2, 2, 2}, {3, 3}}, 2},
		{"NaN coordinate", []kmeans.Point{{1, 1}, {math.NaN(), 2}}, 1},
		{"+Inf coordinate", []kmeans.Point{{1, 1}, {math.Inf(1), 2}}, 1},
		{"-Inf coordinate", []kmeans.Point{{1, 1}, {2, math.Inf(-1)}}, 2},
	}
}

func (s *InitializersSuite) TestInitializersReturnNilForInvalidInputWithoutPanicking() {
	initializers := map[string]kmeans.InitializeCentroidsFunction{
		"RandomCentroids":    kmeans.RandomCentroids,
		"SmartCentroids":     kmeans.SmartCentroids,
		"NewRandomCentroids": kmeans.NewRandomCentroids(newSeeded(1)),
		"NewSmartCentroids":  kmeans.NewSmartCentroids(newSeeded(1)),
		"NewRandom(nil)":     kmeans.NewRandomCentroids(nil),
		"NewSmart(nil)":      kmeans.NewSmartCentroids(nil),
	}

	for name, initialize := range initializers {
		for _, tc := range invalidInitializerInputs() {
			s.Run(name+"/"+tc.name, func() {
				var centroids []kmeans.Point

				s.Require().NotPanics(func() { centroids = initialize(tc.points, tc.k) })
				s.Nil(centroids)
			})
		}
	}
}

func (s *InitializersSuite) TestInitializersReturnExactlyKCentroidsForValidInput() {
	initializers := map[string]kmeans.InitializeCentroidsFunction{
		"RandomCentroids":   kmeans.RandomCentroids,
		"SmartCentroids":    kmeans.SmartCentroids,
		"NewSmartCentroids": kmeans.NewSmartCentroids(newSeeded(5)),
	}

	for name, initialize := range initializers {
		for k := 1; k <= len(seededPoints); k++ {
			s.Run(fmt.Sprintf("%s/k=%d", name, k), func() {
				s.Len(initialize(seededPoints, k), k)
			})
		}
	}
}

func (s *InitializersSuite) TestSmartCentroidsPicksOneCentroidFromEachFarApartGroup() {
	const far = 1e6

	groupA := []kmeans.Point{{0, 0}, {0, 1}}
	groupB := []kmeans.Point{{far, far}, {far, far + 1}}
	points := append(append([]kmeans.Point{}, groupA...), groupB...)

	// Probability of picking both centroids from one group is ~1e-12 per run.
	for run := 0; run < 100; run++ {
		centroids := kmeans.SmartCentroids(points, 2)

		s.Require().Len(centroids, 2, "run %d", run)

		fromA := pointInSlice(centroids[0], groupA) != pointInSlice(centroids[1], groupA)
		fromB := pointInSlice(centroids[0], groupB) != pointInSlice(centroids[1], groupB)
		s.True(fromA && fromB, "run %d: centroids %v are not from different groups", run, centroids)
	}
}

func countPoint(p kmeans.Point, list []kmeans.Point) int {
	count := 0

	for _, el := range list {
		if reflect.DeepEqual(p, el) {
			count++
		}
	}

	return count
}

// seededPoints has more points than k, so different random draws give different centroids.
var seededPoints = []kmeans.Point{
	{0, 0}, {1, 0}, {0, 1}, {5, 5}, {6, 5}, {5, 6}, {10, 0}, {11, 1}, {0, 10}, {1, 11},
}

func newSeeded(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, seed+1)) // #nosec G404 -- deterministic test seed
}

func (s *InitializersSuite) TestNewInitializersSameSeedGiveSameCentroids() {
	constructors := map[string]func(*rand.Rand) kmeans.InitializeCentroidsFunction{
		"NewRandomCentroids": kmeans.NewRandomCentroids,
		"NewSmartCentroids":  kmeans.NewSmartCentroids,
	}

	for name, newInit := range constructors {
		s.Run(name, func() {
			want := newInit(newSeeded(42))(seededPoints, 4)
			s.Require().Len(want, 4)

			for run := 0; run < 5; run++ {
				s.Equal(want, newInit(newSeeded(42))(seededPoints, 4), "run %d", run)
			}
		})
	}
}

func (s *InitializersSuite) TestNewInitializersDifferentSeedsGiveDifferentCentroids() {
	constructors := map[string]func(*rand.Rand) kmeans.InitializeCentroidsFunction{
		"NewRandomCentroids": kmeans.NewRandomCentroids,
		"NewSmartCentroids":  kmeans.NewSmartCentroids,
	}

	for name, newInit := range constructors {
		s.Run(name, func() {
			first := newInit(newSeeded(1))(seededPoints, 3)
			differs := false

			for seed := uint64(2); seed <= 20 && !differs; seed++ {
				differs = !reflect.DeepEqual(first, newInit(newSeeded(seed))(seededPoints, 3))
			}

			s.True(differs, "20 seeds all gave %v", first)
		})
	}
}

func (s *InitializersSuite) TestNewInitializersReturnValidCentroids() {
	for _, r := range map[string]*rand.Rand{"seeded": newSeeded(7), "nil uses global source": nil} {
		random := kmeans.NewRandomCentroids(r)(seededPoints, 4)
		s.Require().Len(random, 4)
		for i, c := range random {
			s.True(pointInSlice(c, seededPoints), "random centroid %v not in dataset", c)
			s.False(pointInSlice(c, random[i+1:]), "random centroid %v repeated", c)
		}

		smart := kmeans.NewSmartCentroids(r)(seededPoints, 4)
		s.Require().Len(smart, 4)
		for _, c := range smart {
			s.True(pointInSlice(c, seededPoints), "smart centroid %v not in dataset", c)
		}
	}
}

func (s *InitializersSuite) TestNewSmartCentroidsKeepsSmartCentroidsGuarantees() {
	identical := []kmeans.Point{{1, 1}, {1, 1}, {1, 1}}
	s.Len(kmeans.NewSmartCentroids(newSeeded(3))(identical, 3), 3)

	mixed := []kmeans.Point{{1, 1}, {2, 2, 2}}
	s.Nil(kmeans.NewSmartCentroids(newSeeded(3))(mixed, 2))

	s.Len(kmeans.SmartCentroids([]kmeans.Point{{1, 1}, {2, 2}}, 1), 1)
}

func (s *InitializersSuite) TestKMeansWithSeededInitializerIsReproducible() {
	for _, newInit := range []func(*rand.Rand) kmeans.InitializeCentroidsFunction{
		kmeans.NewRandomCentroids, kmeans.NewSmartCentroids,
	} {
		wantC, wantA, err := kmeans.KMeans(seededPoints, 3, 100, newInit(newSeeded(99)))
		s.Require().NoError(err)

		for run := 0; run < 5; run++ {
			c, a, runErr := kmeans.KMeans(seededPoints, 3, 100, newInit(newSeeded(99)))
			s.Require().NoError(runErr)
			s.Equal(wantC, c, "run %d", run)
			s.Equal(wantA, a, "run %d", run)
		}
	}
}

func (s *InitializersSuite) TestSmartCentroidsNeverRepeatsDistinctPointsWhenEnoughExist() {
	points := []kmeans.Point{{0}, {0}, {0}, {0}, {1}, {2}}

	for run := 0; run < 200; run++ {
		centroids := kmeans.SmartCentroids(points, 3)

		s.Require().Len(centroids, 3, "run %d", run)

		for _, c := range centroids {
			s.Equal(1, countPoint(c, centroids), "run %d: %v repeats", run, centroids)
		}
	}
}

func (s *InitializersSuite) TestSmartCentroidsHugeCoordinatesReturnKCentroids() {
	huge := math.MaxFloat64
	points := []kmeans.Point{{-huge, -huge}, {huge, huge}, {0, 0}, {huge, -huge}}

	for run := 0; run < 50; run++ {
		s.Require().Len(kmeans.SmartCentroids(points, 4), 4, "run %d", run)
	}
}
