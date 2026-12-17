package kmeans

import (
	"math"
	"testing"

	"github.com/stretchr/testify/suite"
)

type KmeansSuite struct {
	suite.Suite
}

func TestKmeansSuite(t *testing.T) {
	suite.Run(t, new(KmeansSuite))
}

// findClosestIndex returns the index of the centroid closest to point.
func findClosestIndex(point Point, centroids []Point) int {
	data := newDataset([]Point{point}, centroids)
	index, _ := data.closest(data.scaled[0], data.scale(centroids))

	return index
}

func (s *KmeansSuite) TestFindClosestIndexSingleCentroid() {
	point := Point{1, 1}
	centroids := []Point{{0, 0}}

	result := findClosestIndex(point, centroids)

	s.Equal(0, result)
}

func (s *KmeansSuite) TestFindClosestIndexCloserToFirst() {
	point := Point{1, 1}
	centroids := []Point{
		{0, 0},
		{5, 5},
	}

	result := findClosestIndex(point, centroids)

	s.Equal(0, result)
}

func (s *KmeansSuite) TestFindClosestIndexCloserToSecond() {
	point := Point{4, 4}
	centroids := []Point{
		{0, 0},
		{5, 5},
	}

	result := findClosestIndex(point, centroids)

	s.Equal(1, result)
}

func (s *KmeansSuite) TestFindClosestIndexExactMatch() {
	point := Point{3, 3}
	centroids := []Point{
		{0, 0},
		{3, 3},
		{6, 6},
	}

	result := findClosestIndex(point, centroids)

	s.Equal(1, result)
}

func (s *KmeansSuite) TestFindClosestIndexTieReturnsFirst() {
	point := Point{1, 1}
	centroids := []Point{
		{0, 2},
		{2, 0},
	}

	result := findClosestIndex(point, centroids)

	s.Equal(0, result)
}

func (s *KmeansSuite) TestFindClosestIndexAllDistancesOverflowReturnsFirst() {
	point := Point{0}
	centroids := []Point{{-1e200}, {1e200}}

	s.Equal(0, findClosestIndex(point, centroids))
}

func (s *KmeansSuite) TestFindClosestIndexComparesDistancesWhoseSquaresOverflow() {
	s.Equal(1, findClosestIndex(Point{0, 0}, []Point{{0, 1e300}, {1e200, 0}}))
	s.Equal(1, findClosestIndex(Point{math.MaxFloat64}, []Point{{-math.MaxFloat64}, {0}, {-1e300}}))
}

func (s *KmeansSuite) TestFindClosestIndexFiniteDistanceBeatsEarlierOverflow() {
	point := Point{1e200}
	centroids := []Point{{-1e200}, {1e200}}

	s.Equal(1, findClosestIndex(point, centroids))
}

func (s *KmeansSuite) TestFindClosestIndexHigherDimensions() {
	point := Point{1, 2, 3}
	centroids := []Point{
		{10, 10, 10},
		{1, 2, 4},
		{0, 0, 0},
	}

	result := findClosestIndex(point, centroids)

	s.Equal(1, result)
}

// fixedCentroids returns an initializer that ignores the dataset and always
// returns deep copies of the given centroids, which makes KMeans deterministic
// and keeps the centroids from sharing memory with the input points.
func fixedCentroids(centroids ...Point) InitializeCentroidsFunction {
	return func(_ []Point, _ int) []Point {
		result := make([]Point, len(centroids))
		for i, c := range centroids {
			result[i] = append(Point(nil), c...)
		}

		return result
	}
}

func twoBlobs() []Point {
	return []Point{
		{0, 0}, {0, 1}, {1, 0},
		{10, 10}, {10, 11}, {11, 10},
	}
}

func (s *KmeansSuite) TestKMeansTwoSeparatedBlobs() {
	points := twoBlobs()

	centroids, assignments, err := KMeans(points, 2, 10, fixedCentroids(Point{0, 0}, Point{10, 10}))
	s.Require().NoError(err)

	s.Equal([]int{0, 0, 0, 1, 1, 1}, assignments)
	s.Require().Len(centroids, 2)
	s.InDeltaSlice(Point{1.0 / 3, 1.0 / 3}, centroids[0], 1e-9)
	s.InDeltaSlice(Point{31.0 / 3, 31.0 / 3}, centroids[1], 1e-9)
}

func (s *KmeansSuite) TestKMeansSingleClusterIsMeanOfAllPoints() {
	points := []Point{{0, 0}, {2, 4}, {4, 8}}

	centroids, assignments, err := KMeans(points, 1, 5, fixedCentroids(Point{0, 0}))
	s.Require().NoError(err)

	s.Equal([]int{0, 0, 0}, assignments)
	s.Require().Len(centroids, 1)
	s.InDeltaSlice(Point{2, 4}, centroids[0], 1e-9)
}

func (s *KmeansSuite) TestKMeansKEqualsNumberOfPointsGivesZeroError() {
	points := []Point{{0, 0}, {5, 5}, {9, 9}}

	centroids, assignments, err := KMeans(points, 3, 3, fixedCentroids(points[0], points[1], points[2]))
	s.Require().NoError(err)

	s.Equal([]int{0, 1, 2}, assignments)
	s.Require().Len(centroids, 3)

	for i, c := range centroids {
		s.InDeltaSlice(points[i], c, 1e-9)
	}
}

func (s *KmeansSuite) TestKMeansZeroIterationsReturnsInitialCentroidsAndNearestAssignments() {
	points := twoBlobs()

	centroids, assignments, err := KMeans(points, 2, 0, fixedCentroids(Point{0, 0}, Point{10, 10}))
	s.Require().NoError(err)

	s.Equal([]Point{{0, 0}, {10, 10}}, centroids)
	s.Equal([]int{0, 0, 0, 1, 1, 1}, assignments, "points are assigned to the nearest initial centroid")
}

// Assignments must be computed after the last centroid update, not before it.
func (s *KmeansSuite) TestKMeansAssignmentsMatchCentroidsAfterLastUpdate() {
	points := []Point{{0}, {2}, {3}, {10}}

	centroids, assignments, err := KMeans(points, 2, 1, fixedCentroids(Point{0}, Point{3}))
	s.Require().NoError(err)

	s.Require().Len(centroids, 2)
	s.InDeltaSlice(Point{0}, centroids[0], 1e-9)
	s.InDeltaSlice(Point{5}, centroids[1], 1e-9)
	s.Equal([]int{0, 0, 1, 1}, assignments, "{2} is nearer to {0} than to {5}")
}

func (s *KmeansSuite) TestKMeansEveryAssignmentIsTheNearestReturnedCentroid() {
	points := make([]Point, 40)
	for i := range points {
		points[i] = Point{float64(i * 7 % 13), float64(i * 5 % 11), float64(i * 3 % 7)}
	}

	for _, iterations := range []int{0, 1, 2, 3, 5, 100} {
		for _, k := range []int{1, 2, 3, 5} {
			centroids, assignments, err := KMeans(points, k, iterations, fixedCentroids(points[:k]...))
			s.Require().NoError(err, "iterations=%d k=%d", iterations, k)

			for i, p := range points {
				s.Equal(findClosestIndex(p, centroids), assignments[i],
					"iterations=%d k=%d point %d %v", iterations, k, i, p)
			}
		}
	}
}

func (s *KmeansSuite) TestKMeansKeepsIteratingAfterEmptyCluster() {
	// The second centroid starts far away, so its cluster is empty in the first update.
	points := []Point{{0, 0}, {1, 1}, {2, 2}, {9, 9}, {10, 10}}

	centroids, assignments, err := KMeans(points, 2, 20, fixedCentroids(Point{0, 0}, Point{100, 100}))
	s.Require().NoError(err)

	s.Require().Len(centroids, 2)
	s.Equal(assignments[0], assignments[1])
	s.Equal(assignments[1], assignments[2])
	s.Equal(assignments[3], assignments[4])
	s.NotEqual(assignments[0], assignments[3], "both clusters end up used")
}

func (s *KmeansSuite) TestKMeansAssignmentsHaveValidLengthAndRange() {
	points := twoBlobs()
	k := 2

	_, assignments, err := KMeans(points, k, 10, fixedCentroids(Point{0, 0}, Point{10, 10}))
	s.Require().NoError(err)

	s.Len(assignments, len(points))

	for i, a := range assignments {
		s.GreaterOrEqual(a, 0, "assignment %d", i)
		s.Less(a, k, "assignment %d", i)
	}
}

func (s *KmeansSuite) TestKMeansDistanceOverflowDoesNotPanic() {
	points := []Point{{1e200}, {-1e200}, {0}}
	var centroids []Point
	var assignments []int
	var err error

	s.NotPanics(func() {
		centroids, assignments, err = KMeans(points, 2, 1, fixedCentroids(Point{1e200}, Point{-1e200}))
	})
	s.Require().NoError(err, "1e200 is a valid finite value")
	s.Len(centroids, 2)
	s.Len(assignments, 3)
	for _, assignment := range assignments {
		s.GreaterOrEqual(assignment, 0)
		s.Less(assignment, 2)
	}
}

func (s *KmeansSuite) TestKMeansMaxFloatValuesDoNotPanic() {
	points := []Point{{math.MaxFloat64}, {-math.MaxFloat64}, {0}}

	var err error

	s.NotPanics(func() {
		_, _, err = KMeans(points, 2, 1, fixedCentroids(Point{math.MaxFloat64}, Point{-math.MaxFloat64}))
	})
	s.NoError(err, "±MaxFloat64 are valid finite values")
}

func (s *KmeansSuite) TestKMeansReturnsFiniteCentroidsWhenSumOfPointsOverflows() {
	points := []Point{{math.MaxFloat64}, {math.MaxFloat64 / 2}}

	centroids, _, err := KMeans(points, 1, 1, fixedCentroids(Point{0}))
	s.Require().NoError(err)

	s.Require().Len(centroids, 1)
	s.InDelta(0.75, centroids[0][0]/math.MaxFloat64, 1e-9)
}

func (s *KmeansSuite) TestKMeansConvergedResultIsStableWithMoreIterations() {
	points := twoBlobs()
	initializer := fixedCentroids(Point{0, 0}, Point{10, 10})

	fewCentroids, fewAssignments, err := KMeans(points, 2, 5, initializer)
	s.Require().NoError(err)
	manyCentroids, manyAssignments, err := KMeans(points, 2, 50, initializer)
	s.Require().NoError(err)

	s.Equal(fewCentroids, manyCentroids)
	s.Equal(fewAssignments, manyAssignments)
}

func (s *KmeansSuite) TestKMeansEmptyClusterIsRelocatedToFarthestPoint() {
	// Every point is closest to the first centroid, so the second cluster is empty.
	points := []Point{{0, 0}, {1, 1}, {2, 2}}

	centroids, _, err := KMeans(points, 2, 1, fixedCentroids(Point{0, 0}, Point{50, 50}))
	s.Require().NoError(err)

	s.Require().Len(centroids, 2)
	s.InDeltaSlice(Point{1, 1}, centroids[0], 1e-9, "mean of all points")
	s.InDeltaSlice(Point{0, 0}, centroids[1], 1e-9, "moved to the point farthest from {1,1}")
}

func (s *KmeansSuite) TestKMeansSeveralEmptyClustersMoveToDifferentPoints() {
	testCases := map[string]struct {
		points  []Point
		initial []Point
	}{
		"two empty clusters": {
			points:  []Point{{0}, {1}, {2}},
			initial: []Point{{0}, {100}, {101}},
		},
		"farthest location occurs twice in the data": {
			points:  []Point{{0}, {0}, {1}, {2}},
			initial: []Point{{1}, {100}, {101}},
		},
		"three empty clusters in 2D": {
			points:  []Point{{0, 0}, {0, 4}, {4, 0}, {4, 4}},
			initial: []Point{{0, 0}, {90, 90}, {91, 91}, {92, 92}},
		},
	}

	for name, testCase := range testCases {
		s.Run(name, func() {
			k := len(testCase.initial)

			centroids, _, err := KMeans(testCase.points, k, 1, fixedCentroids(testCase.initial...))
			s.Require().NoError(err)

			s.Len(centroids, k)
			s.Equal(k, countDistinctPoints(centroids, k), "duplicate centroids: %v", centroids)
		})
	}
}

func (s *KmeansSuite) TestKMeansRecoversEveryLocationAfterSeveralEmptyClusters() {
	points := []Point{{0}, {1}, {2}}

	centroids, _, err := KMeans(points, 3, 10, fixedCentroids(Point{0}, Point{100}, Point{101}))
	s.Require().NoError(err)

	s.ElementsMatch(points, centroids)
}

func (s *KmeansSuite) TestRelocateEmptyCentroidsMovesToPointFarthestFromOtherCentroids() {
	// {9} is nearest to the old position of the empty centroid, but farthest from the one in use.
	centroids := []Point{{0}, {10}}
	points := []Point{{0}, {1}, {9}}

	s.True(relocateEmptyCentroids(newDataset(points, nil), centroids, []int{1}))

	s.Equal([]Point{{0}, {9}}, centroids)
}

func (s *KmeansSuite) TestRelocateEmptyCentroidsWithoutEmptyClusterIsNoop() {
	centroids := []Point{{3, 3}}

	s.False(relocateEmptyCentroids(newDataset([]Point{{0, 0}}, nil), centroids, nil))

	s.Equal([]Point{{3, 3}}, centroids)
}

func (s *KmeansSuite) TestRelocateEmptyCentroidsKeepsPositionWhenNoPointIsFartherAway() {
	centroids := []Point{{0}, {1}, {7}}
	points := []Point{{0}, {0}, {1}}

	s.False(relocateEmptyCentroids(newDataset(points, nil), centroids, []int{2}))

	s.Equal([]Point{{0}, {1}, {7}}, centroids)
}

func (s *KmeansSuite) TestRelocateEmptyCentroidsDoesNotAliasPoints() {
	centroids := []Point{{0, 0}, {1, 1}}
	points := []Point{{0, 0}, {1, 1}, {5, 5}}

	relocateEmptyCentroids(newDataset(points, nil), centroids, []int{1})
	centroids[1][0] = 99

	s.Equal(Point{5, 5}, points[2], "relocated centroid must be a copy of the point")
}

// aliasingCentroids returns an initializer that returns the input points at the given
// indexes without copying them, like RandomCentroids and SmartCentroids do.
func aliasingCentroids(indexes ...int) InitializeCentroidsFunction {
	return func(points []Point, _ int) []Point {
		result := make([]Point, len(indexes))
		for i, idx := range indexes {
			result[i] = points[idx]
		}

		return result
	}
}

func deepCopy(points []Point) []Point {
	result := make([]Point, len(points))
	for i, p := range points {
		result[i] = append(Point(nil), p...)
	}

	return result
}

func (s *KmeansSuite) TestKMeansDoesNotMutateInputOnEmptyCluster() {
	// Both initial centroids are {0,0}; ties go to index 0, so cluster 1 is empty and
	// its centroid is relocated to {10,10}. That must not write into points[1], which the centroid came from.
	points := []Point{{0, 0}, {0, 0}, {10, 10}}
	original := deepCopy(points)

	centroids, _, err := KMeans(points, 2, 2, aliasingCentroids(0, 1))
	s.Require().NoError(err)

	s.Equal(original, points, "input points must not be modified")
	s.Require().Len(centroids, 2)
}

func (s *KmeansSuite) TestKMeansDoesNotMutateInputWithBuiltInInitializers() {
	initializers := map[string]InitializeCentroidsFunction{
		"RandomCentroids": RandomCentroids,
		"SmartCentroids":  SmartCentroids,
	}

	for name, initializer := range initializers {
		// RandomCentroids picks both {0,0} points in about 1 of 3 runs, which empties a cluster.
		for run := 0; run < 50; run++ {
			points := []Point{{0, 0}, {0, 0}, {10, 10}}
			original := deepCopy(points)

			_, _, err := KMeans(points, 2, 3, initializer)
			s.Require().NoError(err, "%s, run %d", name, run)

			s.Require().Equal(original, points, "%s, run %d: input points must not be modified", name, run)
		}
	}
}

func (s *KmeansSuite) TestKMeansReturnedCentroidsDoNotAliasInput() {
	for _, iterations := range []int{0, 1, 5} {
		// Initial centroids {0,0},{0,0},{10,10} leave cluster 1 empty, so its centroid is relocated.
		points := []Point{{0, 0}, {0, 0}, {10, 10}, {20, 20}}
		original := deepCopy(points)

		centroids, _, err := KMeans(points, 3, iterations, aliasingCentroids(0, 1, 2))
		s.Require().NoError(err, "iterations=%d", iterations)
		for _, c := range centroids {
			for j := range c {
				c[j] = -1
			}
		}

		s.Equal(original, points, "iterations=%d: changing returned centroids must not change input", iterations)
	}
}
