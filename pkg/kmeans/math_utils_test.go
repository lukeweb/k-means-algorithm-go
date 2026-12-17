package kmeans

import (
	"math"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
)

var distanceTestsCases = []struct {
	name     string
	p, q     Point
	expected float64
}{
	{"2D: basic", Point{0, 0}, Point{3, 4}, 25.0},
	{"2D: same point", Point{1, 2}, Point{1, 2}, 0.0},
	{"2D: negative", Point{-1, -1}, Point{1, 1}, 8.0},

	{"3D: basic", Point{0, 0, 0}, Point{1, 2, 2}, 9.0},
	{"3D: arbitrary", Point{1, 1, 1}, Point{4, 5, 6}, 50.0},
	{"3D: same", Point{5, 5, 5}, Point{5, 5, 5}, 0.0},

	{"5D: mirrored", Point{1, 2, 3, 4, 5}, Point{5, 4, 3, 2, 1}, 40.0},
	{"5D: ones", Point{0, 0, 0, 0, 0}, Point{1, 1, 1, 1, 1}, 5.0},
	{"5D: same", Point{1, 2, 3, 4, 5}, Point{1, 2, 3, 4, 5}, 0.0},

	{"1D: basic", Point{1}, Point{4}, 9.0},
	{"1D: same", Point{7}, Point{7}, 0.0},
	{"fractional values", Point{0.5, 0.5}, Point{1.5, 2.5}, 5.0},
	{"empty points", Point{}, Point{}, 0.0},
}

var meanTestsCases = []struct {
	name     string
	points   []Point
	expected Point
}{
	{"2D: avg center", []Point{{0, 0}, {2, 2}}, Point{1, 1}},
	{"2D: avg multiple", []Point{{1, 2}, {3, 4}, {5, 6}}, Point{3, 4}},
	{"2D: opposite", []Point{{-1, -1}, {1, 1}}, Point{0, 0}},

	{"3D: avg origin", []Point{{0, 0, 0}, {6, 6, 6}}, Point{3, 3, 3}},
	{"3D: step", []Point{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, Point{4, 5, 6}},
	{"3D: zero", []Point{{-2, -2, -2}, {2, 2, 2}}, Point{0, 0, 0}},

	{"5D: mirrored", []Point{{1, 2, 3, 4, 5}, {5, 4, 3, 2, 1}}, Point{3, 3, 3, 3, 3}},
	{"5D: range", []Point{{0, 0, 0, 0, 0}, {10, 10, 10, 10, 10}}, Point{5, 5, 5, 5, 5}},
	{"5D: arithmetic", []Point{{2, 4, 6, 8, 10}, {4, 6, 8, 10, 12}, {6, 8, 10, 12, 14}}, Point{4, 6, 8, 10, 12}},

	{"single point", []Point{{3, 4}}, Point{3, 4}},
	{"1D: avg", []Point{{1}, {2}, {6}}, Point{3}},
	{"fractional and negative", []Point{{-1.5, 0.5}, {0.5, 1.5}}, Point{-0.5, 1}},
}

var minTestCases = []struct {
	name     string
	points   []Point
	expected Point
}{
	{"2D: min left corner", []Point{{0, 0}, {2, 2}}, Point{0, 0}},
	{"2D: various", []Point{{1, 2}, {3, 1}, {5, 6}}, Point{1, 1}},
	{"2D: negatives", []Point{{-1, -3}, {1, -2}}, Point{-1, -3}},

	{"3D: origin min", []Point{{0, 0, 0}, {6, 6, 6}}, Point{0, 0, 0}},
	{"3D: scattered", []Point{{4, 5, 6}, {1, 2, 3}, {7, 8, 9}}, Point{1, 2, 3}},
	{"3D: negatives", []Point{{-2, -5, -1}, {-1, -2, -3}}, Point{-2, -5, -3}},

	{"5D: mirrored", []Point{{1, 2, 3, 4, 5}, {5, 4, 3, 2, 1}}, Point{1, 2, 3, 2, 1}},
	{"5D: zeros and tens", []Point{{0, 0, 0, 0, 0}, {10, 10, 10, 10, 10}}, Point{0, 0, 0, 0, 0}},
	{"5D: mixed", []Point{{4, 6, 8, 10, 12}, {2, 4, 6, 8, 10}, {6, 8, 10, 12, 14}}, Point{2, 4, 6, 8, 10}},

	{"single point", []Point{{3, 4}}, Point{3, 4}},
	{"1D: min", []Point{{5}, {-2}, {9}}, Point{-2}},
	{"fractional and negative", []Point{{-1.5, 0.5}, {0.5, -1.5}}, Point{-1.5, -1.5}},
}

var maxTestCases = []struct {
	name     string
	points   []Point
	expected Point
}{
	{"2D: max right corner", []Point{{0, 0}, {2, 2}}, Point{2, 2}},
	{"2D: various", []Point{{1, 2}, {3, 1}, {5, 6}}, Point{5, 6}},
	{"2D: negatives", []Point{{-1, -3}, {-2, -2}}, Point{-1, -2}},

	{"3D: origin max", []Point{{0, 0, 0}, {6, 6, 6}}, Point{6, 6, 6}},
	{"3D: scattered", []Point{{4, 5, 6}, {1, 2, 3}, {7, 8, 9}}, Point{7, 8, 9}},
	{"3D: negatives", []Point{{-2, -5, -1}, {-1, -2, -3}}, Point{-1, -2, -1}},

	{"5D: mirrored", []Point{{1, 2, 3, 4, 5}, {5, 4, 3, 2, 1}}, Point{5, 4, 3, 4, 5}},
	{"5D: zeros and tens", []Point{{0, 0, 0, 0, 0}, {10, 10, 10, 10, 10}}, Point{10, 10, 10, 10, 10}},
	{"5D: mixed", []Point{{4, 6, 8, 10, 12}, {2, 4, 6, 8, 10}, {6, 8, 10, 12, 14}}, Point{6, 8, 10, 12, 14}},

	{"single point", []Point{{3, 4}}, Point{3, 4}},
	{"1D: max", []Point{{5}, {-2}, {9}}, Point{9}},
	{"fractional and negative", []Point{{-1.5, 0.5}, {0.5, -1.5}}, Point{0.5, 0.5}},
}

func TestDistanceCalculation(t *testing.T) {
	for _, testCase := range distanceTestsCases {
		t.Run(testCase.name, func(t *testing.T) {
			actual, err := distanceSquared(testCase.p, testCase.q)

			assert.NoError(t, err)
			assert.InDelta(t, testCase.expected, actual, 1e-9)
		})
	}
}

func TestDistanceSquaredReturnsErrorOnMismatchedDimensions(t *testing.T) {
	testCases := []struct {
		name    string
		p, q    Point
		details string
	}{
		{"p has more dimensions", Point{1, 2}, Point{100}, "2 and 1 dimensions"},
		{"q has more dimensions", Point{100}, Point{1, 2}, "1 and 2 dimensions"},
		{"one point is empty", Point{}, Point{1}, "0 and 1 dimensions"},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			actual, err := distanceSquared(testCase.p, testCase.q)

			assert.ErrorIs(t, err, ErrInconsistentDimensions)
			assert.ErrorContains(t, err, testCase.details)
			assert.Zero(t, actual)
		})
	}
}

func TestClusterMeansUpdate(t *testing.T) {
	for _, testCase := range meanTestsCases {
		t.Run(testCase.name, func(t *testing.T) {
			dimensions := len(testCase.expected)
			centroids := []Point{make(Point, dimensions)}

			empty, _ := newClusterMeans(1, dimensions).update(testCase.points, centroids, make([]int, len(testCase.points)))

			assert.Empty(t, empty)
			assert.InDeltaSlice(t, testCase.expected, centroids[0], 1e-9)
		})
	}
}

func TestClusterMeansUpdateKeepsClustersApartAcrossCalls(t *testing.T) {
	points := []Point{{0}, {2}, {10}, {20}}
	centroids := []Point{{-1}, {-2}, {-3}}
	means := newClusterMeans(3, 1)

	empty, moved := means.update(points, centroids, []int{0, 0, 2, 2})
	assert.Equal(t, []int{1}, empty)
	assert.InDelta(t, 18, moved, 1e-9, "the centroid of cluster 2 moved farthest, from -3 to 15")
	assert.Equal(t, []Point{{1}, {-2}, {15}}, centroids, "the empty cluster keeps its centroid")

	empty, _ = means.update(points, centroids, []int{0, 1, 1, 1})
	assert.Equal(t, []int{2}, empty)
	assert.InDelta(t, 0, centroids[0][0], 1e-9, "nothing is carried over from the first call")
	assert.InDelta(t, 32.0/3, centroids[1][0], 1e-9)
	assert.Equal(t, Point{15}, centroids[2])
}

func TestClusterMeansUpdateStaysFiniteWhenSumsOverflow(t *testing.T) {
	const largest = math.MaxFloat64

	testCases := []struct {
		name     string
		points   []Point
		expected Point // divided by largest
	}{
		{"positive", []Point{{largest, 1}, {largest / 2, 3}}, Point{0.75, 0}},
		{"negative", []Point{{-largest}, {-largest / 2}}, Point{-0.75}},
		{"mixed signs", []Point{{largest}, {largest}, {-largest}, {-largest}}, Point{0}},
		{"rounding past the largest value", []Point{{largest}, {largest}, {largest}, {largest}, {largest}}, Point{1}},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			// The last point belongs to another cluster and must not affect the mean.
			points := append(slices.Clone(testCase.points), make(Point, len(testCase.expected)))
			assignments := make([]int, len(points))
			assignments[len(points)-1] = 1
			centroids := []Point{make(Point, len(testCase.expected)), make(Point, len(testCase.expected))}

			newClusterMeans(2, len(testCase.expected)).update(points, centroids, assignments)

			assert.True(t, allFinite(centroids[0]), "%v", centroids[0])
			for d, expected := range testCase.expected {
				assert.InDelta(t, expected, centroids[0][d]/largest, 1e-9)
			}
		})
	}
}

func TestFindMinPointsValue(t *testing.T) {
	for _, testCase := range minTestCases {
		t.Run(testCase.name, func(t *testing.T) {
			actual := findMin(testCase.points)
			assert.Equal(t, len(testCase.expected), len(actual))

			for i := range testCase.expected {
				assert.InDelta(t, testCase.expected[i], actual[i], 1e-9, "Mismatch at dimension %d", i)
			}
		})
	}
}

func TestFindMaxPointsValue(t *testing.T) {
	for _, testCase := range maxTestCases {
		t.Run(testCase.name, func(t *testing.T) {
			actual := findMax(testCase.points)
			assert.Equal(t, len(testCase.expected), len(actual))

			for i := range testCase.expected {
				assert.InDelta(t, testCase.expected[i], actual[i], 1e-9, "Mismatch at dimension %d", i)
			}
		})
	}
}

func TestClonePoint(t *testing.T) {
	testCases := []struct {
		name  string
		point Point
	}{
		{"nil", nil},
		{"empty", Point{}},
		{"1D", Point{1}},
		{"3D", Point{1.5, -2, 3}},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			clone := clonePoint(testCase.point)

			assert.Equal(t, testCase.point, clone)

			if len(clone) > 0 {
				clone[0] = 99
				assert.NotEqual(t, testCase.point[0], clone[0], "clone must not share memory")
			}
		})
	}
}

func TestClonePoints(t *testing.T) {
	testCases := []struct {
		name   string
		points []Point
	}{
		{"nil", nil},
		{"empty", []Point{}},
		{"single", []Point{{1, 2}}},
		{"several with nil point", []Point{{1, 2}, nil, {3}}},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			clones := clonePoints(testCase.points)

			assert.Equal(t, testCase.points, clones)

			for i := range clones {
				if len(clones[i]) > 0 {
					clones[i][0] = 99
					assert.NotEqual(t, testCase.points[i][0], clones[i][0], "point %d must not share memory", i)
				}
			}
		})
	}
}
