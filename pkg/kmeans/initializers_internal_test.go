package kmeans

import (
	"math"
	"testing"
)

// fakeRand is a deterministic randSource: Float64 returns float, IntN returns intN (clamped to n-1)
// and Perm returns the identity permutation.
type fakeRand struct {
	float float64
	intN  int
}

func (f fakeRand) Perm(n int) []int {
	perm := make([]int, n)
	for i := range perm {
		perm[i] = i
	}

	return perm
}

func (f fakeRand) IntN(n int) int { return min(f.intN, n-1) }

func (f fakeRand) Float64() float64 { return f.float }

func TestSmartCentroidsDeterministicSelection(t *testing.T) {
	huge := math.MaxFloat64

	testCases := []struct {
		name   string
		src    fakeRand
		points []Point
		k      int
		want   []Point
	}{
		{
			name:   "zero threshold never picks a point at zero distance",
			src:    fakeRand{float: 0, intN: 0},
			points: []Point{{0}, {0}, {5}},
			k:      2,
			want:   []Point{{0}, {5}},
		},
		{
			name:   "zero threshold skips every leading duplicate of the first centroid",
			src:    fakeRand{float: 0, intN: 2},
			points: []Point{{1}, {1}, {1}, {9}},
			k:      2,
			want:   []Point{{1}, {9}},
		},
		{
			name:   "threshold above the total falls back to the last point at positive distance",
			src:    fakeRand{float: 2, intN: 0},
			points: []Point{{0}, {3}, {4}, {0}},
			k:      2,
			want:   []Point{{0}, {4}},
		},
		{
			name:   "threshold at the total picks the last point at positive distance",
			src:    fakeRand{float: 1, intN: 0},
			points: []Point{{0}, {3}, {4}, {0}},
			k:      2,
			want:   []Point{{0}, {4}},
		},
		{
			name:   "middle threshold picks by cumulative weight",
			src:    fakeRand{float: 0.5, intN: 0},
			points: []Point{{0}, {1}, {2}},
			k:      2,
			want:   []Point{{0}, {2}}, // weights 1 and 4, threshold 2.5
		},
		{
			name:   "overflowing sum of distances falls back to a uniform pick among positive distances",
			src:    fakeRand{float: 0.9, intN: 0},
			points: []Point{{-huge}, {-huge}, {huge}, {0}},
			k:      2,
			want:   []Point{{-huge}, {huge}},
		},
		{
			name:   "overflowing distances pick the nth positive-distance point",
			src:    fakeRand{float: 0.9, intN: 0},
			points: []Point{{-huge}, {0}, {huge}},
			k:      2,
			want:   []Point{{-huge}, {0}},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := smartCentroids(tc.src, tc.points, tc.k)

			if len(got) != len(tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}

			for i := range got {
				if got[i][0] != tc.want[i][0] {
					t.Fatalf("got %v, want %v", got, tc.want)
				}
			}
		})
	}
}

func TestSmartCentroidsOverflowPicksSecondPositiveWhenIndexAdvances(t *testing.T) {
	huge := math.MaxFloat64
	points := []Point{{-huge}, {0}, {huge}}

	got := smartCentroids(fakeRand{intN: 1}, points, 2)

	if len(got) != 2 || got[1][0] != huge {
		t.Fatalf("got %v, want second centroid %v", got, huge)
	}
}

func TestSmartCentroidsAlwaysReturnsKCentroidsWithHugeValues(t *testing.T) {
	huge := math.MaxFloat64
	points := []Point{{-huge, huge}, {huge, -huge}, {0, 0}, {huge, huge}, {-huge, -huge}}

	for _, f := range []float64{0, 0.3, 0.999999, 1, 5} {
		for first := range points {
			got := smartCentroids(fakeRand{float: f, intN: first}, points, len(points))
			if len(got) != len(points) {
				t.Fatalf("float %v first %d: got %d centroids", f, first, len(got))
			}
		}
	}
}
