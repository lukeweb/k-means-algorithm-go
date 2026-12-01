package kmeans

import (
	"math"
	"testing"
)

func TestCountDistinctPoints(t *testing.T) {
	testCases := []struct {
		name   string
		points []Point
		limit  int
		want   int
	}{
		{"all distinct", []Point{{1}, {2}, {3}}, 10, 3},
		{"all identical", []Point{{1, 1}, {1, 1}, {1, 1}}, 10, 1},
		{"some duplicates", []Point{{1, 2}, {2, 1}, {1, 2}, {2, 1}, {3, 3}}, 10, 3},
		{"negative zero equals zero", []Point{{0, 1}, {math.Copysign(0, -1), 1}}, 10, 1},
		{"stops at limit", []Point{{1}, {2}, {3}, {4}}, 2, 2},
		{"order of coordinates matters", []Point{{1, 2}, {2, 1}}, 10, 2},
		{"no points", nil, 3, 0},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := countDistinctPoints(tc.points, tc.limit); got != tc.want {
				t.Errorf("countDistinctPoints(%v, %d) = %d, want %d", tc.points, tc.limit, got, tc.want)
			}
		})
	}
}
