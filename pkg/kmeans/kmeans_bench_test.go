package kmeans_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

// benchmarkPoints returns n seeded, uniformly distributed points, which rarely converge early.
func benchmarkPoints(n, dimensions int) []kmeans.Point {
	r := rand.New(rand.NewPCG(1, 2)) // #nosec G404 -- reproducible benchmark data
	points := make([]kmeans.Point, n)

	for i := range points {
		points[i] = make(kmeans.Point, dimensions)
		for j := range points[i] {
			points[i][j] = r.Float64()
		}
	}

	return points
}

func BenchmarkKMeans(b *testing.B) {
	const (
		dimensions = 8
		iterations = 20
	)

	firstK := func(points []kmeans.Point, k int) []kmeans.Point { return points[:k] }
	points := benchmarkPoints(10_000, dimensions)

	for _, k := range []int{8, 32} {
		b.Run(fmt.Sprintf("n=%d/d=%d/k=%d", len(points), dimensions, k), func(b *testing.B) {
			b.ReportAllocs()

			for range b.N {
				if _, _, err := kmeans.KMeans(points, k, iterations, firstK); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
