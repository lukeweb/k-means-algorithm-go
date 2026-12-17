package kmeans_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

func smartBenchmarkPoints(n, dims int) []kmeans.Point {
	r := rand.New(rand.NewPCG(1, 2)) // #nosec G404 -- deterministic benchmark data
	points := make([]kmeans.Point, n)

	for i := range points {
		points[i] = make(kmeans.Point, dims)
		for j := range points[i] {
			points[i][j] = r.Float64() * 100
		}
	}

	return points
}

func BenchmarkSmartCentroids(b *testing.B) {
	points := smartBenchmarkPoints(10_000, 8)

	for _, k := range []int{8, 32} {
		b.Run(fmt.Sprintf("n=10000/dims=8/k=%d", k), func(b *testing.B) {
			b.ReportAllocs()

			for i := 0; i < b.N; i++ {
				init := kmeans.NewSmartCentroids(rand.New(rand.NewPCG(7, 8))) // #nosec G404 -- deterministic benchmark seed
				if len(init(points, k)) != k {
					b.Fatal("wrong number of centroids")
				}
			}
		})
	}
}
