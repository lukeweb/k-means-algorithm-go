package kmeans_test

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

// firstAndLast starts from the first and the last point, so the example output does not depend on random values.
func firstAndLast(points []kmeans.Point, _ int) []kmeans.Point {
	return []kmeans.Point{points[0], points[len(points)-1]}
}

func ExampleKMeans() {
	points := []kmeans.Point{{1, 1}, {1, 2}, {2, 1}, {9, 9}, {9, 10}, {10, 9}}

	centroids, assignments, err := kmeans.KMeans(points, 2, 10, firstAndLast)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	fmt.Printf("%.2f\n", centroids)
	fmt.Println(assignments)
	// Output:
	// [[1.33 1.33] [9.33 9.33]]
	// [0 0 0 1 1 1]
}

func ExampleCalculateSSE() {
	points := []kmeans.Point{{0, 0}, {2, 0}, {10, 10}}
	centroids := []kmeans.Point{{1, 0}, {10, 10}}
	assignments := []int{0, 0, 1}

	sse, err := kmeans.CalculateSSE(points, centroids, assignments)
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	fmt.Println(sse)
	// Output: 2
}

func ExampleValidatePoints() {
	err := kmeans.ValidatePoints([]kmeans.Point{{1, 2}, {3}}, 2)
	fmt.Println(errors.Is(err, kmeans.ErrInconsistentDimensions))

	err = kmeans.ValidatePoints([]kmeans.Point{{1, 2}, {3, 4}}, 2)
	fmt.Println(err)
	// Output:
	// true
	// <nil>
}

func ExampleNewSmartCentroids() {
	points := []kmeans.Point{{1, 1}, {1, 2}, {2, 1}, {9, 9}, {9, 10}, {10, 9}}

	// #nosec G404 -- non-crypto seeding
	first := kmeans.NewSmartCentroids(rand.New(rand.NewPCG(1, 2)))(points, 2)
	// #nosec G404 -- non-crypto seeding
	second := kmeans.NewSmartCentroids(rand.New(rand.NewPCG(1, 2)))(points, 2)

	fmt.Println(slices.EqualFunc(first, second, slices.Equal))
	// Output: true
}
