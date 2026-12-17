# K-Means Algorithm in Go

A small, dependency-free (runtime) implementation of the [k-means](https://en.wikipedia.org/wiki/K-means_clustering)
clustering algorithm in Go. It groups n-dimensional points into `k` clusters using squared Euclidean distance.

## Features

- Clustering of 1D, 2D, 3D … n-dimensional points (`kmeans.Point` is a `[]float64`)
- Two centroid initializers:
  - `RandomCentroids` – picks `k` random points at distinct positions in the dataset (values repeat if the data
    contains duplicates)
  - `SmartCentroids` – [k-means++](https://en.wikipedia.org/wiki/K-means%2B%2B) seeding (spreads initial centroids)
  - `NewRandomCentroids(r)` / `NewSmartCentroids(r)` – the same, with your own `math/rand/v2` source for
    reproducible results
- `Fit` with options (tolerance, restarts, …) that also reports the error, iterations and convergence
- Pluggable initialization via `InitializeCentroidsFunction`
- Empty-cluster handling (each empty cluster's centroid moves to the point farthest from the centroids in use)
- Min-max normalization (`NormalizePoints`) to put all dimensions on the `[0, 1]` scale
- Quality metrics: Sum of Squared Errors (`CalculateSSE`) and Mean Squared Error (`CalculateMSE`)
- Input validation (`ValidatePoints`) with sentinel errors usable with `errors.Is`

## Requirements

- Go **1.24.2** or newer

## Installation

```bash
go get github.com/lukeweb/k-means-algorithm-go
```

```go
import "github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
```

## Quick start

Recommended flow: **(optionally) normalize → cluster → evaluate**; every step validates its own input.

```go
package main

import (
	"fmt"
	"log"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

func main() {
	points := []kmeans.Point{
		{1.0, 2.0},
		{1.5, 1.8},
		{5.0, 8.0},
		{8.0, 8.0},
		{1.0, 0.6},
		{9.0, 11.0},
	}

	k := 2
	maxIterations := 100

	// Optional: scale every dimension to [0, 1] so no feature dominates the distance.
	// NormalizePoints validates its input and returns an error for invalid points.
	normalized, err := kmeans.NormalizePoints(points)
	if err != nil {
		log.Fatal(err)
	}

	centroids, assignments, err := kmeans.KMeans(normalized, k, maxIterations, kmeans.SmartCentroids)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("Centroids (normalized space):")
	for _, c := range centroids {
		fmt.Println(c)
	}

	fmt.Println("\nPoint assignments:")
	for i, cluster := range assignments {
		fmt.Printf("point %d %v -> cluster %d\n", i, points[i], cluster)
	}

	mse, err := kmeans.CalculateMSE(normalized, centroids, assignments)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nMSE: %.4f\n", mse)
}
```

## API reference

All symbols live in package `kmeans` (`pkg/kmeans`).

| Symbol | Description |
|---|---|
| `type Point []float64` | A point in n-dimensional space. |
| `type InitializeCentroidsFunction func(points []Point, k int) []Point` | Strategy used by `KMeans` to choose the starting centroids. Must return exactly `k` finite centroids of the points' dimension. |
| `KMeans(points []Point, k, iterations int, init InitializeCentroidsFunction) ([]Point, []int, error)` | Validates the input, then runs k-means for at most `iterations` centroid updates, stopping early once an update leaves every assignment unchanged and relocates no empty cluster. Returns the centroids and, for every input point, the index of its nearest returned centroid, or an error (see below). `iterations = 0` returns the initial centroids with nearest assignments. |
| `Fit(points []Point, k int, opts ...Option) (Result, error)` | Same algorithm as `KMeans`, configured with options (see [Fit and its options](#fit-and-its-options)). `Result` holds `Centroids`, `Assignments`, `SSE`, `Iterations` and `Converged`. |
| `RandomCentroids(points []Point, k int) []Point` | Chooses `k` random points at distinct positions as centroids (values can repeat if the data contains duplicates). Returns `nil` for input that fails `ValidatePoints(points, k)`. |
| `SmartCentroids(points []Point, k int) []Point` | k-means++ initialization. Returns exactly `k` centroids for valid input; with fewer than `k` distinct points some centroids repeat. Never picks a point identical to a chosen centroid while a different point exists (except for the [very small coordinates](#limitations-current-version) that count as zero). Returns `nil` for input that fails `ValidatePoints(points, k)`. |
| `NewRandomCentroids(r *rand.Rand) InitializeCentroidsFunction` | Like `RandomCentroids`, but draws from `r` (`math/rand/v2`): the same seed, points and `k` give the same centroids. `nil` uses the global source. |
| `NewSmartCentroids(r *rand.Rand) InitializeCentroidsFunction` | Like `SmartCentroids`, but draws from `r` (`math/rand/v2`): the same seed, points and `k` give the same centroids. `nil` uses the global source. |
| `NormalizePoints(points []Point) ([]Point, error)` | Returns a new slice with min-max normalized coordinates in `[0, 1]` (`(x-min)/(max-min)`; `0` when a dimension has no spread; ranges that overflow `float64` are handled). Returns `nil` and `ErrNoPoints`, `ErrInvalidNumberOfDimensions`, `ErrInconsistentDimensions` or `ErrInvalidNumericValue` for invalid input; never panics. |
| `ValidatePoints(points []Point, k int) error` | Checks the input before clustering (see errors below). Called by `KMeans`. |
| `CalculateSSE(points, centroids []Point, assignments []int) (float64, error)` | Σ‖xᵢ − c₍ₐᵢ₎‖² – total within-cluster error. Validates its input and returns an error instead of panicking (see below). |
| `CalculateMSE(points, centroids []Point, assignments []int) (float64, error)` | `SSE / len(points)`; same errors as `CalculateSSE`, plus `ErrNoPoints` for an empty dataset. |

### Validation errors

`ValidatePoints` (and therefore `KMeans`) returns the first problem it finds, as one of these sentinel errors.
`NormalizePoints` returns the same errors in the same order, without the `k` checks:

| Error | Condition |
|---|---|
| `ErrNoPoints` | `points` is empty |
| `ErrInvalidNumberOfClusters` | `k <= 0` |
| `ErrNotEnoughPoints` | `len(points) < k` |
| `ErrInvalidNumberOfDimensions` | the first point has 0 dimensions |
| `ErrInconsistentDimensions` | points have different numbers of dimensions |
| `ErrInvalidNumericValue` | a coordinate is `NaN` or `±Inf` |

`KMeans` and `Fit` can additionally return:

| Error | Condition |
|---|---|
| `ErrInvalidIterations` | the maximum number of iterations is negative |
| `ErrNilInitializer` | the initializer is `nil` |
| `ErrNotEnoughDistinctPoints` | the dataset has fewer than `k` distinct points (wrapped with the counts; checked before the initializer runs) |
| `ErrInvalidInitialCentroids` | the initializer did not return exactly `k` finite centroids of the right dimension (wrapped with details) |
| `ErrInvalidTolerance` | the tolerance is negative, `NaN` or infinite (`Fit` only) |
| `ErrInvalidRestarts` | the number of runs is less than 1 (`Fit` only) |
| `ErrNilOption` | an option is `nil` (`Fit` only) |

`CalculateSSE` and `CalculateMSE` return (wrapped with details):

| Error | Condition |
|---|---|
| `ErrInvalidAssignments` | `assignments` does not have exactly one entry per point, or an entry is not in `[0, len(centroids))` |
| `ErrInconsistentDimensions` | a point and its assigned centroid have different numbers of dimensions |
| `ErrInvalidNumericValue` | a point or its assigned centroid contains `NaN` or `±Inf` |
| `ErrNoPoints` | `points` is empty (`CalculateMSE` only; `CalculateSSE` returns `0`) |

```go
if err := kmeans.ValidatePoints(points, k); errors.Is(err, kmeans.ErrNotEnoughPoints) {
	// handle
}
```

### Fit and its options

```go
result, err := kmeans.Fit(points, 3,
	kmeans.WithRestarts(10),    // run 10 times, keep the result with the lowest SSE
	kmeans.WithTolerance(1e-4), // stop once no centroid moves farther than this
)
if err != nil {
	log.Fatal(err)
}
fmt.Println(result.Centroids, result.SSE, result.Converged)
```

| Option | Default | Description |
|---|---|---|
| `WithMaxIterations(n)` | `300` | Maximum number of centroid updates per run. |
| `WithTolerance(t)` | `0` | Stop once an update moves no centroid farther than `t` and every cluster has points. `0` runs until no assignment changes. |
| `WithInitializer(f)` | `SmartCentroids` | How the starting centroids are chosen. |
| `WithRestarts(n)` | `1` | Total number of runs, each with new starting centroids; the lowest SSE wins. |

### Reproducible results

`RandomCentroids` and `SmartCentroids` use the global random source, so every run can give different clusters.
Pass your own seeded `math/rand/v2` source to get the same result every time:

```go
import "math/rand/v2"

r := rand.New(rand.NewPCG(1, 2)) // fixed seed
centroids, assignments, err := kmeans.KMeans(points, 3, 100, kmeans.NewSmartCentroids(r))
```

Use a fresh source with the same seed for each run you want to repeat. A `*rand.Rand` is not safe for concurrent
use, so do not share one initializer (or `r`) between goroutines.

### Custom initializer

Any function matching `InitializeCentroidsFunction` can be used, e.g. for deterministic results in tests.
It must not modify `points`. It may return centroids that share memory with `points`; `KMeans` copies them,
so `KMeans` never changes your data:

```go
firstK := func(points []kmeans.Point, k int) []kmeans.Point {
	centroids := make([]kmeans.Point, k)
	for i := range centroids {
		centroids[i] = append(kmeans.Point(nil), points[i]...) // copy, do not alias input
	}
	return centroids
}

centroids, assignments, err := kmeans.KMeans(points, 2, 100, firstK)
```

## Limitations (current version)

Be aware of the following when using the library in other projects:

- **Invalid input is reported, not panicked on.** `KMeans`, `Fit`, `NormalizePoints`, `CalculateSSE` and
  `CalculateMSE` return errors. The initializers (`RandomCentroids`, `SmartCentroids` and the `New...` variants)
  return `nil` when the input fails `ValidatePoints(points, k)`, so call `ValidatePoints` first if you need the reason.
- **`KMeans` converges exactly, not by tolerance.** It stops once an update changes no assignment and relocates no
  empty cluster, or after `iterations` updates. Use `Fit` for a tolerance, and to see how many iterations ran and
  whether they converged.
- **A run that stops at the maximum number of iterations can leave a cluster without points.** `Fit` reports
  `Converged = false` in that case.
- **Extreme coordinates are slower.** Coordinates of any magnitude work, but distances take longer to compute when a
  non-zero coordinate is above about `1e120` or below about `1e-120`. If the data has coordinates above about
  `1e298`, those below about `1e-313` count as zero.
- **`k` must not exceed the number of distinct points.** `KMeans` returns `ErrNotEnoughDistinctPoints` otherwise;
  `SmartCentroids` called directly then repeats centroids to return `k`.
- **Random source** – `RandomCentroids` and `SmartCentroids` use the global `math/rand/v2` source; use
  `NewRandomCentroids` / `NewSmartCentroids` with a seeded `*rand.Rand` for reproducible results.
- `NormalizePoints` does not return the min/max used, so new points cannot be projected into the same scale and
  centroids cannot be converted back to original units.

## Project structure

```
k-means-algorithm-go/
├── .github/workflows/kmeans-sci.yaml  # CI: lint + tests
├── .golangci.yaml                     # golangci-lint configuration (v2 format)
├── AGENTS.md                          # guidance for AI coding agents and contributors
├── CHANGELOG.md                       # release notes
├── CLAUDE.md                          # Claude-specific notes (imports AGENTS.md)
├── LICENSE                            # MIT License
├── pkg/
│   └── kmeans/
│       ├── doc.go               # package documentation
│       ├── fit.go               # Fit, Result and options
│       ├── kmeans.go            # KMeans, closest-centroid search, empty-cluster handling
│       ├── initializers.go      # RandomCentroids, SmartCentroids (k-means++), seeded constructors
│       ├── normalizers.go       # NormalizePoints (min-max)
│       ├── calculate_error.go   # CalculateSSE, CalculateMSE
│       ├── validator.go         # ValidatePoints + sentinel errors
│       ├── scaling.go           # distances without overflow or underflow
│       ├── math_utils.go        # unexported helpers: cloning, squared distance, min/max per axis
│       └── *_test.go            # unit tests (testify)
├── go.mod
└── README.md
```

## Development

```bash
# run tests
go test ./...

# run tests with race detector and coverage report
go test -race -coverprofile=coverage.out ./...
go tool cover -func=coverage.out

# lint (config is in golangci-lint v2 format; CI uses v2.14.0)
golangci-lint run ./...
```

CI (`.github/workflows/kmeans-sci.yaml`) checks `go mod tidy`, runs golangci-lint and runs the tests with the race
detector on every push and pull request to `main`.

## License

Released under the [MIT License](LICENSE).
