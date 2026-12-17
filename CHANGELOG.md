# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). No version has been tagged yet.

## [Unreleased]

### Changed

- **Breaking:** `KMeans` now returns `([]Point, []int, error)`. Invalid input is reported as an error
  matching one of the exported `Err*` values (use `errors.Is`) instead of a panic. This covers an invalid
  `k`, empty or inconsistent points, NaN or infinite values, negative `iterations`, a nil initializer and an
  initializer that returns anything other than exactly `k` finite centroids of the right dimension.
- **Breaking:** `CalculateSSE` and `CalculateMSE` now return `(float64, error)`. They validate their input and
  return an error instead of a wrong value or a panic for assignments that do not match the points and
  centroids (`ErrInvalidAssignments`), points of different dimensions, and NaN or infinite values.
  `CalculateMSE` returns `ErrNoPoints` for an empty dataset instead of NaN.
- **Breaking:** `NormalizePoints` now returns `([]Point, error)` instead of panicking or returning wrong values for
  empty or inconsistent points and NaN or infinite values.
- **Breaking:** `ErrNegativeNumberOfClusters` is renamed to `ErrInvalidNumberOfClusters`, because it also covers
  `k = 0`.
- `RandomCentroids` and `SmartCentroids` return nil for input that fails `ValidatePoints` instead of panicking or
  returning the wrong number of centroids.
- `KMeans` returns `ErrNotEnoughDistinctPoints` when the dataset has fewer than `k` distinct points.
- `KMeans` stops early once an update changes no assignment and relocates no empty cluster, which gives the same
  centroids as running all iterations.
- `KMeans` allocates far less memory and is faster, and `SmartCentroids` no longer slows down with the square of `k`.
- `SmartCentroids` returns exactly `k` centroids for valid input, repeating chosen ones when the data has fewer
  than `k` distinct points.

### Added

- `Fit` runs k-means with options and returns a `Result` with the centroids, assignments, SSE, number of iterations
  and whether the run converged. The options are `WithMaxIterations`, `WithTolerance`, `WithInitializer` and
  `WithRestarts`. Invalid options return `ErrInvalidTolerance`, `ErrInvalidRestarts` or `ErrNilOption`.
- `NewRandomCentroids` and `NewSmartCentroids` take a `*rand.Rand` from `math/rand/v2`, so the same seed
  gives the same initial centroids. `RandomCentroids` and `SmartCentroids` keep their signatures and use the
  global `math/rand/v2` source.
- `ErrInvalidAssignments`, `ErrInvalidIterations`, `ErrNilInitializer`, `ErrNotEnoughDistinctPoints` and
  `ErrInvalidInitialCentroids`.
- Package documentation and runnable examples.
- MIT license.

### Fixed

- The assignments returned by `KMeans` always match the returned centroids. They were not updated after the
  last centroid update, and with `iterations` set to 0 they were all zeros.
- `KMeans` no longer modifies the points passed to it.
- `KMeans` no longer crashes on very large finite values whose squared distance overflows.
- Very large and very small coordinates are clustered correctly. Their squared distances overflowed to infinity or
  underflowed to 0, which put points in the wrong cluster, and the mean of very large values could be infinite.
- Clusters that become empty in the same update move to different points instead of sharing one centroid.
- `SmartCentroids` no longer picks a point that equals a chosen centroid while a different one is available.
