# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project overview

`github.com/lukeweb/k-means-algorithm-go` is a small Go library implementing k-means clustering for
n-dimensional points. The goal of the project is to become a **reusable library** for other Go projects, so
public API stability, correctness, documentation and tests matter more than features.

- Language: Go 1.24 (`go.mod`)
- Single package: `pkg/kmeans` (package name `kmeans`)
- Runtime dependencies: none (standard library only)
- Test dependency: `github.com/stretchr/testify` (`suite`, `assert`)

## Layout

| File | Contents |
|---|---|
| `pkg/kmeans/fit.go` | `Fit`, `Result`, `Option` and the `With*` options, `fit` (validation, restarts), `lloyd` (the iterations), `hasEmptyCluster`, `ErrInvalidTolerance`, `ErrInvalidRestarts`, `ErrNilOption` |
| `pkg/kmeans/kmeans.go` | `Point`, `InitializeCentroidsFunction`, `KMeans`, `assignPoints`, `clusterMeans`, `relocateEmptyCentroids` |
| `pkg/kmeans/initializers.go` | `RandomCentroids`, `SmartCentroids` (k-means++), `NewRandomCentroids`, `NewSmartCentroids` (seeded), `randSource`, `pickWeighted` |
| `pkg/kmeans/normalizers.go` | `NormalizePoints` (min-max to `[0,1]`, validates, returns error) |
| `pkg/kmeans/calculate_error.go` | `CalculateSSE`, `CalculateMSE` |
| `pkg/kmeans/validator.go` | `ValidatePoints`, `validateShape`, `validateInitialCentroids`, `countDistinctPoints`, `allFinite` + sentinel `Err*` variables |
| `pkg/kmeans/scaling.go` | `dataset` (distances without overflow or underflow): `closest`, `lowerSeparations`, `sse`, `weights`, `scale` |
| `pkg/kmeans/math_utils.go` | `clonePoint`, `clonePoints`, `distanceSquared`, `distanceSquaredSameDim`, `distance`, `findMin`, `findMax` (unexported helpers) |
| `.golangci.yaml` | golangci-lint config (**v2 format**, CI pins golangci-lint v2.14.0) |
| `.github/workflows/kmeans-sci.yaml` | CI: `lint` job (`go mod verify`, `go mod tidy -diff`, golangci-lint) and `tests` job (`go test -race -coverprofile ./...`) |

## Algorithm flow

`KMeans` and `Fit` share one implementation: `fit` validates and runs `lloyd` once per restart.

1. Validate: `ValidatePoints(points, k)`, the options (`iterations >= 0`, initializer not `nil`, …), at least `k` distinct points
   (`countDistinctPoints`); then
   `initializeCentroids(points, k)` → initial centroids, checked by `validateInitialCentroids` (exactly `k`, same
   dimension, finite). Any failure returns `(nil, nil, err)` with a sentinel error from `validator.go`.
2. Assign each point to the nearest centroid (`assignPoints` → `dataset.closest`, Euclidean distance,
   ties → lowest index).
3. Repeat at most `iterations` times:
   - recompute each centroid as the mean of its points (`clusterMeans`, finite even if the sum overflows), then move
     each empty cluster's centroid to the point farthest from its nearest centroid in use, so no two end up in the
     same place (`relocateEmptyCentroids`);
   - reassign all points; stop early if no assignment changed and no centroid was relocated (fixed point),
     or, with `WithTolerance`, if no centroid moved farther than the tolerance and no cluster is empty.
4. Return the centroids and assignments (`Fit`: the run with the lowest SSE); every assignment is the nearest
   returned centroid.

`KMeans` calls `ValidatePoints` itself; `CalculateSSE`/`CalculateMSE` validate their own input and return errors.
`NormalizePoints` validates too and returns an error. The initializers (`RandomCentroids`, `SmartCentroids`,
`NewRandomCentroids`, `NewSmartCentroids`) return `nil` when `ValidatePoints(points, k)` fails; none of the exported
functions panics on invalid input.

## Commands

```bash
go build ./...
go vet ./...
go test ./...
go test -race -coverprofile=coverage.out ./... && go tool cover -func=coverage.out
go mod tidy -diff         # must be clean, CI fails otherwise
golangci-lint run ./...   # requires golangci-lint v2.x; also lints *_test.go
```

## Testing conventions

- Exported API is tested black-box from package `kmeans_test`; unexported helpers are tested from package
  `kmeans` (`math_utils_test.go`, `kmeans_test.go`).
- testify suites: the entry point **must** be named `TestXxx(t *testing.T)` and call `suite.Run`.
  Suite methods must have **no parameters** (`func (s *XSuite) TestSomething()`), otherwise testify panics.
  Every suite in this repo follows that rule (`TestKmeansSuite`, `TestCalculateErrorSuite`, …); a function named
  `NewXxxSuite` is silently skipped by `go test`.
- Unexported helpers use table-driven tests with `t.Run`.
- Compare floats with `InDelta(..., 1e-9)`, never `Equal`, unless values are exactly representable.
- Random initializers: assert properties (length, membership in dataset), not exact values, unless the source is
  seeded (`NewRandomCentroids`/`NewSmartCentroids` with `rand.New(rand.NewPCG(...))`), where the same seed must give
  the same result; use a deterministic custom `InitializeCentroidsFunction` when testing `KMeans` outcomes.
- Current coverage is 100%; keep it there. After changing tests, run `go test -v ./...` and check that the new tests actually appear in the output and
  that coverage went up.

## Known pitfalls (do not rely on / be careful when changing)

- Centroids returned by `RandomCentroids` / `SmartCentroids` alias the input `Point` slices. `KMeans` deep-copies
  the initializer output (`clonePoints`) and `relocateEmptyCentroids` assigns a `clonePoint`, so `KMeans` never
  modifies its input; keep it that way (never `copy` into a centroid, never return an input slice).
- `distanceSquared` returns an error wrapping `ErrInconsistentDimensions` for points of different dimensions; it
  is used where input is not validated (`CalculateSSE`). Hot loops on validated data (`KMeans`, `SmartCentroids`)
  use `distanceSquaredSameDim`, which has no check: only call it after dimensions are validated.
- `KMeans` rejects datasets with fewer than `k` distinct points (`ErrNotEnoughDistinctPoints`, via
  `countDistinctPoints`) before calling the initializer. `SmartCentroids` called directly on such data returns `k`
  centroids with repeats.
- The unexported `findMin`, `findMax` panic on empty input; their exported callers validate first
  (`NormalizePoints` via `validateShape`, which `ValidatePoints` shares so error order stays identical).
- `SmartCentroids` keeps a min-distance array updated against the newest centroid only, and never picks a point at
  zero distance from a chosen centroid while one at positive distance exists. Changing the order of random draws
  changes seeded results.
- Squared distances of very large or small coordinates overflow or underflow. `KMeans`, `Fit` and `SmartCentroids`
  therefore measure distances only through `dataset`: squared distances for ordinary data, slower `math.Hypot`
  distances on a scaled copy when any coordinate is extreme. Rescaling alone is not enough: it erases small
  differences next to huge coordinates. Means and returned values use the original points.
- Randomness uses `math/rand/v2` only (never `math/rand`). `RandomCentroids`/`SmartCentroids` use the global
  source; `NewRandomCentroids`/`NewSmartCentroids` use the caller's `*rand.Rand` (nil → global). Both paths share
  one implementation through the unexported `randSource` interface; keep it that way so seeded and global results
  follow the same algorithm. A `*rand.Rand` is not safe for concurrent use.

## Code style

- Run `gofmt`/`goimports` (local prefix `github.com/lukeweb/k-means-algorithm-go`).
- Lines ≤ 120 chars; functions ≤ 80 lines / 40 statements; cyclomatic complexity ≤ 15.
- Every exported symbol needs a doc comment starting with its exact name.
- Wrap or return sentinel errors so callers can use `errors.Is`.
- Mark intentional non-crypto randomness with `// #nosec G404`.

## Git

- Conventional Commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `ci:`.
- Work on a branch, open PRs into `main`; CI must be green.
- Treat any change to exported signatures as a breaking change for library users (semver).
