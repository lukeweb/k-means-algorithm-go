package kmeans_test

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/lukeweb/k-means-algorithm-go/pkg/kmeans"
)

// decodePoints turns fuzz bytes into a dataset: every 8 bytes are one float64 (so NaN, Inf and huge values
// appear naturally), laid out dims coordinates per point. A trailing partial point is dropped.
func decodePoints(data []byte, dims int) []kmeans.Point {
	if dims <= 0 {
		return nil
	}

	var points []kmeans.Point

	for len(data) >= 8*dims {
		p := make(kmeans.Point, dims)
		for j := range p {
			p[j] = math.Float64frombits(binary.LittleEndian.Uint64(data[:8]))
			data = data[8:]
		}

		points = append(points, p)
	}

	return points
}

func encodeFloats(vals ...float64) []byte {
	var out []byte
	for _, v := range vals {
		out = binary.LittleEndian.AppendUint64(out, math.Float64bits(v))
	}

	return out
}

func addHugeSeeds(f *testing.F) {
	huge := math.MaxFloat64
	f.Add(encodeFloats(1, 2, 3, 4, 5, 6), uint8(2), int8(2))
	f.Add(encodeFloats(-huge, huge, 0, huge, -huge, 1), uint8(2), int8(2))
	f.Add(encodeFloats(-huge, huge, 0, -huge), uint8(1), int8(3))
	f.Add(encodeFloats(huge, huge, huge, huge), uint8(1), int8(1))
	f.Add(encodeFloats(math.NaN(), 1, 2, 3), uint8(2), int8(1))
	f.Add(encodeFloats(math.Inf(1), 1, 2, 3), uint8(1), int8(2))
	f.Add(encodeFloats(5e-324, 0, -5e-324, 1e-310), uint8(1), int8(2))
	f.Add([]byte{}, uint8(0), int8(0))
}

func FuzzValidatePoints(f *testing.F) {
	addHugeSeeds(f)

	f.Fuzz(func(t *testing.T, data []byte, dims uint8, k int8) {
		points := decodePoints(data, int(dims%8))
		err := kmeans.ValidatePoints(points, int(k))

		if err == nil {
			if len(points) == 0 || int(k) <= 0 || int(k) > len(points) {
				t.Fatalf("accepted invalid shape: %d points, k=%d", len(points), k)
			}

			for _, p := range points {
				for _, v := range p {
					if math.IsNaN(v) || math.IsInf(v, 0) {
						t.Fatalf("accepted non-finite value %v", v)
					}
				}
			}
		}
	})
}

func FuzzNormalizePoints(f *testing.F) {
	addHugeSeeds(f)

	f.Fuzz(func(t *testing.T, data []byte, dims uint8, _ int8) {
		points := decodePoints(data, int(dims%8))
		valid := kmeans.ValidatePoints(points, 1) == nil

		got, err := kmeans.NormalizePoints(points)
		if !valid {
			if err == nil || got != nil {
				t.Fatalf("invalid input %v: got %v, err %v", points, got, err)
			}

			return
		}

		if err != nil || len(got) != len(points) {
			t.Fatalf("valid input %v: got %v, err %v", points, got, err)
		}

		for i, p := range got {
			for j, v := range p {
				if math.IsNaN(v) || v < 0 || v > 1 {
					t.Fatalf("point %v normalized to %v: coordinate %d = %v", points[i], p, j, v)
				}
			}
		}
	})
}

func FuzzKMeansBuiltInInitializers(f *testing.F) {
	addHugeSeeds(f)

	initializers := []kmeans.InitializeCentroidsFunction{kmeans.RandomCentroids, kmeans.SmartCentroids}

	f.Fuzz(func(t *testing.T, data []byte, dims uint8, k int8) {
		points := decodePoints(data, int(dims%8))

		for _, initialize := range initializers {
			centroids, assignments, err := kmeans.KMeans(points, int(k), 10, initialize)
			if err != nil {
				if centroids != nil || assignments != nil {
					t.Fatalf("error %v with non-nil results", err)
				}

				continue
			}

			if len(centroids) != int(k) || len(assignments) != len(points) {
				t.Fatalf("k=%d: %d centroids, %d assignments for %d points", k, len(centroids), len(assignments), len(points))
			}

			for i, a := range assignments {
				if a < 0 || a >= len(centroids) {
					t.Fatalf("assignment %d = %d out of range [0,%d)", i, a, len(centroids))
				}
			}
		}
	})
}
