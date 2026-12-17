package kmeans

import "math"

// When every coordinate is 0 or has an absolute value in this range, squared distances neither overflow nor
// underflow: two different float64 values differ by at least about 2^-53 times the smaller one.
const (
	minOrdinary = 0x1p-400
	maxOrdinary = 0x1p400
)

// headroomExponent is the exponent of the largest coordinate of extreme data after scaling. It is high, to keep
// as much as possible of the small coordinates, but leaves room for adding up the distances of all points: the
// total stays finite for up to 2^62 coordinates.
const headroomExponent = 990

// dataset holds the input points and computes distances between them without overflow or underflow.
//
// Ordinary data uses squared distances, which are fast. Extreme data uses real distances, which are slower, on a
// copy scaled by a power of two. Means and results always use the original points.
type dataset struct {
	points   []Point
	scaled   []Point // the same slice as points unless extreme
	extreme  bool
	exponent int // scaled is points multiplied by 2^exponent
}

// newDataset prepares points for computing distances between them and to centroids in the same region as the
// points or as initial.
func newDataset(points, initial []Point) dataset {
	smallest, largest := math.Inf(1), 0.0
	for _, group := range [][]Point{points, initial} {
		for _, p := range group {
			for _, val := range p {
				if val != 0 {
					smallest = min(smallest, math.Abs(val))
					largest = max(largest, math.Abs(val))
				}
			}
		}
	}

	if largest == 0 || (smallest >= minOrdinary && largest <= maxOrdinary) {
		return dataset{points: points, scaled: points}
	}

	data := dataset{points: points, extreme: true, exponent: headroomExponent - math.Ilogb(largest)}
	data.scaled = data.scale(points)

	return data
}

// scale returns points in the scale of d.scaled. The result is points itself unless the data is extreme.
func (d dataset) scale(points []Point) []Point {
	if !d.extreme {
		return points
	}

	scaled := make([]Point, len(points))
	for i, p := range points {
		scaled[i] = make(Point, len(p))
		for j, val := range p {
			scaled[i][j] = math.Ldexp(val, d.exponent)
		}
	}

	return scaled
}

// closest returns the index of the scaled centroid closest to the scaled point (ties → lowest index) and the
// separation between them: the squared distance for ordinary data, the distance for extreme data.
// There must be at least one centroid.
func (d dataset) closest(point Point, centroids []Point) (index int, separation float64) {
	if d.extreme {
		return closestBy(distance, point, centroids)
	}

	// The same as closestBy(distanceSquaredSameDim, ...), but about 20% faster: this is the hottest loop.
	separation = distanceSquaredSameDim(point, centroids[0])
	for i, centroid := range centroids[1:] {
		if s := distanceSquaredSameDim(point, centroid); s < separation {
			index, separation = i+1, s
		}
	}

	return index, separation
}

func closestBy(measure func(p, q Point) float64, point Point, centroids []Point) (index int, separation float64) {
	separation = measure(point, centroids[0])
	for i, centroid := range centroids[1:] {
		if s := measure(point, centroid); s < separation {
			index, separation = i+1, s
		}
	}

	return index, separation
}

// lowerSeparations lowers separations[i] to the separation between point i and the point at index newest, where
// that is smaller.
func (d dataset) lowerSeparations(separations []float64, newest int) {
	target := d.scaled[newest]

	if d.extreme {
		for i, p := range d.scaled {
			separations[i] = min(separations[i], distance(p, target))
		}

		return
	}

	for i, p := range d.scaled {
		if s := distanceSquaredSameDim(p, target); s < separations[i] {
			separations[i] = s
		}
	}
}

// scaledRoot is value * 2^-exponent, the square root of an SSE. Unlike the SSE, it does not overflow or underflow.
type scaledRoot struct {
	value    float64
	exponent int
}

func (r scaledRoot) less(other scaledRoot) bool {
	// If Ldexp overflows or underflows, the two values are so far apart that the result is still right.
	return math.Ldexp(r.value, other.exponent-r.exponent) < other.value
}

// sse returns the sum of squared distances between the points and their centroids, and its square root.
func (d dataset) sse(centroids []Point, assignments []int) (sum float64, root scaledRoot) {
	scaled := d.scale(centroids)

	if !d.extreme {
		for i, p := range d.scaled {
			sum += distanceSquaredSameDim(p, scaled[assignments[i]])
		}

		return sum, scaledRoot{value: math.Sqrt(sum)}
	}

	for i, p := range d.scaled {
		root.value = math.Hypot(root.value, distance(p, scaled[assignments[i]]))
	}
	root.exponent = d.exponent
	unscaled := math.Ldexp(root.value, -d.exponent)

	return unscaled * unscaled, root
}

// weights returns k-means++ weights, proportional to the squared distances, for the given separations. A weight
// is 0 only if its separation is 0, and the sum of the weights is finite.
func (d dataset) weights(separations []float64) []float64 {
	if !d.extreme {
		return separations
	}

	largest := 0.0
	for _, s := range separations {
		largest = max(largest, s)
	}

	weights := make([]float64, len(separations))
	for i, s := range separations {
		if s > 0 {
			ratio := s / largest
			weights[i] = max(ratio*ratio, math.SmallestNonzeroFloat64)
		}
	}

	return weights
}
