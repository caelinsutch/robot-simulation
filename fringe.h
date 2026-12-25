// One-way contact of inextensible yarn bundles with each other, the
// blanket and rigid shapes. The roots belong to the coarse cloth solve.
namespace yarn {
constexpr float radius = .0032f;

static V direction(V delta, V fallback) {
  float d = delta.len();
  return d > 1.e-8f ? delta * (1.f / d) : fallback;
}

// Closest points of two segments, including the parallel case. Clamp
// the projection on the second, then recompute the first if necessary.
static void separateLinks(V *p, const V *old, int i, int j, int rings) {
  V a = p[i - 1], b = p[j - 1], u = p[i] - a, v = p[j] - b, w = a - b;
  float uu = u.dot(u), vv = v.dot(v), uv = u.dot(v), uw = u.dot(w),
        vw = v.dot(w);
  if (uu < 1.e-12f || vv < 1.e-12f)
    return;
  float det = uu * vv - uv * uv;
  float s = det > 1.e-6f * uu * vv
                ? std::clamp((uv * vw - vv * uw) / det, 0.f, 1.f)
                : .5f;
  float t = std::clamp((vw + uv * s) / vv, 0.f, 1.f);
  s = std::clamp((uv * t - uw) / uu, 0.f, 1.f);
  V delta = w + u * s - v * t;
  if (delta.dot(delta) >= 4 * radius * radius)
    return;
  float l = i % rings == 1 ? 0.f : 1 - s, r = j % rings == 1 ? 0.f : 1 - t;
  V previous =
      old[i - 1] * (1 - s) + old[i] * s - old[j - 1] * (1 - t) - old[j] * t;
  V normal = direction(delta, direction(previous, {0, 1, 0}));
  if (normal.dot(previous) < 0 && previous.len() < .012f)
    normal = direction(previous, normal);
  float correction = 2 * radius - normal.dot(delta);
  V shift = normal *
            (.8f * correction / std::max(.5f, l * l + r * r + s * s + t * t));
  p[i - 1] = p[i - 1] + shift * l;
  p[i] = p[i] + shift * s;
  p[j - 1] = p[j - 1] - shift * r;
  p[j] = p[j] - shift * t;
}

static void bundles(int count, int rings, V *p, const V *old) {
  int head[8192];
  std::fill_n(head, 8192, -1);
  std::vector<int> next(count);
  auto cell = [](float x) { return int(std::floor(50 * x)); };
  for (int i = 1; i < count; i++) {
    if (i % rings == 0)
      continue;
    V mid = (p[i - 1] + p[i]) * .5f;
    int x = cell(mid.x), y = cell(mid.y), z = cell(mid.z);
    for (int a = x - 1; a <= x + 1; a++)
      for (int b = y - 1; b <= y + 1; b++)
        for (int c = z - 1; c <= z + 1; c++)
          for (int j = head[bucket(a, b, c)]; j >= 0; j = next[j]) {
            if (i / rings == j / rings)
              continue;
            V d = mid - (p[j - 1] + p[j]) * .5f;
            if (d.dot(d) < .00032f)
              separateLinks(p, old, i, j, rings);
          }
    auto key = bucket(x, y, z);
    next[i] = head[key];
    head[key] = i;
  }
}

struct Patch {
  V a, normal, du, dv, u, v;
  int sample;
};

// Hash the free samples and visit nearby cloth faces. Skip only the
// panels immediately beside each knot, which already set its direction.
static std::vector<Patch> folds(int count, int rings, V *p, int width, int nf,
                                const int *tri, const V *cloth) {
  std::vector<Patch> patches;
  int heads[8192];
  std::fill_n(heads, 8192, -1);
  std::vector<int> next(count);
  auto cell = [](float x) { return int(std::floor(32 * x)); };
  for (int i = 1; i < count; ++i) {
    if (i % rings == 0)
      continue;
    int k = bucket(cell(p[i].x), cell(p[i].y), cell(p[i].z));
    next[i] = heads[k];
    heads[k] = i;
  }
  for (int f = 0; f < nf; f++, tri += 3) {
    V a = cloth[tri[0]], b = cloth[tri[1]], c = cloth[tri[2]];
    auto low = [&](float x, float y, float z) {
      return cell(std::min({x, y, z}) - .013f);
    };
    auto high = [&](float x, float y, float z) {
      return cell(std::max({x, y, z}) + .013f);
    };
    int x0 = low(a.x, b.x, c.x), y0 = low(a.y, b.y, c.y),
        z0 = low(a.z, b.z, c.z);
    int x1 = high(a.x, b.x, c.x), y1 = high(a.y, b.y, c.y),
        z1 = high(a.z, b.z, c.z);
    if (x1 - x0 > 12 || y1 - y0 > 12 || z1 - z0 > 12)
      continue;
    V u = b - a, v = c - a, n = cross(u, v);
    float den = n.dot(n);
    if (den < 1.e-13f)
      continue;
    V normal = n * (1.f / std::sqrt(den)), du = cross(v, n) * (1.f / den),
      dv = cross(n, u) * (1.f / den);
    for (int x = x0; x <= x1; x++)
      for (int y = y0; y <= y1; y++)
        for (int z = z0; z <= z1; z++)
          for (int j = heads[bucket(x, y, z)]; j >= 0; j = next[j]) {
            if (tri[0] % width >= width - 2 &&
                std::abs(tri[0] / width - j / rings / 2) <= 1)
              continue;
            V d = p[j] - a;
            float s = d.dot(du), t = d.dot(dv);
            if (std::abs(d.dot(normal)) < .013f &&
                std::min({s, t, 1 - s - t}) > -.95f)
              patches.push_back({a, normal, du, dv, u, v, j});
          }
  }
  return patches;
}

extern "C" void fringe_contact(int count, int rings, V *p, const V *old,
                               const float *length, const float *clearance,
                               int width, int nf, const int *tri,
                               const V *cloth, int nb, const Box *boxes,
                               const Plane *planes) {
  auto patches = folds(count, rings, p, width, nf, tri, cloth);
  std::sort(patches.begin(), patches.end(),
            [](const Patch &a, const Patch &b) { return a.sample < b.sample; });
  for (int k = 0; k < 4; k++) {
    bundles(count, rings, p, old);
    size_t face = 0;
    // Forward projection keeps the knot pinned and each link at its
    // manufactured length even while it slides along the rug.
    for (int i = 1; i < count; i++) {
      if (i % rings == 0)
        continue;
      V a = p[i - 1];
      float span = length[i / rings];
      V axis = direction(p[i] - a, direction(old[i] - old[i - 1], {0, 0, -1}));
      // Project onto the circle where the link sphere meets a contact
      // plane. A normal correction followed by normalization alone would
      // pull a nearly vertical tail straight through horizontal fabric.
      auto slideAlong = [&](V n, float depth) {
        if (depth < 1.e-8f)
          return;
        float z = std::clamp(axis.dot(n) + depth / span, -1.f, 1.f);
        V slide = axis - n * axis.dot(n);
        V fallback = std::abs(n.z) < .9f ? V{0, 0, -1} : V{1, 0, 0};
        fallback = direction(fallback - n * fallback.dot(n), {1, 0, 0});
        axis = n * z +
               direction(slide, fallback) * std::sqrt(std::max(0.f, 1 - z * z));
      };
      while (face < patches.size() && patches[face].sample == i) {
        const Patch &f = patches[face++];
        V d = a + axis * span - f.a;
        float s = d.dot(f.du), t = d.dot(f.dv), h = d.dot(f.normal);
        if (std::abs(h) > .012f)
          continue;
        // The centre may already be beyond the face while an outer
        // ply still bears on the edge. Clip the contact sphere against
        // the nearest point of the triangle in its tangent plane.
        float gap = clearance[i] + .001f;
        if (std::min({s, t, 1 - s - t}) < 0) {
          V proj = d - f.normal * h;
          auto edgeDistance = [&](V start, V edge) {
            V q = proj - start;
            V delta =
                q - edge * std::clamp(q.dot(edge) / edge.dot(edge), 0.f, 1.f);
            return delta.dot(delta);
          };
          float offset = std::min({edgeDistance({}, f.u), edgeDistance({}, f.v),
                                   edgeDistance(f.u, f.v - f.u)});
          if (offset >= gap * gap)
            continue;
          gap = std::sqrt(gap * gap - offset);
        }
        float sign = (old[i] - f.a).dot(f.normal) < 0 ? -1.f : 1.f;
        slideAlong(f.normal * sign, gap - sign * h);
      }
      for (int b = 0; b < nb; b++) {
        V hit = contact(a + axis * span, boxes[b], clearance[i], planes);
        float depth = hit.len();
        if (depth > 1.e-8f)
          slideAlong(hit * (1.f / depth), depth);
      }
      V q = a + axis * span;
      float floor =
          (std::abs(q.x + 1.55f) < .95f && std::abs(q.y + .24f) < 1.58f)
              ? .013f
              : .003f;
      if (q.z < floor) {
        float z = std::clamp((floor - a.z) / span, -1.f, 1.f);
        axis = direction({axis.x, axis.y, 0}, {1, 0, 0}) *
               std::sqrt(std::max(0.f, 1 - z * z));
        axis.z = z;
      }
      p[i] = a + axis * span;
    }
  }
}
} // namespace yarn
