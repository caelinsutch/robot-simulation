// One-way granular contacts for crumbs. p is the lowest point of the flake.
struct Crumb {
  V p, v;
  float radius, height, stain;
};
struct Sweep {
  V start, end;
  float radius, clearance;
};
struct Film {
  V p;
  float radius, growth;
};

static float support(V p) {
  if (p.z >= .74f && p.x >= .54f && p.x <= 1.28f && std::abs(p.y) <= .78f)
    return .74f;
  if (p.x >= -1.85f && p.x <= 3.15f && p.y >= 2.22f && p.y <= 2.94f) {
    if (p.x > -.09f && p.x < .55f && p.y > 2.34f && p.y < 2.72f)
      return p.z >= .761f ? .761f : 0.f;
    if (p.z >= .964f && p.x >= 1.74f && p.x <= 2.72f && p.y >= 2.28f &&
        p.y <= 2.80f)
      return .964f;
    if (p.z >= .94f)
      return .94f;
  }
  return 0.f;
}

// Columns of each moving collision primitive, interpolated over a control tick.
struct JawPose {
  V center, axis[3];
};
struct Jaw {
  JawPose a, b;
  V size;
  float finger;
};

struct PadHit {
  V n, v;
  float depth;
  int id;
};
static PadHit padHit(const Crumb &c, const Jaw &j, float t) {
  auto lerp = [t](V a, V b) { return a + (b - a) * t; };
  V center = lerp(j.a.center, j.b.center);
  V d = c.p - center;
  float reach = (j.size.z == 0 ? j.size.x + j.size.y : j.size.len()) +
                1.415f * c.radius + c.height;
  if (d.dot(d) > reach * reach)
    return {};
  V axis[3];
  for (int i = 0; i < 3; i++)
    axis[i] = lerp(j.a.axis[i], j.b.axis[i]);
  V normal = {};
  float depth = 0;
  if (j.size.z == 0) {
    // Rounded tip. Sweep spheres along a capsule at <= 0.5 mm spacing.
    int steps = int(std::ceil(j.size.y / .00025f));
    for (int i = 0; i <= steps; i++) {
      float l = steps ? j.size.y * (2.f * i / steps - 1.f) : 0;
      V q = d - axis[2] * l;
      float z = std::max({0.f, q.z, -q.z - c.height});
      if (z >= j.size.x)
        continue;
      q.z = 0;
      float gap = c.radius + std::sqrt(j.size.x * j.size.x - z * z) - q.len();
      if (gap > depth) {
        depth = gap;
        normal = q.len() > 1e-8f ? q * (1.f / q.len()) : V{1, 0, 0};
      }
    }
  } else {
    // Separating axes for an oriented pad and a square flake. Resolve in
    // the horizontal plane so the pad can't drive it through the worktop.
    d.z += .5f * c.height;
    depth = 1.f;
    auto test = [&](V a) {
      float extent = std::abs(a.dot(axis[0])) * j.size.x +
                     std::abs(a.dot(axis[1])) * j.size.y +
                     std::abs(a.dot(axis[2])) * j.size.z +
                     (std::abs(a.x) + std::abs(a.y)) * c.radius +
                     std::abs(a.z) * c.height * .5f;
      float s = d.dot(a), overlap = extent - std::abs(s);
      if (overlap <= 0)
        return false;
      a.z = 0;
      float h = a.len();
      if (h > 1e-6f && overlap < depth * h) {
        depth = overlap / h;
        normal = a * ((s > 0 ? 1.f : -1.f) / h);
      }
      return true;
    };
    if (!test({0, 0, 1}) || !test({1, 0, 0}) || !test({0, 1, 0}))
      return {};
    for (V a : axis) {
      if (!test(a))
        return {};
      for (V n : {V{0, a.z, -a.y}, V{-a.z, 0, a.x}, V{a.y, -a.x, 0}})
        if (n.dot(n) > 1e-12f && !test(n))
          return {};
    }
  }
  if (depth <= 0)
    return {};
  V motion = j.b.center - j.a.center;
  for (int i = 0; i < 3; i++)
    motion = motion + (j.b.axis[i] - j.a.axis[i]) * axis[i].dot(d);
  return {normal, motion * 50.f, depth, int(j.finger)};
}

// Require opposing inward contact on two fingers of the SAME hand.
// Multiple shapes on a finger cannot create friction by themselves.
static void squeeze(Crumb &c, int count, const Jaw *jaw, float t, float dt,
                    V *compression) {
  if (compression)
    *compression = {};
  PadHit best[4] = {};
  for (int j = 0; j < count; j++) {
    PadHit hit = padHit(c, jaw[j], t);
    if (hit.depth > best[hit.id].depth)
      best[hit.id] = hit;
  }
  for (int i = 0; i < 4; i += 2) {
    PadHit a = best[i], b = best[i + 1];
    if (a.depth <= 0 || b.depth <= 0 || a.n.dot(b.n) > -.84f)
      continue;
    float strain = (a.depth + b.depth) / (2 * c.radius);
    // Once the jaws have practically met there's no intact load path.
    if (strain > .65f)
      continue;
    V n = a.n - b.n;
    n = n * (1.f / n.len());
    V v = (a.v + b.v) * .5f;
    if (!compression) {
      // Linear normal stiffness per unit mass and Coulomb sliding.
      // Slip under gravity becomes inevitable at low compression.
      float friction = (.64f - .24f * c.stain) * 2.f * 230.f * strain;
      V delta = v - c.v;
      V across = n * delta.dot(n);
      c.v = c.v + across + (delta - across).limit(friction * dt);
    } else {
      *compression = n * strain;
      c.p = c.p + n * (.5f * (a.depth - b.depth));
      c.v = c.v + n * (v - c.v).dot(n);
    }
    return;
  }
  if (compression) {
    for (auto &hit : best) {
      if (hit.depth <= 0)
        continue;
      c.p = c.p + hit.n * hit.depth;
      float approach = hit.n.dot(hit.v - c.v);
      if (approach > .002f)
        c.v = c.v + hit.n * std::min(approach, 1.f);
    }
  }
}

extern "C" void sweep_crumbs(int count, Crumb *flakes, int feet,
                             const Sweep *ware, int nodes, const Sweep *cloth,
                             int pools, const Film *tea, int njaw,
                             const Jaw *jaw, V *compression) {
  constexpr int steps = 8;
  constexpr float dt = .02f / steps;
  for (int i = 0; i < count; ++i) {
    Crumb &c = flakes[i];
    // Approximate the surface current from expansion of each wet footprint.
    for (int j = 0; j < pools; ++j) {
      const Film &f = tea[j];
      V d = c.p - f.p;
      if (std::abs(d.z) > .0001f || d.len() > f.radius || f.radius <= 0)
        continue;
      d.z = 0;
      float speed = std::clamp(f.growth / .02f, 0.f, .42f);
      c.v = c.v + (d * (speed / f.radius) - c.v) * (.82f - .32f * c.stain);
      c.stain += .12f * (1.f - c.stain);
    }
    // Cloth drags a flake only while the underside brushes its top.
    float best = 1;
    V drag = {};
    for (int j = 0; j < nodes; ++j) {
      const Sweep &s = cloth[j];
      V d = s.start - c.p;
      if (d.z < 0 || d.z > s.clearance + c.height + .00025f)
        continue;
      d.z = 0;
      float dist = d.dot(d);
      if (dist < best && dist < s.radius * s.radius) {
        best = dist;
        drag = s.end - s.start;
      }
    }
    drag.z = 0;
    if (best < 1 && drag.len() > .00008f)
      c.v = c.v * .12f + drag.limit(.016f) * (.88f / .02f);
  }
  for (int k = 1; k <= steps; ++k) {
    for (int i = 0; i < count; ++i) {
      Crumb &c = flakes[i];
      float floor = support(c.p);
      if (c.p.z <= floor) {
        c.v.z = 0;
        float decel = (3.6f + 1.8f * c.stain) * dt;
        c.v = c.v - c.v.limit(decel);
      } else {
        c.v.z -= 9.81f * dt;
      }
      squeeze(c, njaw, jaw, float(k - 1) / steps, dt, nullptr);
      c.p = c.p + c.v * dt;
      if (c.p.z < floor) {
        c.p.z = floor;
        c.v = c.v * .45f;
        c.v.z = 0;
      }
    }
    for (int i = 0; i < count; ++i) {
      Crumb &c = flakes[i];
      for (int j = 0; j < i; ++j) {
        Crumb &b = flakes[j];
        V d = c.p - b.p;
        float size = c.radius + b.radius;
        if (std::abs(d.z) > .0002f || d.dot(d) >= size * size)
          continue;
        d.z = 0;
        float dist = d.len();
        if (dist < 1e-8f)
          continue;
        V normal = d * (1.f / dist);
        V gap = normal * (.5f * (size - dist));
        c.p = c.p + gap;
        b.p = b.p - gap;
        V impulse = normal * (.55f * std::min(0.f, normal.dot(c.v - b.v)));
        c.v = c.v - impulse;
        b.v = b.v + impulse;
      }
    }
    for (int i = 0; i < count; i++)
      squeeze(flakes[i], njaw, jaw, float(k) / steps, dt, compression + i);
    for (int j = 0; j < feet; ++j) {
      const Sweep &s = ware[j];
      V move = s.end - s.start;
      V center = s.start + move * (float(k) / steps);
      move.z = 0;
      for (int i = 0; i < count; ++i) {
        Crumb &c = flakes[i];
        V d = c.p - center;
        if (d.z < -c.height - s.clearance || d.z > .002f)
          continue;
        d.z = 0;
        float r = s.radius + c.radius;
        if (d.dot(d) >= r * r)
          continue;
        V normal = d.len() < 1e-7f ? V{1, 0, 0} : d * (1.f / d.len());
        c.p = c.p + normal * (r - d.len());
        float approach = normal.dot(move * 50.f - c.v);
        if (approach > .002f)
          c.v = c.v + normal * std::min(approach, 1.f);
      }
    }
  }
}
