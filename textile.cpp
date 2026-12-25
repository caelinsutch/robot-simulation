// Position-based textile solver. Distances in metres, time in seconds.
#include <algorithm>
#include <cmath>
#include <vector>

struct V {
  float x, y, z;
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  V operator*(float k) const { return {x * k, y * k, z * k}; }
  float dot(V b) const { return x * b.x + y * b.y + z * b.z; }
  float len() const { return std::sqrt(dot(*this)); }
  V limit(float r) const { return *this * (r / std::max(r, len())); }
};
struct Link {
  float i, j, length, stiffness;
};
struct Box {
  V center, size;
  V axis[3];
  float planeStart, planeCount;
};
struct Plane {
  V normal;
  float distance;
};
static V contact(V p, const Box &box, float skin, const Plane *planes) {
  V d = p - box.center;
  if (box.size.y == 0)
    return d * (std::max(0.f, (box.size.x + skin) / std::max(.00001f, d.len()) -
                                  1.f));
  float best = 100;
  V n = {};
  float dims[] = {box.size.x, box.size.y, box.size.z};
  for (int k = 0; k < 3; k++) {
    float t = d.dot(box.axis[k]), gap = dims[k] + skin - std::abs(t);
    if (gap <= 0)
      return {};
    if (gap < best) {
      best = gap;
      n = box.axis[k] * (t < 0 ? -1 : 1);
    }
  }
  // Reject outside the oriented bounds first. The actual contact normal
  // and depth come from the same convex faces used for rigid collisions.
  if (box.planeCount > 0) {
    V local = {d.dot(box.axis[0]), d.dot(box.axis[1]), d.dot(box.axis[2])};
    best = 100;
    const Plane *start = planes + int(box.planeStart);
    for (int i = 0; i < int(box.planeCount); ++i) {
      float gap = start[i].distance + skin - start[i].normal.dot(local);
      if (gap <= 0)
        return {};
      if (gap < best) {
        best = gap;
        n = start[i].normal;
      }
    }
    n = box.axis[0] * n.x + box.axis[1] * n.y + box.axis[2] * n.z;
  }
  return n * best;
}
static unsigned bucket(int x, int y, int z) {
  return (unsigned(x) * 73856093u ^ unsigned(y) * 19349663u ^
          unsigned(z) * 83492791u) &
         8191;
}
static void separate(int n, V *p, float gap, const float *mass) {
  int heads[8192];
  std::fill_n(heads, 8192, -1);
  std::vector<int> next(n);

  for (int i = 0; i < n; i++) {
    int x = std::floor(p[i].x / gap), y = std::floor(p[i].y / gap),
        z = std::floor(p[i].z / gap);
    for (int a = x - 1; a <= x + 1; a++)
      for (int b = y - 1; b <= y + 1; b++)
        for (int c = z - 1; c <= z + 1; c++)
          for (int j = heads[bucket(a, b, c)]; j != -1; j = next[j]) {
            V d = p[i] - p[j];
            float r = d.dot(d);
            if (r >= gap * gap || r < 1e-12f)
              continue;
            V push = d * (.48f * (gap / std::sqrt(r) - 1));
            if (mass) {
              float scale = 2.f / (mass[i] + mass[j]);
              p[i] = p[i] + push * (scale * mass[j]);
              p[j] = p[j] - push * (scale * mass[i]);
            } else {
              p[i] = p[i] + push;
              p[j] = p[j] - push;
            }
          }
    unsigned h = bucket(x, y, z);
    next[i] = heads[h];
    heads[h] = i;
  }
}
// Resolve non-neighbour point/face contacts using the signed side at
// the previous substep. Barycentric weights distribute the correction.
static V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// Distribute a signed separation between four particles. Changing
// saturation across a fold must not generate net momentum in the sheet.
static void wetSeparate(V *p, const float *mass, int a, int b, int c, int d,
                        float wa, float wb, float wc, float wd, V delta) {
  float ia = wa / mass[a], ib = wb / mass[b];
  float ic = wc / mass[c], id = wd / mass[d];
  V impulse = delta * (1.f / (ia*wa + ib*wb + ic*wc + id*wd));
  p[a] = p[a] + impulse * ia;
  p[b] = p[b] + impulse * ib;
  p[c] = p[c] + impulse * ic;
  p[d] = p[d] + impulse * id;
}

static void layers(int n, V *p, const V *prev, int nf, const int *tri,
                   float gap, const float *mass) {
  int head[8192];
  std::fill_n(head, 8192, -1);
  std::vector<int> next(n);
  float inv = .45f / gap;
  auto cell = [inv](float x) { return int(std::floor(x * inv)); };
  for (int i = 0; i < n; i++) {
    auto h = bucket(cell(p[i].x), cell(p[i].y), cell(p[i].z));
    next[i] = head[h];
    head[h] = i;
  }
  for (int f = 0; f < nf; f++, tri += 3) {
    int ia = tri[0], ib = tri[1], ic = tri[2];
    V a = p[ia], b = p[ib], c = p[ic], u = b - a, v = c - a;
    V norm = cross(u, v);
    float den = norm.dot(norm);
    if (den < 1e-13f)
      continue;
    V unit = norm * (1.f / std::sqrt(den));
    V du = cross(v, norm) * (1.f / den), dv = cross(norm, u) * (1.f / den);
    auto low = [&](float x, float y, float z) {
      return cell(std::min({x, y, z}) - gap);
    };
    auto high = [&](float x, float y, float z) {
      return cell(std::max({x, y, z}) + gap);
    };
    int x0 = low(a.x, b.x, c.x), y0 = low(a.y, b.y, c.y),
        z0 = low(a.z, b.z, c.z);
    int x1 = high(a.x, b.x, c.x), y1 = high(a.y, b.y, c.y),
        z1 = high(a.z, b.z, c.z);
    if (x1 - x0 > 12 || y1 - y0 > 12 || z1 - z0 > 12)
      continue;
    for (int x = x0; x <= x1; x++)
      for (int y = y0; y <= y1; y++)
        for (int z = z0; z <= z1; z++)
          for (int j = head[bucket(x, y, z)]; j != -1; j = next[j]) {
            if (j == ia || j == ib || j == ic)
              continue;
            V delta = p[j] - a;
            float h = unit.dot(delta);
            if (std::abs(h) > gap)
              continue;
            float s = du.dot(delta), t = dv.dot(delta), r = 1.f - s - t;
            if (std::min({s, t, r}) < -.025f)
              continue;
            float old =
                unit.dot(prev[j] - prev[ia] * r - prev[ib] * s - prev[ic] * t);
            float sign = old < 0 ? -1.f : 1.f;
            if (mass) {
              wetSeparate(p, mass, j, ia, ib, ic, 1.f, -r, -s, -t,
                          unit * ((sign * gap - h) * .84f));
              continue;
            }
            V move =
                unit * ((sign * gap - h) * .84f / (1 + r * r + s * s + t * t));
            p[j] = p[j] + move;
            p[ia] = p[ia] - move * r;
            p[ib] = p[ib] - move * s;
            p[ic] = p[ic] - move * t;
          }
  }
}

// Protect folded edges whose interiors meet between particle contacts.
// Hash segment midpoints, then separate closest points along their common
// normal, using the previous substep to preserve which side each lay on.
static void edgeContacts(int n, V *p, const V *prev, float gap, const float *mass) {
  struct Segment {
    int a, b, next;
    V mid;
  };
  int width = int(std::sqrt(n));
  int head[8192];
  std::fill_n(head, 8192, -1);
  std::vector<Segment> segments;
  segments.reserve(3 * n);
  auto cell = [](float a) { return int(std::floor(a * 16.f)); };
  auto insert = [&](int a, int b) {
    V mid = (p[a] + p[b]) * .5f;
    int x = cell(mid.x), y = cell(mid.y), z = cell(mid.z);
    for (int i = x - 1; i <= x + 1; ++i)
      for (int j = y - 1; j <= y + 1; ++j)
        for (int k = z - 1; k <= z + 1; ++k)
          for (int t = head[bucket(i, j, k)]; t >= 0; t = segments[t].next) {
            auto &s = segments[t];
            int c = s.a, d = s.b;
            if (a == c || a == d || b == c || b == d)
              continue;
            V offset = s.mid - mid;
            if (offset.dot(offset) > .0036f)
              continue;
            V u = p[b] - p[a], v = p[d] - p[c], w = p[c] - p[a];
            V axis = cross(u, v);
            float den = axis.dot(axis);
            if (den < 1.e-13f)
              continue;
            float h = w.dot(axis);
            if (h * h >= gap * gap * den)
              continue;
            float r = cross(w, v).dot(axis) / den;
            float q = cross(w, u).dot(axis) / den;
            if (r <= 0 || q <= 0 || r >= 1 || q >= 1)
              continue;
            V old = prev[c] * (1 - q) + prev[d] * q - prev[a] * (1 - r) -
                    prev[b] * r;
            float sep = (axis.dot(old) < 0 ? -gap : gap) * std::sqrt(den);
            if (mass) {
              wetSeparate(p, mass, a, b, c, d, r-1, -r, 1-q, q,
                          axis * ((sep - h) * .82f / den));
              continue;
            }
            V move = axis * ((sep - h) * .82f /
                             (den * (2 - 2 * r * (1 - r) - 2 * q * (1 - q))));
            p[a] = p[a] - move * (1 - r);
            p[b] = p[b] - move * r;
            p[c] = p[c] + move * (1 - q);
            p[d] = p[d] + move * q;
          }
    auto key = bucket(x, y, z);
    segments.push_back({a, b, head[key], mid});
    head[key] = int(segments.size()) - 1;
  };
  for (int a = 0; a < n; ++a) {
    bool right = a % width != width - 1;
    if (right)
      insert(a, a + 1);
    if (a + width < n) {
      insert(a, a + width);
      if (right)
        insert(a, a + width + 1);
    }
  }
}

// Signed sagitta of three consecutive points in material space. The normal
// follows the two yarn directions, including when the cloth turns over.
// Freeze the frame during each projection. Weights sum to zero in mass space.
static void bends(V *p, const float *mass, int width, const float *sag,
                  bool reverse) {
  for (int j = 0; j < width*width; ++j) {
    int i = reverse ? width*width-1-j : j;
    int x = i%width, y = i/width;
    V warp = p[i+(x+1<width)] - p[i-(x>0)];
    V weft = p[i+(y+1<width)*width] - p[i-(y>0)*width];
    V normal = cross(warp,weft);
    float length = normal.len();
    if (length < .00001f) continue;
    normal = normal * (1.f/length);
    for (int axis=0; axis<2; ++axis) {
      int at = axis ? y : x;
      if (at==0 || at==width-1) continue;
      int stride = axis ? width : 1;
      int a=i-stride, b=i+stride;
      float wa = mass ? 1.f/mass[a] : 1.f;
      float wb = mass ? 1.f/mass[b] : 1.f;
      float wi = mass ? 1.f/mass[i] : 1.f;
      float current = normal.dot((p[i]-p[a])+(p[i]-p[b]));
      float error = sag[2*i+axis]-current;
      // Limit the restoring impulse at a sharp pinch.
      V change = normal*(.128f*std::clamp(error,-.0035f,.0035f)/(4*wi+wa+wb));
      p[a]=p[a]-change*wa;
      p[b]=p[b]-change*wb;
      p[i]=p[i]+change*(2*wi);
    }
  }
}

extern "C" void solve(int n, V *p, V *prev, int count, const Link *edges,
                      int obstacles, const Box *boxes, const V *fill, int grab,
                      const V *target, float skin, int nf, const int *faces,
                      V *reaction, int jaws, const int *tri, const float *w, int pairs, const int *panel, const Plane *planes, const float *mass,
                      int width, const float *sag, const float *clearance,
                      V *reactions, const float *foldLoad, const V *pattern) {
  *reaction = {};
  const int steps = fill ? 2 : 4;
  const float dt = .02f / steps;
  auto anchor = [&]() {
    if (!tri)
      return p[grab];
    return p[tri[0]] * w[0] + p[tri[1]] * w[1] + p[tri[2]] * w[2];
  };
  // Sum the actual projected displacement of each particle. With a wet
  // sheet each displacement carries its local mass (kg), otherwise the
  // caller supplies the common dry particle mass once per control step.
  auto gripMove = [&](int i, V delta) {
    p[i] = p[i] + delta;
    *reaction = *reaction - delta * (mass ? mass[i] : 1.f);
  };
  // A remote fold can brush the pinch without being clamped. Fix the
  // influence in material coordinates for the lifetime of a sheet grip.
  V patch = pattern ? pattern[tri[0]] * w[0] + pattern[tri[1]] * w[1]
                        + pattern[tri[2]] * w[2] : V{};
  V origin = jaws ? anchor() : V{};
  for (int s = 0; s < steps; s++) {
    for (int i = 0; i < n; i++) {
      V old = p[i];
      V vel = ((old - prev[i]) * (fill   ? .68f
                                  : jaws ? .967f
                                         : .992f))
                  .limit(.035f);
      p[i] = old + vel + V{0, 0, -9.81f * dt * dt};
      // The foam already takes the rigid reaction. Let the yarn yield
      // locally within that load path before solving stretch and contact.
      if (foldLoad)
        p[i].z -= foldLoad[i] * dt * dt;
      prev[i] = old;
    }
    V pin = {};
    V goal = jaws ? origin + (*target - origin) * (float(s + 1) / steps)
                  : (grab >= 0 ? *target : V{});
    if (grab >= 0)
      pin = anchor() + (goal - anchor()).limit(fill ? .024f : .018f);
    for (int iter = 0; iter < (fill ? 3 : 7); iter++) {
      for (int k = 0; k < count; k++) {
        auto &e = edges[iter % 2 ? count - 1 - k : k];
        V &a = p[int(e.i)], &b = p[int(e.j)];
        V d = b - a;
        V u = d *
              (.5f * e.stiffness * (1 - e.length / std::max(.00001f, d.len())));
        if (mass) {
          // Inverse-mass projection keeps the centre of mass fixed when
          // absorbed water loads one end of a yarn more than the other.
          float ma = mass[int(e.i)], mb = mass[int(e.j)];
          a = a + u * (2.f * mb / (ma + mb));
          b = b - u * (2.f * ma / (ma + mb));
        } else {
          a = a + u;
          b = b - u;
        }
      }
      if (sag && width*width==n) bends(p,mass,width,sag,iter%2);
      if (fill)
        for (int i = 0; i < n; i++)
          p[i] = p[i] + (fill[i] - p[i]) * .23f;
      // The opposing panels enclose filling even near the seam. Allow
      // compression, but resist inversion along the deformed thickness axis.
      for (int k = 0; k < pairs; k++) {
        int a = panel[2*k], b = panel[2*k+1];
        V span = fill[a] - fill[b];
        float r = span.dot(span);
        float deficit = .55f*r - span.dot(p[a] - p[b]);
        if (deficit > 0 && r > 1e-10f) {
          V move = span * (.5f * deficit / r);
          p[a] = p[a] + move;
          p[b] = p[b] - move;
        }
      }
      if (grab >= 0) {
        V center = anchor();
        V move = pin - center;
        for (int i = 0; i < n; i++) {
          V d = pattern ? pattern[i] - patch : p[i] - center;
          float falloff = (pattern ? .04f : .0175f) / (skin * skin);
          if (tri || i != grab)
            gripMove(i, move * std::max(0.f, 1.f - falloff * d.dot(d)));
        }
        if (tri) {
          // Project the material point, conserving its barycentric coordinates.
          float scale[3];
          for (int k = 0; k < 3; ++k)
            scale[k] = mass ? w[k] / mass[tri[k]] : w[k];
          float inv = 1.f / (w[0]*scale[0] + w[1]*scale[1] + w[2]*scale[2]);
          V correction = (pin - anchor()) * inv;
          for (int k = 0; k < 3; ++k)
            gripMove(tri[k], correction * scale[k]);
        } else {
          gripMove(grab, pin - p[grab]);
        }
      }
      // A stuffed cover can buckle under a wrist even while its opposite
      // panels stay separated. Resist local inversion in the tangent plane
      // of the deforming filling, before enforcing hard obstacle contacts.
      if (fill && grab < 0) {
        for (int k = 0; k < nf; ++k) {
          int a = faces[3*k], b = faces[3*k+1], c = faces[3*k+2];
          V axis = cross(fill[b] - fill[a], fill[c] - fill[a]);
          V u = p[b] - p[a], v = p[c] - p[a];
          float deficit = .35f * axis.dot(axis) - axis.dot(cross(u, v));
          if (deficit <= 0) continue;
          V gb = cross(v, axis), gc = cross(axis, u), ga = V{} - (gb + gc);
          float scale = deficit / std::max(1e-20f, ga.dot(ga) + gb.dot(gb) + gc.dot(gc));
          p[a] = p[a] + ga * scale;
          p[b] = p[b] + gb * scale;
          p[c] = p[c] + gc * scale;
        }
      }
      if (!fill && iter % 3 == 2)
        separate(n, p, skin * 1.9f, mass);
      // Compressed pleats can cross between stretch iterations during a
      // pull. Separate layers before the final stretch and obstacle pass.
      if (foldLoad && iter == 4) {
        edgeContacts(n, p, prev, skin * 1.55f, mass);
        layers(n, p, prev, nf, faces, skin * 1.48f, mass);
      }
      if (!fill && iter == 6 && (skin > .006f || sag))
        edgeContacts(n, p, prev, skin * 1.55f, mass);
      if (!fill && iter == 6)
        layers(n, p, prev, nf, faces, skin * 1.48f, mass);
      if (!fill && iter % 2 == 1)
        continue;
      for (int j = 0; j < obstacles; j++) {
        auto &box = boxes[j];
        for (int i = 0; i < n; i++) {
          // The pinch constraint already accounts for compression at this node.
          if (j < jaws && (i == grab || (tri && ((i == tri[0] && w[0] > 0) ||
              (i == tri[1] && w[1] > 0) || (i == tri[2] && w[2] > 0)))))
            continue;
          V push = contact(p[i], box, clearance ? clearance[i] : skin, planes);
          float r = push.dot(push);
          if (r <= 0)
            continue;
          V v = p[i] - prev[i], t = v - push * (v.dot(push) / r);
          V friction = t.limit(.78f * std::sqrt(r));
          if (reactions) {
            // Reaction of the normal and sliding projections about the
            // obstacle centre. Caller converts displacements to impulses.
            V f = friction - push, a = p[i] - box.center;
            // Seat-backed upward pressure is resolved at the rigid tick.
            // Exclude its moment too so we do not apply the load twice.
            if (p[i].x >= -2.95f && p[i].x <= -2.25f &&
                std::abs(p[i].y + .25f) < 1.33f &&
                p[i].z > .465f && p[i].z < .71f)
              f.z = std::min(0.f, f.z);
            V moment{a.y * f.z - a.z * f.y, a.z * f.x - a.x * f.z,
                     a.x * f.y - a.y * f.x};
            reactions[2*j] = reactions[2*j] + f;
            reactions[2*j+1] = reactions[2*j+1] + moment;
          }
          if (j < jaws)
            *reaction = *reaction + (friction - push) * (mass ? mass[i] : 1.f);
          p[i] = p[i] + push - friction;
        }
      }
      for (int i = 0; i < n; i++) {
        const float floor = .01f + (clearance ? clearance[i] : skin);
        if (p[i].z < floor) {
          p[i].z = floor;
          p[i].x = .55f * p[i].x + .45f * prev[i].x;
          p[i].y = .55f * p[i].y + .45f * prev[i].y;
        }
      }
    }
  }
}
extern "C" void normals(int n, V *p, V *out, int nf, int *idx) {
  std::fill_n(out, n, V{});
  for (int i = 0; i < nf; i++, idx += 3) {
    V a = p[idx[1]] - p[idx[0]], b = p[idx[2]] - p[idx[0]];
    V f = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    for (int j = 0; j < 3; j++)
      out[idx[j]] = out[idx[j]] + f;
  }
  for (int i = 0; i < n; i++)
    out[i] = out[i] * (1 / std::max(1e-10f, out[i].len()));
}

#include "crumbs.h"
#include "shallow.h"
#include "basin_flow.h"
#include "fringe.h"
#include "rain.h"

// Resolve the backed part of the throw against the moving filling between
// textile ticks. Each sample belongs to at most one convex section.
extern "C" void loft(int n, const V *points, const int *seat, const float *lift,
                     int count, const Box *boxes, const Plane *planes,
                     const V *velocity, V *result, float *pressure,
                     const V *yarn) {
  for (int i=0; i<n; ++i) {
    int cell=seat[i];
    V p=points[i];
    p.z += lift[cell];
    float best=0;
    int id=-1;
    for (int j=0; j<count; ++j) {
      V v=contact(p,boxes[j],.013f,planes);
      if (-v.z>best) {
        best=-v.z;
        id=j;
      }
    }
    if (id<0) continue;
    V a=p-boxes[id].center, w=velocity[2*id], v=velocity[2*id+1];
    float vz=v.z+w.x*a.y-w.y*a.x+lift[cell+60];
    float f=std::max(0.f, 175.f*(best-.003f)-1.9f*vz);
    f=std::min(f,3.f);
    // Resist slip at the moving contact, including motion from rotation.
    V slip{v.x+w.y*a.z-w.z*a.y, v.y+w.z*a.x-w.x*a.z, 0};
    V force=(V{yarn[i].x,yarn[i].y,0}-slip).limit(.65f*f + 1e-12f);
    force.z=f;
    V moment{a.y*f-a.z*force.y, a.z*force.x-a.x*f, a.x*force.y-a.y*force.x};
    result[2*id]=result[2*id]+force;
    result[2*id+1]=result[2*id+1]+moment;
    pressure[cell]+=f;
    pressure[60+i]=f;
  }
}

// Approximate diffuse visibility between two moving textiles with oriented
// triangle patches. Use the simulation mesh for emitters, including its
// compressed folds, and evaluate on the finer render mesh for receivers.
extern "C" void fabricShade(int nf, const int *tri, const V *p, int sheet,
                            int count, const float *vertices, int twoSided,
                            float *shade) {
  struct Patch {
    V center, normal;
    float area;
    int next, x, y, z;
  };
  constexpr float reach = .095f;
  auto cell = [](float x) { return int(std::floor(x / reach)); };
  int head[8192];
  std::fill_n(head, 8192, -1);
  std::vector<Patch> patches;
  patches.reserve(nf);
  V low{1e6f,1e6f,1e6f}, high{-1e6f,-1e6f,-1e6f};
  for (int i=0; i<nf; ++i,tri+=3) {
    V a=p[tri[0]], b=p[tri[1]], c=p[tri[2]];
    V norm=cross(b-a,c-a);
    float area=norm.len()*.5f;
    if (area<1e-10f) continue;
    V q=(a+b+c)*(1.f/3);
    low={std::min(low.x,q.x),std::min(low.y,q.y),std::min(low.z,q.z)};
    high={std::max(high.x,q.x),std::max(high.y,q.y),std::max(high.z,q.z)};
    int x=cell(q.x), y=cell(q.y), z=cell(q.z);
    auto h=bucket(x,y,z);
    patches.push_back({q,norm*(.5f/area),area,head[h],x,y,z});
    head[h]=int(patches.size())-1;
  }
  for (int i=0; i<count; ++i,vertices+=8) {
    V q{vertices[0],vertices[1],vertices[2]};
    if (q.x<low.x-reach || q.y<low.y-reach || q.z<low.z-reach ||
        q.x>high.x+reach || q.y>high.y+reach || q.z>high.z+reach) continue;
    V n{vertices[3],vertices[4],vertices[5]};
    int x=cell(q.x),y=cell(q.y),z=cell(q.z);
    float sum=0;
    for(int a=x-1;a<=x+1;++a)
      for(int b=y-1;b<=y+1;++b)
        for(int c=z-1;c<=z+1;++c)
          for(int j=head[bucket(a,b,c)]; j>=0; j=patches[j].next) {
            auto &s=patches[j];
            if(a!=s.x || b!=s.y || c!=s.z) continue;
            V d=s.center-q;
            float r=d.dot(d);
            if(r>=reach*reach || r<1e-10f) continue;
            float incoming=n.dot(d), facing=-s.normal.dot(d);
            if(twoSided) incoming=std::abs(incoming);
            if(sheet) facing=std::abs(facing);
            if(incoming<=0 || facing<=0) continue;
            float falloff=1-r/(reach*reach);
            sum+=falloff*falloff*incoming*facing/r*s.area/(3.141593f*r+s.area);
          }
    shade[i]+=sum;
  }
}

// Limit the loft where two distant parts of the material grid overlap.
// The folded mid-surface stays on the original collision triangles at
// tight bends, where a cubic midpoint can overshoot a neighbouring layer.
extern "C" void fitPile(int n, const V *cloth, V *fine, float *depth) {
  int w = n * 2 - 1;
  int head[8192];
  std::fill_n(head,8192,-1);
  std::vector<int> next(w*w);
  auto cell=[](float f){return int(std::floor(f*40));};
  for(int i=0;i<w*w;i++){
    V p=fine[i];
    auto h=bucket(cell(p.x),cell(p.y),cell(p.z));
    next[i]=head[h];
    head[h]=i;
  }
  std::vector<float> limit(w*w, .025f);
  for(int i=0;i<w*w;i++){
    V p=fine[i];
    int x=cell(p.x),y=cell(p.y),z=cell(p.z);
    float best=.025f*.025f;
    for(int a=x-1;a<=x+1;++a)
      for(int b=y-1;b<=y+1;++b)
        for(int c=z-1;c<=z+1;++c)
          for(int j=head[bucket(a,b,c)];j>=0;j=next[j]){
            if(std::abs(i/w-j/w)<=1 && std::abs(i%w-j%w)<=1) continue;
            V d=fine[j]-p;
            best=std::min(best,d.dot(d));
          }
    limit[i]=std::sqrt(best);
  }
  for(int i=0;i<w*w;i++){
    int y=i/w,x=i%w;
    float gap=limit[i];
    for(int a=std::max(0,y-1);a<=std::min(w-1,y+1);a++)
      for(int b=std::max(0,x-1);b<=std::min(w-1,x+1);b++)
        gap=std::min(gap,limit[a*w+b]+.001f);
    float blend=std::clamp((.018f-gap)/.009f,0.f,1.f);
    int j=y/2*n+x/2;
    V midpoint=(cloth[j]+cloth[j+(y%2)*n+x%2])*.5f;
    if(x!=w-1) fine[i]=fine[i]+(midpoint-fine[i])*blend;
    depth[i]=std::min(depth[i],std::max(.00055f,(gap-.004f)*.30f));
  }
}
