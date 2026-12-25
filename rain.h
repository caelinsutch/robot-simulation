// Coordinates and radii in mm, second coordinate points up. Volume in
// microlitres for a hemispherical bead. Film behind a moving bead breaks
// into pinned satellites. A spatial hash keeps coalescence local.
struct Bead {
  float x, y, radius, speed, volume, phase, travel;
};
extern "C" int rain_tick(int count, int capacity, Bead *b, double *drained) {
  constexpr float dt = .005f;
  constexpr int nx = 125, ny = 100;
  std::vector<int> head(nx * ny), next(capacity);
  for (int sub = 0; sub < 4; sub++) {
    std::fill(head.begin(), head.end(), -1);
    int end = count;
    for (int i = 0; i < end; i++) {
      Bead &a = b[i];
      // Adhesion scales with contact width, weight with volume. Moving
      // drops have a lower pinning threshold than resting drops.
      float critical = (a.speed > 1 ? 1.57f : 2.04f) + .22f * std::sin(a.phase);
      float acceleration =
          9810.f * (1 - critical * critical / (a.radius * a.radius));
      a.speed = std::max(0.f, (a.speed + dt * acceleration) / (1 + dt * 13.f));
      float ds = a.speed * dt;
      a.y -= ds;
      a.x += ds * (.054f * std::sin(.089f * a.y + a.phase) +
                   .018f * std::sin(.47f * a.y));
      a.travel += ds;
      // Drain at the sill and the horizontal glazing bar. Never carry a
      // bead around the edge of a pane or through a mullion.
      if (a.y < 54 || a.y > 1546 || (a.y < 846 && a.y > 750) || a.x < 68 ||
          a.x > 1932 || std::abs(a.x - 1000) < 43 || a.radius > 8) {
        *drained += a.volume;
        a.volume = 0;
        continue;
      }
      if (a.travel > 12 + 3 * std::sin(a.phase + a.y * .05f) &&
          count < capacity && a.radius > 1.25f) {
        float r = .49f + .15f * std::sin(a.phase + a.y * .74f);
        float v = 2.0943951f * r * r * r;
        b[count++] = {a.x + .28f * std::sin(a.y),
                      a.y + a.radius * 1.8f + r,
                      r,
                      0,
                      v,
                      a.phase + a.y,
                      0};
        a.volume -= v;
        a.radius = std::cbrt(a.volume / 2.0943951f);
        a.travel = 0;
      }
      int cell = int(a.x / 16) + nx * int(a.y / 16);
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
          int key = cell + dy * nx + dx;
          if (key < 0 || key >= nx * ny)
            continue;
          for (int j = head[key]; j >= 0; j = next[j]) {
            Bead &other = b[j];
            if (other.volume == 0)
              continue;
            float x = other.x - a.x, y = other.y - a.y,
                  r = a.radius + other.radius;
            if (x * x + y * y > r * r)
              continue;
            // Volume-weighted position and tangential momentum.
            float w = other.volume / (a.volume + other.volume);
            a.x += w * x;
            a.y += w * y;
            a.speed += w * (other.speed - a.speed);
            if (w > .5f) {
              a.phase = other.phase;
              a.travel = other.travel;
            }
            a.volume += other.volume;
            a.radius = std::cbrt(a.volume / 2.0943951f);
            other.volume = 0;
          }
        }
      next[i] = head[cell];
      head[cell] = i;
    }
    int live = 0;
    for (int i = 0; i < count; i++)
      if (b[i].volume > 0)
        b[live++] = b[i];
    count = live;
  }
  return count;
}
