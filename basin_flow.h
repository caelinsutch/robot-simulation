// Local-inertia shallow flow over the basin floor. Depths track tea and
// rinse separately, advected with a shared velocity on each cell face.
extern "C" void basin_flow(int nx, int ny, double dx, double seconds,
                           const double *bed, const double *pin, double *depth,
                           double *speed, const double *gap, double *drained) {
  int n = nx * ny;
  int steps = int(std::ceil(seconds / .002));
  double dt = seconds / steps;
  std::vector<double> h(n), change(2 * n);
  for (int s = 0; s < steps; ++s) {
    std::fill(change.begin(), change.end(), 0.);
    for (int i = 0; i < n; ++i)
      h[i] = depth[i] + depth[i + n];
    for (int i = 0; i < n; ++i) {
      auto face = [&](int j, int edge) {
        double &u = speed[edge];
        if (h[i] <= pin[i] && h[j] <= pin[j]) {
          u = 0.;
          return;
        }
        double a = bed[i] + h[i], b = bed[j] + h[j];
        double film = std::max(a, b) - std::max(bed[i], bed[j]);
        if (film <= 0) {
          u = 0.;
          return;
        }
        // A flooded foot has two no-slip boundaries. Its available
        // cross-section shrinks with the clearance and its viscous
        // resistance increases as the inverse square of the clearance.
        bool confined = gap[edge] < film;
        if (confined) {
          film = gap[edge];
          if (film < 1.e-7) {
            u = 0.;
            return;
          }
          // The numerical outlet drop is not pressure across a seal.
          a = std::max(0., a);
          b = std::max(0., b);
        }
        double viscosity = confined ? 12.e-6 : 3.6e-6;
        u = (u + 9.81 * dt * (a - b) / dx) /
            (1. + dt * (2.0 + viscosity / (film * film)));
        u = std::clamp(u, -.58, .58);
        int from = u > 0 ? i : j, to = u > 0 ? j : i;
        if (h[from] <= pin[from])
          return;
        // Each of four faces withdraws at most .232 of the mobile water.
        double fraction = std::abs(u) * dt / dx *
                          std::min(film, h[from] - pin[from]) / h[from];
        for (int k : {0, n}) {
          double flux = depth[from + k] * fraction;
          change[from + k] -= flux;
          if (bed[to] < 0)
            drained[k != 0] += flux * dx * dx;
          else
            change[to + k] += flux;
        }
      };
      if (i % nx + 1 < nx)
        face(i + 1, i);
      if (i + nx < n)
        face(i + nx, i + n);
    }
    for (int i = 0; i < 2 * n; ++i)
      depth[i] += change[i];
  }
}
