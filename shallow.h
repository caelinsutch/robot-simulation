// Depth-averaged, local-inertia shallow water on a moving dish.
// Heights in m, velocities on staggered faces in m/s. The outer band
// of the array is dry padding. A nonnegative outlet index marks a rim cell.
extern "C" void slosh(int n, double dx, double dt, double gravity,
                      const double *bed, const double *potential,
                      const int *outlet, double *depth, double *speed,
                      double *spill) {
  const int size = n * n;
  std::vector<double> flux(size * 2), fraction(size), head(size);
  // Celerity limit for the explicit gravity wave, including a safety
  // margin for the new depth reached in a substep.
  double remaining = dt;
  while (remaining > 1.e-12) {
    double high = 0;
    for (int i = 0; i < size; ++i) {
      high = std::max(high, depth[i]);
      head[i] = potential[i] + gravity * depth[i];
    }
    const double step =
        std::min(remaining, .39 * dx / std::sqrt(gravity * high + .01));
    remaining -= step;
    const double ratio = step / dx;
    for (int k = 0; k < 2; ++k) {
      const int stride = k ? n : 1;
      for (int i = n + 1; i < size - n - 1; ++i) {
        const int j = i + stride, face = k * size + i;
        if ((depth[i] == 0 && depth[j] == 0) || outlet[i] == -2 ||
            outlet[j] == -2) {
          speed[face] = flux[face] = 0.;
          continue;
        }
        // A dry upslope neighbour cannot draw liquid through the bed.
        const double h = (std::max(head[i], head[j]) -
                          std::max(potential[i], potential[j])) /
                         gravity;
        if (h <= 1.e-8) {
          speed[face] = flux[face] = 0.;
          continue;
        }
        // Viscous drag increases sharply as the moving water thins.
        double u = (speed[face] + ratio * (head[i] - head[j])) /
                   (1. + step * (2.6 + 3.e-6 / (h * h)));
        u = std::clamp(u, -1.8, 1.8);
        speed[face] = u;
        flux[face] = ratio * u * std::min(h, u > 0 ? depth[i] : depth[j]);
      }
    }
    // Limit total outgoing volume once per donor, sharing the available
    // water among all faces. Both neighbours use the same signed transfer.
    for (int i = n + 1; i < size - n - 1; ++i) {
      if (depth[i] <= 0.) {
        fraction[i] = 0.;
        continue;
      }
      double send = std::max(flux[i], 0.) - std::min(flux[i - 1], 0.) +
                    std::max(flux[i + size], 0.) -
                    std::min(flux[i + size - n], 0.);
      fraction[i] = send > depth[i] ? depth[i] / send : 1.;
    }
    for (int k = 0; k < 2; ++k) {
      const int stride = k ? n : 1;
      for (int i = n + 1; i < size - n - 1; ++i) {
        const int j = i + stride;
        double f = flux[i + k * size];
        f *= fraction[f > 0 ? i : j];
        depth[i] -= f;
        depth[j] += f;
      }
    }
    for (int i = n + 1; i < size - n - 1; ++i) {
      depth[i] = std::max(0., depth[i]);
      const int arc = outlet[i];
      if (arc < 0 || !depth[i])
        continue;
      // Free discharge over the effective lip, one finite-width crest per cell.
      const double h = depth[i] + bed[i] - .0160;
      if (h <= 0.)
        continue;
      double lost = std::min(depth[i], .48 * ratio * h * std::sqrt(19.62 * h));
      spill[arc] += lost * dx * dx;
      depth[i] -= lost;
    }
  }
}
