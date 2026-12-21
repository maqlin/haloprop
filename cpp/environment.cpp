// Large-scale shells. No tree and no potential.
// The arithmetic follows cope_TNG_2pcf.cpp.

#include <cmath>
#include <cstdint>
#include <vector>

#include "geometry.h"

extern "C" {

int haloprop_environment(
    const float *pos,
    int64_t n,
    double hx, double hy, double hz,
    double box,
    double redshift,
    double rmin,
    double rmax,
    int nbins,
    double n_particles_in_box,
    double *out_count,
    double *out_delta) {
    if (!pos || !out_count || !out_delta || nbins <= 0 || rmin <= 0.0 || rmax <= rmin || n < 0) return 1;
    const double scale = 1.0 + redshift;
    const float box_f = static_cast<float>(box);
    const float hx_f = static_cast<float>(hx);
    const float hy_f = static_cast<float>(hy);
    const float hz_f = static_cast<float>(hz);
    const float rmin_f = static_cast<float>(rmin);
    const float rmax_f = static_cast<float>(rmax);
    const float n_logint = static_cast<float>(nbins) / std::log10(rmax_f / rmin_f);
    std::vector<double> count(static_cast<size_t>(nbins), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        float px = pos[3 * i];
        float py = pos[3 * i + 1];
        float pz = pos[3 * i + 2];
        refine_position(px, box_f);
        refine_position(py, box_f);
        refine_position(pz, box_f);
        double dx = period_box_dd(px, hx_f, box_f) / scale;
        double dy = period_box_dd(py, hy_f, box_f) / scale;
        double dz = period_box_dd(pz, hz_f, box_f) / scale;
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        float rf = static_cast<float>(r);
        if (rf < rmin_f || rf >= rmax_f) continue;
        int bin = static_cast<int>(n_logint * std::log10(rf / rmin_f));
        if (bin < 0 || bin >= nbins) continue;
        count[static_cast<size_t>(bin)] += 1.0;
    }
    const double box_phys = box / scale;
    const double nbar = (n_particles_in_box > 0.0 && box_phys > 0.0)
                            ? n_particles_in_box / (box_phys * box_phys * box_phys)
                            : 0.0;
    const double pi = 3.141592653;
    for (int k = 0; k < nbins; ++k) {
        double rin = rmin * std::pow(rmax / rmin, static_cast<double>(k) / nbins);
        double rout = rmin * std::pow(rmax / rmin, static_cast<double>(k + 1) / nbins);
        double volume = 4.0 / 3.0 * pi * (rout * rout * rout - rin * rin * rin);
        out_count[k] = count[static_cast<size_t>(k)];
        out_delta[k] = (nbar > 0.0 && volume > 0.0) ? count[static_cast<size_t>(k)] / (nbar * volume) - 1.0 : 0.0;
    }
    return 0;
}

}  // extern "C"
