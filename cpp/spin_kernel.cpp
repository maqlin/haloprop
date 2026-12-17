// Numerical kernel for bound/unbound counts and spin profiles.
// The arithmetic follows cope_TNG_spin.cpp (Barnes-Hut potential + float profiles).
// fast3tree is (C) 2010 Peter Behroozi.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

struct potential {
    float pos[6];
    double pe;
    double ke;
    double r2;
};

#define FAST3TREE_TYPE struct potential
#define FAST3TREE_DIM 3
#define POINTS_PER_LEAF 10
#define FAST3TREE_PREFIX POTENTIAL
#define POTENTIAL_ERR_TOL 1.0
#define FAST3TREE_EXTRA_INFO float mass_center[3]; float m, dmin; int64_t num_unbound;
#include "third_party/fast3tree.c"

static float g_parmass = 4.7e7f;

static double weff(double a) {
    const double WA = 0.0;
    const double W0 = -1.0;
    if (a != -1.0) {
        return W0 + WA - WA * (a - 1.0) / std::log(a);
    }
    return W0;
}

static double hubble_scaling_impl(double z, double omegam) {
    double z1 = 1.0 + z;
    double a = 1.0 / z1;
    return std::sqrt(omegam * (z1 * z1 * z1) + (1.0 - omegam) * std::pow(a, -3.0 * (1.0 + weff(a))));
}

static double calc_vird(double rs, double omegam) {
    const double PI = 3.141592653;
    const double CRITICAL_DENSITY = 2.77519737e11;
    double a = 1.0 / (1.0 + rs);
    double cons = omegam * CRITICAL_DENSITY / std::pow(a, 3.0);
    double hscale = hubble_scaling_impl(rs, omegam);
    double x = (omegam / std::pow(a, 3.0)) / std::pow(hscale, 2.0) - 1.0;
    double deltavir = (18.0 * PI * PI + 82.0 * x - 39.0 * x * x) / (1.0 + x);
    return deltavir * cons;
}

static double convert_mvir2rvir_impl(double rs, double omegam, double mvir) {
    const double PI = 3.141592653;
    double vird = calc_vird(rs, omegam);
    return std::pow(3.0 * mvir / (4.0 * PI * vird), 1.0 / 3.0);
}

static float radial_distance(float dx, float dy, float dz) {
    return static_cast<float>(std::sqrt(std::pow(dx, 2) + std::pow(dy, 2) + std::pow(dz, 2)));
}

static float period_box_dd(float d1, float d2, float box) {
    float load_d[3];
    load_d[0] = d1 - d2;
    load_d[1] = d1 - d2 + box;
    load_d[2] = d1 - d2 - box;
    if (std::fabs(load_d[0]) <= std::fabs(load_d[1]) && std::fabs(load_d[0]) <= std::fabs(load_d[2])) {
        return load_d[0];
    }
    if (std::fabs(load_d[1]) < std::fabs(load_d[0]) && std::fabs(load_d[1]) < std::fabs(load_d[2])) {
        return load_d[1];
    }
    if (std::fabs(load_d[2]) < std::fabs(load_d[0]) && std::fabs(load_d[2]) < std::fabs(load_d[1])) {
        return load_d[2];
    }
    return d1 - d2;
}

static void refine_position(float &x, float box) {
    while (x < 0.0f) x += box;
    while (x >= box) x -= box;
}

static inline double inv_distance(float *p1, float *p2) {
    double dx, r2 = 0.0;
    for (int k = 0; k < 3; ++k) {
        dx = static_cast<double>(p1[k]) - static_cast<double>(p2[k]);
        r2 += dx * dx;
    }
    double r = std::sqrt(r2);
    const double FORCE_RES = 0.001;
    if (r < FORCE_RES) r = FORCE_RES;
    return 1.0 / r;
}

static inline double distance2(float *p1, float *p2) {
    double dx, r2 = 0.0;
    for (int64_t k = 0; k < 3; ++k) {
        dx = static_cast<double>(p1[k]) - static_cast<double>(p2[k]);
        r2 += dx * dx;
    }
    return r2;
}

static void compute_direct_potential(struct potential *po, int64_t num_po) {
    for (int64_t i = 0; i < num_po; ++i) {
        for (int64_t j = i + 1; j < num_po; ++j) {
            double dpo = static_cast<double>(g_parmass) * inv_distance(po[i].pos, po[j].pos);
            po[i].pe += dpo;
            po[j].pe += dpo;
        }
    }
}

static void compute_dmin(struct tree3_node *n) {
    double sum_x2 = 0.0, bmax = 0.0, dx;
    for (int64_t i = 0; i < n->num_points; ++i) {
        dx = distance2(n->mass_center, n->points[i].pos);
        if (bmax < dx) bmax = dx;
        sum_x2 += dx;
    }
    bmax = std::sqrt(bmax) / 2.0;
    n->dmin = static_cast<float>(bmax + std::sqrt(bmax * bmax + sum_x2 / (n->num_points * POTENTIAL_ERR_TOL)));
}

static void ignore_unbound(struct tree3_node *n) {
    struct potential tmp;
    for (int64_t i = 0; i < n->num_unbound; ++i) {
        if (n->points[i].pe > n->points[i].ke) {
            n->num_unbound--;
            tmp = n->points[n->num_unbound];
            n->points[n->num_unbound] = n->points[i];
            n->points[i] = tmp;
            i--;
        }
    }
}

static void compute_indirect_potential(struct potential *po, int64_t num_po,
                                       struct potential *po2, int64_t num_po2) {
    for (int64_t i = 0; i < num_po; ++i) {
        for (int64_t j = 0; j < num_po2; ++j) {
            po[i].pe += static_cast<double>(g_parmass) * inv_distance(po[i].pos, po2[j].pos);
        }
    }
}

static void compute_mass_centers(struct tree3_node *n) {
    int64_t i, j;
    double pos[3] = {0, 0, 0};
    if (n->div_dim < 0) {
        n->m = g_parmass * static_cast<float>(n->num_points);
        for (i = 0; i < n->num_points; ++i) {
            for (j = 0; j < 3; ++j) pos[j] += n->points[i].pos[j];
        }
        for (j = 0; j < 3; ++j) n->mass_center[j] = pos[j] ? static_cast<float>(pos[j] / static_cast<double>(n->num_points)) : 0.0f;
        compute_dmin(n);
        n->num_unbound = n->num_points;
        ignore_unbound(n);
        return;
    }
    compute_mass_centers(n->left);
    compute_mass_centers(n->right);
    n->m = n->left->m + n->right->m;
    for (j = 0; j < 3; ++j) {
        n->mass_center[j] = n->m ? ((n->right->mass_center[j] * n->right->m +
                                      n->left->mass_center[j] * n->left->m) / n->m) : 0.0f;
    }
    compute_dmin(n);
}

static float monopole_acceptable(struct tree3_node *n, struct tree3_node *n2) {
    float r2 = static_cast<float>(distance2(n->mass_center, n2->mass_center));
    if (r2 > n2->dmin * n2->dmin) return 1.0f;
    return 0.0f;
}

static void compute_monopole_potentials(struct tree3_node *n, struct tree3_node *n2) {
    int64_t i;
    float r;
    if (n == n2) {
        if (n->num_points > (2 * POINTS_PER_LEAF)) return;
        compute_direct_potential(n->points, n->num_points);
        return;
    }
    for (i = 0; i < 3; ++i) {
        if (n->min[i] < n2->min[i] || n->max[i] > n2->max[i]) break;
    }
    if (i == 3 || !monopole_acceptable(n, n2)) {
        if (n2->div_dim < 0) {
            compute_indirect_potential(n->points, n->num_unbound, n2->points, n2->num_points);
        } else {
            compute_monopole_potentials(n, n2->left);
            compute_monopole_potentials(n, n2->right);
        }
    } else {
        for (i = 0; i < n->num_unbound; ++i) {
            r = static_cast<float>(std::sqrt(distance2(n->points[i].pos, n2->mass_center)));
            n->points[i].pe += n2->m / r;
        }
    }
}

static void compute_kinetic_energy(struct potential *po, int64_t nump, double redshift, double omegam) {
    const double Gc = 4.30117902e-9;
    const double conv_const = 0.5 / Gc;
    const double hubble = 100.0 * hubble_scaling_impl(redshift, omegam);
    for (int64_t i = 0; i < nump; ++i) {
        double dv;
        po[i].ke = 0.0;
        for (int j = 0; j < 3; ++j) {
            dv = po[i].pos[j + 3] + hubble * po[i].pos[j];
            po[i].ke += dv * dv;
        }
        po[i].ke *= conv_const;
    }
}

static void compute_potential(struct potential *po, int64_t nump) {
    struct fast3tree *tree = fast3tree_init(nump, po);
    compute_mass_centers(tree->root);
    const int64_t nnodes = tree->num_nodes;
#pragma omp parallel for schedule(dynamic, 8)
    for (int64_t i = 0; i < nnodes; ++i) {
        if (tree->root[i].div_dim < 0) {
            compute_monopole_potentials(tree->root + i, tree->root);
        }
    }
    double pe_min = 1e100;
    for (int64_t i = 0; i < nump; ++i) {
        if (po[i].pe < pe_min) pe_min = po[i].pe;
    }
    for (int64_t i = 0; i < nump; ++i) po[i].pe -= pe_min;
    fast3tree_free(&tree);
}

struct OrderKey {
    int32_t legacy_file;
    int32_t cell;
    int32_t hdf5_file;
    int64_t row;
    int64_t index;
};

static bool operator<(const OrderKey &a, const OrderKey &b) {
    if (a.legacy_file != b.legacy_file) return a.legacy_file < b.legacy_file;
    if (a.cell != b.cell) return a.cell < b.cell;
    if (a.hdf5_file != b.hdf5_file) return a.hdf5_file < b.hdf5_file;
    if (a.row != b.row) return a.row < b.row;
    return a.index < b.index;
}

static int cell_id_in_file(float x, float y, float z, const float *bmin, const float *bmax, int grid) {
    float dx = (bmax[0] - bmin[0]) / static_cast<float>(grid);
    float dy = (bmax[1] - bmin[1]) / static_cast<float>(grid);
    float dz = (bmax[2] - bmin[2]) / static_cast<float>(grid);
    int xid = dx > 0.0f ? static_cast<int>((x - bmin[0]) / dx) : 0;
    int yid = dy > 0.0f ? static_cast<int>((y - bmin[1]) / dy) : 0;
    int zid = dz > 0.0f ? static_cast<int>((z - bmin[2]) / dz) : 0;
    if (xid < 0) xid = 0;
    if (yid < 0) yid = 0;
    if (zid < 0) zid = 0;
    if (xid >= grid) xid = grid - 1;
    if (yid >= grid) yid = grid - 1;
    if (zid >= grid) zid = grid - 1;
    return xid * grid * grid + yid * grid + zid;
}

struct HaloSpinResult {
    double rvir;
    double redshift;
    double omega0;
    int32_t nbins;
    int64_t n_selected;
    int64_t n_bound;
    int64_t n_unbound;
};

static std::string format_profiles(const std::vector<float> &npro,
                                   const std::vector<float> &spin,
                                   const std::vector<float> &vel,
                                   int nbins) {
    std::ostringstream fout;
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < nbins; ++k) {
            int s = (j * nbins + k) * 3;
            fout << npro[j * nbins + k] << " ";
            fout << spin[s] << " " << spin[s + 1] << " " << spin[s + 2] << " ";
            fout << vel[s] << " " << vel[s + 1] << " " << vel[s + 2] << " ";
            fout << "\n";
        }
    }
    return fout.str();
}

extern "C" {

double haloprop_hubble_scaling(double z, double omegam) {
    return hubble_scaling_impl(z, omegam);
}

double haloprop_rvir(double z, double omegam, double mvir_msun) {
    return convert_mvir2rvir_impl(z, omegam, mvir_msun);
}

int haloprop_spin_profile(
    const float *pos,
    const float *vel,
    const int32_t *hdf5_file,
    const int64_t *row,
    int64_t n,
    double hx, double hy, double hz,
    double hvx, double hvy, double hvz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float rmax_over_rvir,
    int nbins,
    float particle_mass,
    int use_legacy_order,
    int nbox,
    int nrank,
    int files_per_rank,
    int cell_grid,
    const float *legacy_bmin,
    const float *legacy_bmax,
    float *out_n,
    float *out_spin,
    float *out_vel,
    char *out_text,
    int text_cap,
    HaloSpinResult *meta) {

    if (!pos || !vel || !out_n || !out_spin || !out_vel || !meta || nbins <= 0 || n < 0) return 1;
    g_parmass = particle_mass;
    const float box_f = static_cast<float>(box);
    const float hx_f = static_cast<float>(hx);
    const float hy_f = static_cast<float>(hy);
    const float hz_f = static_cast<float>(hz);
    const double rvir = convert_mvir2rvir_impl(redshift, omega0, mvir_1e10 * 1e10);
    const float rmax = rmax_over_rvir;
    const float rmin = 0.0f;
    const float n_logint = static_cast<float>(nbins) / (rmax - rmin);

    std::vector<int64_t> selected;
    selected.reserve(static_cast<size_t>(std::min(n, static_cast<int64_t>(1000000))));
    for (int64_t i = 0; i < n; ++i) {
        float px = pos[3 * i];
        float py = pos[3 * i + 1];
        float pz = pos[3 * i + 2];
        refine_position(px, box_f);
        refine_position(py, box_f);
        refine_position(pz, box_f);
        float dx = static_cast<float>(period_box_dd(px, hx_f, box_f) / (1.0 + redshift));
        float dy = static_cast<float>(period_box_dd(py, hy_f, box_f) / (1.0 + redshift));
        float dz = static_cast<float>(period_box_dd(pz, hz_f, box_f) / (1.0 + redshift));
        float dr = radial_distance(dx, dy, dz);
        float rratio = static_cast<float>(dr / rvir);
        if (rratio >= rmax) continue;
        selected.push_back(i);
    }

    if (use_legacy_order && hdf5_file && row && legacy_bmin && legacy_bmax && nbox > 0 && nrank > 0) {
        const double edge = box / static_cast<double>(nbox);
        std::vector<OrderKey> keys(selected.size());
        for (size_t s = 0; s < selected.size(); ++s) {
            int64_t i = selected[s];
            float px = pos[3 * i];
            float py = pos[3 * i + 1];
            float pz = pos[3 * i + 2];
            refine_position(px, box_f);
            refine_position(py, box_f);
            refine_position(pz, box_f);
            int ix = static_cast<int>(static_cast<double>(px) / edge);
            int iy = static_cast<int>(static_cast<double>(py) / edge);
            int iz = static_cast<int>(static_cast<double>(pz) / edge);
            if (ix < 0) ix = 0;
            if (iy < 0) iy = 0;
            if (iz < 0) iz = 0;
            if (ix >= nbox) ix = nbox - 1;
            if (iy >= nbox) iy = nbox - 1;
            if (iz >= nbox) iz = nbox - 1;
            int lin = ix * nbox * nbox + iy * nbox + iz;
            int rank = files_per_rank > 0 ? hdf5_file[i] / files_per_rank : 0;
            if (rank < 0) rank = 0;
            if (rank >= nrank) rank = nrank - 1;
            int legacy = lin * nrank + rank;
            OrderKey key;
            key.legacy_file = legacy;
            key.cell = cell_id_in_file(px, py, pz, legacy_bmin + 3 * legacy, legacy_bmax + 3 * legacy, cell_grid);
            key.hdf5_file = hdf5_file[i];
            key.row = row[i];
            key.index = i;
            keys[s] = key;
        }
        std::sort(keys.begin(), keys.end());
        for (size_t s = 0; s < keys.size(); ++s) selected[s] = keys[s].index;
    }

    const int64_t nsel = static_cast<int64_t>(selected.size());
    std::vector<potential> po(static_cast<size_t>(nsel));
    for (int64_t s = 0; s < nsel; ++s) {
        int64_t i = selected[s];
        float px = pos[3 * i];
        float py = pos[3 * i + 1];
        float pz = pos[3 * i + 2];
        refine_position(px, box_f);
        refine_position(py, box_f);
        refine_position(pz, box_f);
        float dx = static_cast<float>(period_box_dd(px, hx_f, box_f) / (1.0 + redshift));
        float dy = static_cast<float>(period_box_dd(py, hy_f, box_f) / (1.0 + redshift));
        float dz = static_cast<float>(period_box_dd(pz, hz_f, box_f) / (1.0 + redshift));
        float dvx = static_cast<float>(vel[3 * i] / std::sqrt(1.0 + redshift) - hvx);
        float dvy = static_cast<float>(vel[3 * i + 1] / std::sqrt(1.0 + redshift) - hvy);
        float dvz = static_cast<float>(vel[3 * i + 2] / std::sqrt(1.0 + redshift) - hvz);
        float dr = radial_distance(dx, dy, dz);
        po[s].pos[0] = dx;
        po[s].pos[1] = dy;
        po[s].pos[2] = dz;
        po[s].pos[3] = dvx;
        po[s].pos[4] = dvy;
        po[s].pos[5] = dvz;
        po[s].r2 = static_cast<double>(dr * dr);
        po[s].pe = 0.0;
        po[s].ke = 0.0;
    }

    if (nsel > 0) {
        compute_kinetic_energy(po.data(), nsel, redshift, omega0);
        compute_potential(po.data(), nsel);
    }

    std::vector<float> npro(static_cast<size_t>(2 * nbins), 0.0f);
    std::vector<float> spin(static_cast<size_t>(2 * nbins * 3), 0.0f);
    std::vector<float> velpro(static_cast<size_t>(2 * nbins * 3), 0.0f);
    int64_t n_bound = 0, n_unbound = 0;
    for (int64_t s = 0; s < nsel; ++s) {
        int bid = (po[s].pe > po[s].ke) ? 0 : 1;
        if (bid == 0) n_bound++;
        else n_unbound++;
        float dr = static_cast<float>(std::sqrt(po[s].r2));
        float rratio = static_cast<float>(dr / rvir);
        int nrbin = static_cast<int>(n_logint * (rratio - rmin));
        if (nrbin >= nbins || nrbin < 0) continue;
        float dx = po[s].pos[0];
        float dy = po[s].pos[1];
        float dz = po[s].pos[2];
        float vpec_x = po[s].pos[3];
        float vpec_y = po[s].pos[4];
        float vpec_z = po[s].pos[5];
        float dvx = static_cast<float>(vpec_x + 100.0 * hubble_scaling_impl(redshift, omega0) * dx);
        float dvy = static_cast<float>(vpec_y + 100.0 * hubble_scaling_impl(redshift, omega0) * dy);
        float dvz = static_cast<float>(vpec_z + 100.0 * hubble_scaling_impl(redshift, omega0) * dz);
        float djx = dy * dvz - dz * dvy;
        float djy = dz * dvx - dx * dvz;
        float djz = dx * dvy - dy * dvx;
        npro[bid * nbins + nrbin] += 1.0f;
        int s3 = (bid * nbins + nrbin) * 3;
        spin[s3] += djx;
        spin[s3 + 1] += djy;
        spin[s3 + 2] += djz;
        velpro[s3] += vpec_x;
        velpro[s3 + 1] += vpec_y;
        velpro[s3 + 2] += vpec_z;
    }

    std::memcpy(out_n, npro.data(), sizeof(float) * static_cast<size_t>(2 * nbins));
    std::memcpy(out_spin, spin.data(), sizeof(float) * static_cast<size_t>(2 * nbins * 3));
    std::memcpy(out_vel, velpro.data(), sizeof(float) * static_cast<size_t>(2 * nbins * 3));
    meta->rvir = rvir;
    meta->redshift = redshift;
    meta->omega0 = omega0;
    meta->nbins = nbins;
    meta->n_selected = nsel;
    meta->n_bound = n_bound;
    meta->n_unbound = n_unbound;

    if (out_text && text_cap > 0) {
        std::string text = format_profiles(npro, spin, velpro, nbins);
        if (static_cast<int>(text.size()) + 1 > text_cap) {
            out_text[0] = '\0';
            return 2;
        }
        std::memcpy(out_text, text.data(), text.size());
        out_text[text.size()] = '\0';
    }
    std::fprintf(stderr, "haloprop: rvir=%.8f Nsel=%lld Nbound=%lld Nunbound=%lld\n",
                 rvir, static_cast<long long>(nsel), static_cast<long long>(n_bound),
                 static_cast<long long>(n_unbound));
    return 0;
}

}  // extern "C"
