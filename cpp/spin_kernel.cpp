// Kinetic energy and the Barnes-Hut potential run only when a result needs
// the bound/unbound split: spin, the unbound count, and properties that keep
// only bound particles (shape, beta). Concentration and the large-scale
// shells never call evaluate_energy.
// The arithmetic follows cope_TNG_spin.cpp and cope_TNG_2pcf.cpp.
// fast3tree is (C) 2010 Peter Behroozi.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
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

struct HaloSpinResult {
    double rvir;
    double redshift;
    double omega0;
    int32_t nbins;
    int64_t n_selected;
    int64_t n_bound;
    int64_t n_unbound;
};

struct HaloScalars {
    double cvmax;
    double beta;
    double alen;
    double blen;
    double clen;
    double a_axis[3];
    double b_axis[3];
    double c_axis[3];
};

struct Prepared {
    std::vector<potential> po;
    double rvir;
};

static int build_particles(
    const float *pos,
    const float *vel,
    int64_t n,
    double hx, double hy, double hz,
    double hvx, double hvy, double hvz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float rmax_over_rvir,
    float particle_mass,
    Prepared *prepared) {
    if (!pos || !prepared || n < 0 || rmax_over_rvir <= 0.0f) return 1;
    g_parmass = particle_mass;
    const float box_f = static_cast<float>(box);
    const float hx_f = static_cast<float>(hx);
    const float hy_f = static_cast<float>(hy);
    const float hz_f = static_cast<float>(hz);
    const double rvir = convert_mvir2rvir_impl(redshift, omega0, mvir_1e10 * 1e10);
    const float rmax = rmax_over_rvir;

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

    const int64_t nsel = static_cast<int64_t>(selected.size());
    prepared->po.assign(static_cast<size_t>(nsel), potential());
    prepared->rvir = rvir;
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
        float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
        if (vel) {
            dvx = static_cast<float>(vel[3 * i] / std::sqrt(1.0 + redshift) - hvx);
            dvy = static_cast<float>(vel[3 * i + 1] / std::sqrt(1.0 + redshift) - hvy);
            dvz = static_cast<float>(vel[3 * i + 2] / std::sqrt(1.0 + redshift) - hvz);
        }
        float dr = radial_distance(dx, dy, dz);
        prepared->po[static_cast<size_t>(s)].pos[0] = dx;
        prepared->po[static_cast<size_t>(s)].pos[1] = dy;
        prepared->po[static_cast<size_t>(s)].pos[2] = dz;
        prepared->po[static_cast<size_t>(s)].pos[3] = dvx;
        prepared->po[static_cast<size_t>(s)].pos[4] = dvy;
        prepared->po[static_cast<size_t>(s)].pos[5] = dvz;
        prepared->po[static_cast<size_t>(s)].r2 = static_cast<double>(dr * dr);
        prepared->po[static_cast<size_t>(s)].pe = 0.0;
        prepared->po[static_cast<size_t>(s)].ke = 0.0;
    }
    return 0;
}

static void evaluate_energy(Prepared *prepared, double redshift, double omega0) {
    const int64_t nsel = static_cast<int64_t>(prepared->po.size());
    if (nsel <= 0) return;
    compute_kinetic_energy(prepared->po.data(), nsel, redshift, omega0);
    compute_potential(prepared->po.data(), nsel);
}

static void write_meta(HaloSpinResult *meta, double rvir, double redshift, double omega0,
                       int32_t nbins, int64_t n_selected, int64_t n_bound, int64_t n_unbound) {
    meta->rvir = rvir;
    meta->redshift = redshift;
    meta->omega0 = omega0;
    meta->nbins = nbins;
    meta->n_selected = n_selected;
    meta->n_bound = n_bound;
    meta->n_unbound = n_unbound;
}

static bool jacbi_cor(double *matrix, int n_dim, double *vectors, double *eigenvalues, double eps, int max_iter) {
    for (int i = 0; i < n_dim; ++i) {
        vectors[i * n_dim + i] = 1.0;
        for (int j = 0; j < n_dim; ++j) {
            if (i != j) vectors[i * n_dim + j] = 0.0;
        }
    }
    int n_count = 0;
    while (1) {
        double db_max = matrix[1];
        int n_row = 0;
        int n_col = 1;
        for (int i = 0; i < n_dim; ++i) {
            for (int j = 0; j < n_dim; ++j) {
                double d = std::fabs(matrix[i * n_dim + j]);
                if ((i != j) && (d > db_max)) {
                    db_max = d;
                    n_row = i;
                    n_col = j;
                }
            }
        }
        if (db_max < eps) break;
        if (n_count > max_iter) break;
        n_count++;
        double db_app = matrix[n_row * n_dim + n_row];
        double db_apq = matrix[n_row * n_dim + n_col];
        double db_aqq = matrix[n_col * n_dim + n_col];
        double db_angle = 0.5 * std::atan2(-2 * db_apq, db_aqq - db_app);
        double db_sin = std::sin(db_angle);
        double db_cos = std::cos(db_angle);
        double db_sin2 = std::sin(2 * db_angle);
        double db_cos2 = std::cos(2 * db_angle);
        matrix[n_row * n_dim + n_row] = db_app * db_cos * db_cos + db_aqq * db_sin * db_sin + 2 * db_apq * db_cos * db_sin;
        matrix[n_col * n_dim + n_col] = db_app * db_sin * db_sin + db_aqq * db_cos * db_cos - 2 * db_apq * db_cos * db_sin;
        matrix[n_row * n_dim + n_col] = 0.5 * (db_aqq - db_app) * db_sin2 + db_apq * db_cos2;
        matrix[n_col * n_dim + n_row] = matrix[n_row * n_dim + n_col];
        for (int i = 0; i < n_dim; ++i) {
            if ((i != n_col) && (i != n_row)) {
                int u = i * n_dim + n_row;
                int w = i * n_dim + n_col;
                db_max = matrix[u];
                matrix[u] = matrix[w] * db_sin + db_max * db_cos;
                matrix[w] = matrix[w] * db_cos - db_max * db_sin;
            }
        }
        for (int j = 0; j < n_dim; ++j) {
            if ((j != n_col) && (j != n_row)) {
                int u = n_row * n_dim + j;
                int w = n_col * n_dim + j;
                db_max = matrix[u];
                matrix[u] = matrix[w] * db_sin + db_max * db_cos;
                matrix[w] = matrix[w] * db_cos - db_max * db_sin;
            }
        }
        for (int i = 0; i < n_dim; ++i) {
            int u = i * n_dim + n_row;
            int w = i * n_dim + n_col;
            db_max = vectors[u];
            vectors[u] = vectors[w] * db_sin + db_max * db_cos;
            vectors[w] = vectors[w] * db_cos - db_max * db_sin;
        }
    }
    std::multimap<double, int> eigen_map;
    for (int i = 0; i < n_dim; ++i) {
        eigenvalues[i] = matrix[i * n_dim + i];
        eigen_map.insert(std::make_pair(eigenvalues[i], i));
    }
    std::vector<double> tmp(static_cast<size_t>(n_dim * n_dim));
    auto iter = eigen_map.rbegin();
    for (int j = 0; j < n_dim && iter != eigen_map.rend(); ++iter, ++j) {
        for (int i = 0; i < n_dim; ++i) tmp[static_cast<size_t>(i * n_dim + j)] = vectors[i * n_dim + iter->second];
        eigenvalues[j] = iter->first;
    }
    for (int i = 0; i < n_dim; ++i) {
        double sum = 0;
        for (int j = 0; j < n_dim; ++j) sum += tmp[static_cast<size_t>(j * n_dim + i)];
        if (sum < 0) {
            for (int j = 0; j < n_dim; ++j) tmp[static_cast<size_t>(j * n_dim + i)] *= -1;
        }
    }
    std::memcpy(vectors, tmp.data(), sizeof(double) * static_cast<size_t>(n_dim * n_dim));
    return true;
}

static double fit_concentration(double y) {
    return std::log(1.0 + y) - y / (1.0 + y);
}

static double calc_vmax(const std::vector<potential> &po, double rvir) {
    const double gc = 4.30117902e-9;
    const int vmax_bins = 100;
    int bins[vmax_bins];
    std::memset(bins, 0, sizeof(bins));
    double rscale = static_cast<double>(vmax_bins) / rvir;
    for (size_t i = 0; i < po.size(); ++i) {
        double r = std::sqrt(po[i].r2);
        int bin = static_cast<int>(r * rscale);
        if (bin >= vmax_bins) continue;
        if (bin < 0) bin = 0;
        bins[bin]++;
    }
    double tp = 0.0, vmax = 0.0;
    for (int i = 0; i < vmax_bins; ++i) {
        double r = (i + 1.0) / rscale;
        if (r < 0.001) r = 0.001;
        tp += bins[i];
        double vcirc = tp / r;
        if (vcirc > vmax) vmax = vcirc;
    }
    return std::sqrt(gc * vmax * g_parmass);
}

static double calc_cvmax(const std::vector<potential> &po, double mvir_1e10, double rvir) {
    double mvir = mvir_1e10 * 1e10;
    double vvir = std::sqrt((2 * 6.754 * mvir / (rvir * 3.1 * 1e9)));
    double vmax = calc_vmax(po, rvir);
    double ratio = vmax / vvir;
    double eps = 0.2, tol = 0.000001;
    double cmin = 2.4, cmax = 200.0;
    int ncount = 0;
    while (eps > tol) {
        if (ncount++ > 100) break;
        double cnow = (cmax + cmin) / 2.0;
        double anow = std::sqrt(0.216 * cnow / fit_concentration(cnow));
        if (anow >= ratio) cmax = cnow;
        else cmin = cnow;
        eps = std::fabs(anow - ratio);
    }
    return (cmax + cmin) / 2.0;
}

static void calc_shape(const std::vector<potential> &po, double rvir, double times, int iters,
                       int bound_only, HaloScalars *out) {
    const int ndim = 3;
    double radius = times * rvir;
    double hbta = 0.0, hcta = 0.0;
    double eig[3];
    double orth[9];
    double mass[9];
    for (int i = 0; i < ndim; ++i) {
        orth[ndim * i + i] = 1.0;
        eig[i] = radius * radius;
        for (int j = 0; j < ndim; ++j) {
            if (i != j) orth[ndim * i + j] = 0.0;
        }
    }
    for (int iter = 0; iter < iters; ++iter) {
        double weight = 0.0;
        for (int p = 0; p < ndim * ndim; ++p) mass[p] = 0.0;
        for (size_t id = 0; id < po.size(); ++id) {
            if (bound_only && po[id].pe < po[id].ke) continue;
            double r = 0.0;
            for (int k = 0; k < 3; ++k) {
                double dr = 0.0;
                for (int l = 0; l < 3; ++l) dr += orth[ndim * l + k] * po[id].pos[l];
                r += dr * dr / eig[k];
            }
            if (r <= 0.01 || r > 1) continue;
            double tw = 1.0 / r;
            weight += tw;
            for (int k = 0; k < 3; ++k) {
                double dr = po[id].pos[k];
                mass[k * ndim + k] += dr * dr * tw;
                for (int l = 0; l < k; ++l) {
                    double dr2 = po[id].pos[l];
                    mass[k * ndim + l] += dr * dr2 * tw;
                    mass[l * ndim + k] = mass[k * ndim + l];
                }
            }
        }
        if (!weight) return;
        for (int k = 0; k < ndim * ndim; ++k) mass[k] /= weight;
        jacbi_cor(mass, ndim, orth, eig, 1e-9, 50);
        int a = 0, b = 1, c = 2;
        if (!eig[0] || !eig[1] || !eig[2]) return;
        if (eig[1] > eig[0]) { b = 0; a = 1; }
        if (eig[2] > eig[b]) { c = b; b = 2; }
        if (eig[b] > eig[a]) { int t = a; a = b; b = t; }
        double bta = std::sqrt(eig[b] / eig[a]);
        double cta = std::sqrt(eig[c] / eig[a]);
        if (std::fabs(hbta - bta) < 0.01 * bta) return;
        if (std::fabs(hcta - cta) < 0.01 * cta) return;
        hbta = bta > 0 ? std::sqrt(eig[b] / eig[a]) : 0.0;
        hcta = cta > 0 ? std::sqrt(eig[c] / eig[a]) : 0.0;
        double r = std::sqrt(eig[a]);
        for (int k = 0; k < 3; ++k) {
            out->a_axis[k] = orth[k * ndim + a];
            out->b_axis[k] = orth[k * ndim + b];
            out->c_axis[k] = orth[k * ndim + c];
            out->alen = radius;
            out->blen = hbta * radius;
            out->clen = hcta * radius;
            eig[k] = eig[k] * std::pow(radius, 2) / std::pow(r, 2);
        }
    }
}

static double calc_beta(const std::vector<potential> &po, double rvir, double redshift, double omega0,
                        int bound_only) {
    double hubble = 100.0 * hubble_scaling_impl(redshift, omega0);
    double num = 0.0, vr_mean = 0.0, vt_mean = 0.0, vp_mean = 0.0;
    for (size_t id = 0; id < po.size(); ++id) {
        if (bound_only && po[id].ke > po[id].pe) continue;
        double dx = po[id].pos[0], dy = po[id].pos[1], dz = po[id].pos[2];
        double posxy = std::sqrt(dx * dx + dy * dy);
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r > rvir || r == 0.0 || posxy == 0.0) continue;
        double dvx = po[id].pos[3] + hubble * dx;
        double dvy = po[id].pos[4] + hubble * dy;
        double dvz = po[id].pos[5] + hubble * dz;
        vr_mean += (dx * dvx + dy * dvy + dz * dvz) / r;
        vt_mean += (dvx * dz * dx + dvy * dz * dy - dvz * posxy * posxy) / (r * posxy);
        vp_mean += (-dvx * dy + dvy * dx) / posxy;
        num++;
    }
    if (num == 0.0) return 0.0;
    vr_mean /= num;
    vt_mean /= num;
    vp_mean /= num;
    double dvr = 0.0, dvt = 0.0, dvp = 0.0;
    for (size_t id = 0; id < po.size(); ++id) {
        if (bound_only && po[id].ke > po[id].pe) continue;
        double dx = po[id].pos[0], dy = po[id].pos[1], dz = po[id].pos[2];
        double posxy = std::sqrt(dx * dx + dy * dy);
        double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r > rvir || r == 0.0 || posxy == 0.0) continue;
        double dvx = po[id].pos[3] + hubble * dx;
        double dvy = po[id].pos[4] + hubble * dy;
        double dvz = po[id].pos[5] + hubble * dz;
        double vr = (dx * dvx + dy * dvy + dz * dvz) / r;
        double vt = (dvx * dz * dx + dvy * dz * dy - dvz * posxy * posxy) / (r * posxy);
        double vp = (-dvx * dy + dvy * dx) / posxy;
        dvr += vr * vr;
        dvt += vt * vt;
        dvp += vp * vp;
    }
    dvr = dvr / num - vr_mean * vr_mean;
    dvt = dvt / num - vt_mean * vt_mean;
    dvp = dvp / num - vp_mean * vp_mean;
    return 1.0 - (dvt + dvp) / dvr / 2.0;
}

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
    int bound_only,
    float *out_n,
    float *out_spin,
    float *out_vel,
    char *out_text,
    int text_cap,
    HaloSpinResult *meta) {

    if (!pos || !vel || !out_n || !out_spin || !out_vel || !meta || nbins <= 0 || n < 0) return 1;
    Prepared prepared;
    int built = build_particles(
        pos, vel, n,
        hx, hy, hz, hvx, hvy, hvz,
        mvir_1e10, redshift, omega0, box,
        rmax_over_rvir, particle_mass,
        &prepared);
    if (built != 0) return built;
    if (bound_only) evaluate_energy(&prepared, redshift, omega0);
    const double rvir = prepared.rvir;
    std::vector<potential> &po = prepared.po;
    const int64_t nsel = static_cast<int64_t>(po.size());
    const float rmin = 0.0f;
    const float n_logint = static_cast<float>(nbins) / (rmax_over_rvir - rmin);

    std::vector<float> npro(static_cast<size_t>(2 * nbins), 0.0f);
    std::vector<float> spin(static_cast<size_t>(2 * nbins * 3), 0.0f);
    std::vector<float> velpro(static_cast<size_t>(2 * nbins * 3), 0.0f);
    int64_t n_bound = 0, n_unbound = 0;
    for (int64_t s = 0; s < nsel; ++s) {
        int bid = (bound_only && !(po[s].pe > po[s].ke)) ? 1 : 0;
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
    std::fprintf(stderr, "haloprop: spin rvir=%.8f Nsel=%lld Nbound=%lld Nunbound=%lld\n",
                 rvir, static_cast<long long>(nsel), static_cast<long long>(n_bound),
                 static_cast<long long>(n_unbound));
    return 0;
}

int haloprop_shape(
    const float *pos,
    const float *vel,
    int64_t n,
    double hx, double hy, double hz,
    double hvx, double hvy, double hvz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float rmax_over_rvir,
    float particle_mass,
    double shape_radius_over_rvir,
    int shape_iterations,
    int bound_only,
    HaloScalars *scalars,
    HaloSpinResult *meta) {
    if (!pos || !scalars || !meta || (bound_only && !vel)) return 1;
    Prepared prepared;
    int built = build_particles(
        pos, vel, n,
        hx, hy, hz, hvx, hvy, hvz,
        mvir_1e10, redshift, omega0, box,
        rmax_over_rvir, particle_mass,
        &prepared);
    if (built != 0) return built;
    if (bound_only) evaluate_energy(&prepared, redshift, omega0);
    scalars->cvmax = 0.0;
    scalars->beta = 0.0;
    scalars->alen = 0.0;
    scalars->blen = 0.0;
    scalars->clen = 0.0;
    for (int k = 0; k < 3; ++k) {
        scalars->a_axis[k] = 0.0;
        scalars->b_axis[k] = 0.0;
        scalars->c_axis[k] = 0.0;
    }
    calc_shape(prepared.po, prepared.rvir, shape_radius_over_rvir, shape_iterations, bound_only, scalars);
    write_meta(meta, prepared.rvir, redshift, omega0, 0, static_cast<int64_t>(prepared.po.size()), 0, 0);
    std::fprintf(stderr, "haloprop: shape rvir=%.8f alen=%.6f blen=%.6f clen=%.6f\n",
                 prepared.rvir, scalars->alen, scalars->blen, scalars->clen);
    return 0;
}

int haloprop_beta(
    const float *pos,
    const float *vel,
    int64_t n,
    double hx, double hy, double hz,
    double hvx, double hvy, double hvz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float rmax_over_rvir,
    float particle_mass,
    int bound_only,
    double *beta,
    HaloSpinResult *meta) {
    if (!pos || !vel || !beta || !meta) return 1;
    Prepared prepared;
    int built = build_particles(
        pos, vel, n,
        hx, hy, hz, hvx, hvy, hvz,
        mvir_1e10, redshift, omega0, box,
        rmax_over_rvir, particle_mass,
        &prepared);
    if (built != 0) return built;
    if (bound_only) evaluate_energy(&prepared, redshift, omega0);
    *beta = calc_beta(prepared.po, prepared.rvir, redshift, omega0, bound_only);
    write_meta(meta, prepared.rvir, redshift, omega0, 0, static_cast<int64_t>(prepared.po.size()), 0, 0);
    std::fprintf(stderr, "haloprop: beta rvir=%.8f beta=%.6f\n", prepared.rvir, *beta);
    return 0;
}

int haloprop_unbound(
    const float *pos,
    const float *vel,
    int64_t n,
    double hx, double hy, double hz,
    double hvx, double hvy, double hvz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float rmax_over_rvir,
    float particle_mass,
    HaloSpinResult *meta) {
    if (!pos || !vel || !meta) return 1;
    Prepared prepared;
    int built = build_particles(
        pos, vel, n,
        hx, hy, hz, hvx, hvy, hvz,
        mvir_1e10, redshift, omega0, box,
        rmax_over_rvir, particle_mass,
        &prepared);
    if (built != 0) return built;
    evaluate_energy(&prepared, redshift, omega0);
    int64_t n_bound = 0, n_unbound = 0;
    for (size_t s = 0; s < prepared.po.size(); ++s) {
        if (prepared.po[s].pe > prepared.po[s].ke) n_bound++;
        else n_unbound++;
    }
    write_meta(meta, prepared.rvir, redshift, omega0, 0, static_cast<int64_t>(prepared.po.size()), n_bound, n_unbound);
    std::fprintf(stderr, "haloprop: unbound rvir=%.8f Nbound=%lld Nunbound=%lld\n",
                 prepared.rvir, static_cast<long long>(n_bound), static_cast<long long>(n_unbound));
    return 0;
}

int haloprop_concentration(
    const float *pos,
    int64_t n,
    double hx, double hy, double hz,
    double mvir_1e10,
    double redshift,
    double omega0,
    double box,
    float particle_mass,
    double *cvmax,
    HaloSpinResult *meta) {
    if (!pos || !cvmax || !meta || n < 0) return 1;
    Prepared prepared;
    int built = build_particles(
        pos, nullptr, n,
        hx, hy, hz, 0.0, 0.0, 0.0,
        mvir_1e10, redshift, omega0, box,
        1.0f, particle_mass,
        &prepared);
    if (built != 0) return built;
    *cvmax = calc_cvmax(prepared.po, mvir_1e10, prepared.rvir);
    write_meta(meta, prepared.rvir, redshift, omega0, 0, static_cast<int64_t>(prepared.po.size()), 0, 0);
    std::fprintf(stderr, "haloprop: concentration rvir=%.8f cvmax=%.6f\n", prepared.rvir, *cvmax);
    return 0;
}

int haloprop_environment(
    const float *pos,
    int64_t n,
    double hx, double hy, double hz,
    double box,
    double rmin,
    double rmax,
    int nbins,
    double n_particles_in_box,
    double *out_count,
    double *out_delta) {
    if (!pos || !out_count || !out_delta || nbins <= 0 || rmin <= 0.0 || rmax <= rmin || n < 0) return 1;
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
        double dx = period_box_dd(px, hx_f, box_f);
        double dy = period_box_dd(py, hy_f, box_f);
        double dz = period_box_dd(pz, hz_f, box_f);
        double r = std::sqrt(std::pow(dx, 2) + std::pow(dy, 2) + std::pow(dz, 2));
        float rf = static_cast<float>(r);
        if (rf < rmin_f || rf >= rmax_f) continue;
        int bin = static_cast<int>(n_logint * std::log10(rf / rmin_f));
        if (bin < 0 || bin >= nbins) continue;
        count[static_cast<size_t>(bin)] += 1.0;
    }
    const double nbar = (n_particles_in_box > 0.0 && box > 0.0)
                            ? n_particles_in_box / (box * box * box)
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
