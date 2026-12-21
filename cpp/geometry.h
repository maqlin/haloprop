#pragma once

#include <cmath>

inline float period_box_dd(float d1, float d2, float box) {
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

inline void refine_position(float &x, float box) {
    while (x < 0.0f) x += box;
    while (x >= box) x -= box;
}
