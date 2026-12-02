"""Fused CUDA kernels (via CuPy NVRTC) for the 3-part Wiggle pair benchmark.

V3 architecture:
- Separates non-Jacobi pairs (93% of catalogue) into a fully inlined zero-ABI-call
  kernel (eval_act_fast) with Adam moments kept out of the 256-row inner register
  loop, fast __syncthreads_or block early-exit, early bad_proj break, and exact
  |logit|>37 sigmoid short-circuit.
- Runs Jacobi sn pairs (7% of catalogue) through the matching register-optimized
  Jacobi kernel using the 1-sincos Chebyshev rotation recurrence.
- Single-pass fused held-out evaluation (dense & query-aligned LTR ranking) and
  fused standalone Jacobi sn torch.autograd.Function.

Matches activation_zoo_single_neuron.BatchedPairFit and
_evaluate_logits_minibatched across all 58 primitive activations, all 4 rounds,
and both float32 and float64 precisions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
_DEFAULT_CACHE = HERE / "data" / "controlled-sweep" / ".cupy_cache"
if not os.environ.get("CUPY_CACHE_DIR"):
    _DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = str(_DEFAULT_CACHE)

import cupy as cp  # noqa: E402

import activation_zoo_single_neuron as engine  # noqa: E402

ACTIVATION_NAME_TO_ID: dict[str, int] = {
    spec.name: idx for idx, spec in enumerate(engine._ACTIVATION_SPECS)
}
_JACOBI_IDS = frozenset((20, 21, 22, 23))

_CUDA_COMMON_HEADER = r"""
#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif
#ifndef M_2_SQRTPI
#define M_2_SQRTPI 1.12837916709551257389615890312154517
#endif

__constant__ double c_jacobi_coeff_f64[4][16];
__constant__ double c_jacobi_scale_f64[4];
__constant__ float  c_jacobi_coeff_f32[4][16];
__constant__ float  c_jacobi_scale_f32[4];

template <typename T> __device__ __forceinline__ T fabs_t(T x);
template <> __device__ __forceinline__ float  fabs_t<float>(float x)   { return fabsf(x); }
template <> __device__ __forceinline__ double fabs_t<double>(double x) { return fabs(x); }

template <typename T> __device__ __forceinline__ T sqrt_t(T x);
template <> __device__ __forceinline__ float  sqrt_t<float>(float x)   { return sqrtf(x); }
template <> __device__ __forceinline__ double sqrt_t<double>(double x) { return sqrt(x); }

template <typename T> __device__ __forceinline__ T hypot_t(T a, T b);
template <> __device__ __forceinline__ float  hypot_t<float>(float a, float b)   { return hypotf(a, b); }
template <> __device__ __forceinline__ double hypot_t<double>(double a, double b) { return hypot(a, b); }

template <typename T> __device__ __forceinline__ T exp_t(T x);
template <> __device__ __forceinline__ float  exp_t<float>(float x)   { return expf(x); }
template <> __device__ __forceinline__ double exp_t<double>(double x) { return exp(x); }

template <typename T> __device__ __forceinline__ T expm1_t(T x);
template <> __device__ __forceinline__ float  expm1_t<float>(float x)   { return expm1f(x); }
template <> __device__ __forceinline__ double expm1_t<double>(double x) { return expm1(x); }

template <typename T> __device__ __forceinline__ T log_t(T x);
template <> __device__ __forceinline__ float  log_t<float>(float x)   { return logf(x); }
template <> __device__ __forceinline__ double log_t<double>(double x) { return log(x); }

template <typename T> __device__ __forceinline__ T log1p_t(T x);
template <> __device__ __forceinline__ float  log1p_t<float>(float x)   { return log1pf(x); }
template <> __device__ __forceinline__ double log1p_t<double>(double x) { return log1p(x); }

template <typename T> __device__ __forceinline__ T sin_t(T x);
template <> __device__ __forceinline__ float  sin_t<float>(float x)   { return sinf(x); }
template <> __device__ __forceinline__ double sin_t<double>(double x) { return sin(x); }

template <typename T> __device__ __forceinline__ T cos_t(T x);
template <> __device__ __forceinline__ float  cos_t<float>(float x)   { return cosf(x); }
template <> __device__ __forceinline__ double cos_t<double>(double x) { return cos(x); }

template <typename T> __device__ __forceinline__ void sincos_t(T x, T* s, T* c);
template <> __device__ __forceinline__ void sincos_t<float>(float x, float* s, float* c)   { sincosf(x, s, c); }
template <> __device__ __forceinline__ void sincos_t<double>(double x, double* s, double* c) { sincos(x, s, c); }

template <typename T> __device__ __forceinline__ T tan_t(T x);
template <> __device__ __forceinline__ float  tan_t<float>(float x)   { return tanf(x); }
template <> __device__ __forceinline__ double tan_t<double>(double x) { return tan(x); }

template <typename T> __device__ __forceinline__ T atan_t(T x);
template <> __device__ __forceinline__ float  atan_t<float>(float x)   { return atanf(x); }
template <> __device__ __forceinline__ double atan_t<double>(double x) { return atan(x); }

template <typename T> __device__ __forceinline__ T asin_t(T x);
template <> __device__ __forceinline__ float  asin_t<float>(float x)   { return asinf(x); }
template <> __device__ __forceinline__ double asin_t<double>(double x) { return asin(x); }

template <typename T> __device__ __forceinline__ T acos_t(T x);
template <> __device__ __forceinline__ float  acos_t<float>(float x)   { return acosf(x); }
template <> __device__ __forceinline__ double acos_t<double>(double x) { return acos(x); }

template <typename T> __device__ __forceinline__ T sinh_t(T x);
template <> __device__ __forceinline__ float  sinh_t<float>(float x)   { return sinhf(x); }
template <> __device__ __forceinline__ double sinh_t<double>(double x) { return sinh(x); }

template <typename T> __device__ __forceinline__ T cosh_t(T x);
template <> __device__ __forceinline__ float  cosh_t<float>(float x)   { return coshf(x); }
template <> __device__ __forceinline__ double cosh_t<double>(double x) { return cosh(x); }

template <typename T> __device__ __forceinline__ T tanh_t(T x);
template <> __device__ __forceinline__ float  tanh_t<float>(float x)   { return tanhf(x); }
template <> __device__ __forceinline__ double tanh_t<double>(double x) { return tanh(x); }

template <typename T> __device__ __forceinline__ T asinh_t(T x);
template <> __device__ __forceinline__ float  asinh_t<float>(float x)   { return asinhf(x); }
template <> __device__ __forceinline__ double asinh_t<double>(double x) { return asinh(x); }

template <typename T> __device__ __forceinline__ T acosh_t(T x);
template <> __device__ __forceinline__ float  acosh_t<float>(float x)   { return acoshf(x); }
template <> __device__ __forceinline__ double acosh_t<double>(double x) { return acosh(x); }

template <typename T> __device__ __forceinline__ T atanh_t(T x);
template <> __device__ __forceinline__ float  atanh_t<float>(float x)   { return atanhf(x); }
template <> __device__ __forceinline__ double atanh_t<double>(double x) { return atanh(x); }

template <typename T> __device__ __forceinline__ T erf_t(T x);
template <> __device__ __forceinline__ float  erf_t<float>(float x)   { return erff(x); }
template <> __device__ __forceinline__ double erf_t<double>(double x) { return erf(x); }

template <typename T> __device__ __forceinline__ T floor_t(T x);
template <> __device__ __forceinline__ float  floor_t<float>(float x)   { return floorf(x); }
template <> __device__ __forceinline__ double floor_t<double>(double x) { return floor(x); }

template <typename T> __device__ __forceinline__ bool isfinite_t(T x);
template <> __device__ __forceinline__ bool isfinite_t<float>(float x)   { return isfinite(x); }
template <> __device__ __forceinline__ bool isfinite_t<double>(double x) { return isfinite(x); }

template <typename T> __device__ __forceinline__ T sign_zero(T x) {
    return (x > (T)0) ? (T)1 : ((x < (T)0) ? (T)-1 : (T)0);
}

template <typename T> __device__ __forceinline__ T sigmoid_t(T x) {
    T ax = fabs_t(x);
    if (ax > (T)37.0) return (x >= (T)0) ? (T)1 : (T)0;
    T e = exp_t(-ax);
    T inv = (T)1 / ((T)1 + e);
    return (x >= (T)0) ? inv : (e * inv);
}

template <typename T> __device__ __forceinline__ double eps_for_tan();
template <> __device__ __forceinline__ double eps_for_tan<float>()  { return 1.1920928955078125e-07; }
template <> __device__ __forceinline__ double eps_for_tan<double>() { return 2.2204460492503131e-16; }

template <typename T> __device__ __forceinline__ T jacobi_coeff(int variant, int n);
template <> __device__ __forceinline__ float  jacobi_coeff<float>(int v, int n)  { return c_jacobi_coeff_f32[v][n]; }
template <> __device__ __forceinline__ double jacobi_coeff<double>(int v, int n) { return c_jacobi_coeff_f64[v][n]; }

template <typename T> __device__ __forceinline__ T jacobi_scale(int variant);
template <> __device__ __forceinline__ float  jacobi_scale<float>(int v)  { return c_jacobi_scale_f32[v]; }
template <> __device__ __forceinline__ double jacobi_scale<double>(int v) { return c_jacobi_scale_f64[v]; }

template <typename T, bool NEED_DERIV>
__device__ __noinline__ void eval_jacobi(int variant, T x, T& val, T& deriv) {
    T scale = jacobi_scale<T>(variant);
    T s = x * scale;
    T s1, c1;
    sincos_t(s, &s1, &c1);
    T s2 = (T)2 * s1 * c1;
    T c2 = c1 * c1 - s1 * s1;
    T sk = s1;
    T ck = c1;
    T sum = (T)0;
    T dsum = (T)0;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        T cn = jacobi_coeff<T>(variant, n);
        sum += cn * sk;
        if (NEED_DERIV) {
            dsum += cn * (T)(2 * n + 1) * ck;
        }
        T sn_next = sk * c2 + ck * s2;
        T cn_next = ck * c2 - sk * s2;
        sk = sn_next;
        ck = cn_next;
    }
    val = sum;
    if (NEED_DERIV) {
        deriv = dsum * scale;
    }
}

template <typename T, bool NEED_DERIV, bool ALLOW_JACOBI>
__device__ __forceinline__ void eval_act_impl(int act_id, T x, T& val, T& deriv, bool& dom_ok) {
    dom_ok = isfinite_t(x);
    val = (T)0;
    deriv = (T)0;
    switch (act_id) {
        case 0: { val = x; if (NEED_DERIV) deriv = (T)1; break; }
        case 1: { val = x * x; if (NEED_DERIV) deriv = (T)2 * x; break; }
        case 2: { T x2 = x * x; val = x2 * x; if (NEED_DERIV) deriv = (T)3 * x2; break; }
        case 3: { val = fabs_t(x); if (NEED_DERIV) deriv = sign_zero(x); break; }
        case 4: { T h = hypot_t(x, (T)1); val = h - (T)1; if (NEED_DERIV) deriv = x / h; break; }
        case 5: { dom_ok = dom_ok && (x != (T)0); T r = (T)1 / x; val = r; if (NEED_DERIV) deriv = -(r * r); break; }
        case 6: { dom_ok = dom_ok && (x >= (T)0); T r = sqrt_t(x); val = r; if (NEED_DERIV) deriv = (T)0.5 / r; break; }
        case 7: { T ax = fabs_t(x); T lp = log1p_t(ax); val = (x >= (T)0) ? lp : -lp; if (NEED_DERIV) deriv = (T)1 / ((T)1 + ax); break; }
        case 8: { val = (T)1; if (NEED_DERIV) deriv = (T)0; break; }
        case 9: { if (NEED_DERIV) { sincos_t(x, &val, &deriv); } else { val = sin_t(x); } break; }
        case 10: { if (NEED_DERIV) { T s; sincos_t(x, &s, &val); deriv = -s; } else { val = cos_t(x); } break; }
        case 11: {
            double wx = (double)x;
            double pole_idx = rint((wx - 0.5 * M_PI) / M_PI);
            T pole = (T)(pole_idx * M_PI + 0.5 * M_PI);
            dom_ok = dom_ok && ((x != pole) || (fabs(wx) >= M_PI / eps_for_tan<T>()));
            val = tan_t(x);
            if (NEED_DERIV) { T c = cos_t(x); deriv = (T)1 / (c * c); }
            break;
        }
        case 12: { val = atan_t(x); if (NEED_DERIV) deriv = (T)1 / ((T)1 + x * x); break; }
        case 13: { dom_ok = dom_ok && (fabs_t(x) <= (T)1); val = asin_t(x); if (NEED_DERIV) deriv = (T)1 / sqrt_t((T)1 - x * x); break; }
        case 14: { dom_ok = dom_ok && (fabs_t(x) <= (T)1); val = acos_t(x); if (NEED_DERIV) deriv = (T)-1 / sqrt_t((T)1 - x * x); break; }
        case 15: {
            T ax = fabs_t(x);
            if (ax < (T)1e-4) {
                T x2 = x * x;
                val = (T)1 - x2 * ((T)(1.0 / 6.0) - x2 * (T)(1.0 / 120.0));
                if (NEED_DERIV) deriv = x * ((T)(-1.0 / 3.0) + x2 * (T)(1.0 / 30.0));
            } else {
                if (NEED_DERIV) { T s, c; sincos_t(x, &s, &c); val = s / x; deriv = (c - val) / x; }
                else { val = sin_t(x) / x; }
            }
            break;
        }
        case 16: {
            T x2 = x * x;
            if (NEED_DERIV) { T c; sincos_t(x2, &val, &c); deriv = (T)2 * x * c; }
            else { val = sin_t(x2); }
            break;
        }
        case 17: {
            T t = x / (T)(2.0 * M_PI) + (T)0.25;
            T f = t - floor_t(t);
            T d = f - (T)0.5;
            val = (T)1 - (T)4 * fabs_t(d);
            if (NEED_DERIV) deriv = (T)(-2.0 / M_PI) * sign_zero(d);
            break;
        }
        case 18: {
            T t = x / (T)(2.0 * M_PI) + (T)0.5;
            T f = t - floor_t(t);
            val = (T)2 * f - (T)1;
            if (NEED_DERIV) deriv = (T)(1.0 / M_PI);
            break;
        }
        case 19: {
            T th = tanh_t(x);
            if (NEED_DERIV) { T s, c; sincos_t(x, &s, &c); val = s * th; deriv = c * th + s * ((T)1 - th * th); }
            else { val = sin_t(x) * th; }
            break;
        }
        case 20:
        case 21:
        case 22:
        case 23: {
            if constexpr (ALLOW_JACOBI) {
                eval_jacobi<T, NEED_DERIV>(act_id - 20, x, val, deriv);
            }
            break;
        }
        case 24: { val = sinh_t(x); if (NEED_DERIV) deriv = cosh_t(x); break; }
        case 25: { val = cosh_t(x); if (NEED_DERIV) deriv = sinh_t(x); break; }
        case 26: { val = tanh_t(x); if (NEED_DERIV) deriv = (T)1 - val * val; break; }
        case 27: { T s = sinh_t(x); T c = cosh_t(x); val = s * c; if (NEED_DERIV) deriv = c * c + s * s; break; }
        case 28: { T s = sinh_t(x); val = s * s; if (NEED_DERIV) deriv = (T)2 * s * cosh_t(x); break; }
        case 29: {
            T e = exp_t(-fabs_t(x));
            T e2 = e * e;
            T denom = (T)1 + e2;
            val = ((T)2 * e) / denom;
            if (NEED_DERIV) deriv = -val * sign_zero(x) * (((T)1 - e2) / denom);
            break;
        }
        case 30: {
            dom_ok = dom_ok && (x != (T)0);
            T ax = fabs_t(x);
            T e = exp_t(-ax);
            T d = -expm1_t((T)-2 * ax);
            val = ((T)2 * sign_zero(x) * e) / d;
            if (NEED_DERIV) deriv = ((T)-2 * e * ((T)1 + e * e)) / (d * d);
            break;
        }
        case 31: { dom_ok = dom_ok && (x != (T)0); T th = tanh_t(x); T inv = (T)1 / th; val = inv; if (NEED_DERIV) deriv = -((T)1 - th * th) * (inv * inv); break; }
        case 32: {
            T th = tanh_t(x);
            T ath = fabs_t(th);
            if (ath >= (T)1e-3) { T inv = (T)1 / th; val = inv; if (NEED_DERIV) deriv = -((T)1 - th * th) * (inv * inv); }
            else { val = (th < (T)0) ? (T)-1000.0 : (T)1000.0; if (NEED_DERIV) deriv = (T)0; }
            break;
        }
        case 33: { val = asinh_t(x); if (NEED_DERIV) deriv = (T)1 / hypot_t(x, (T)1); break; }
        case 34: { dom_ok = dom_ok && (x >= (T)1); val = acosh_t(x); if (NEED_DERIV) deriv = (T)1 / sqrt_t((x - (T)1) * (x + (T)1)); break; }
        case 35: { dom_ok = dom_ok && (fabs_t(x) < (T)1); val = atanh_t(x); if (NEED_DERIV) deriv = (T)1 / ((T)1 - x * x); break; }
        case 36: { val = sigmoid_t(x); if (NEED_DERIV) deriv = val * ((T)1 - val); break; }
        case 37: {
            T u = (T)0.2 * x + (T)0.5;
            if (u < (T)0) { val = (T)0; if (NEED_DERIV) deriv = (T)0; }
            else if (u > (T)1) { val = (T)1; if (NEED_DERIV) deriv = (T)0; }
            else { val = u; if (NEED_DERIV) deriv = (T)0.2; }
            break;
        }
        case 38: {
            if (x <= (T)-3) { val = (T)0; if (NEED_DERIV) deriv = (T)0; }
            else if (x >= (T)3) { val = (T)1; if (NEED_DERIV) deriv = (T)0; }
            else { val = x * (T)(1.0 / 6.0) + (T)0.5; if (NEED_DERIV) deriv = (T)(1.0 / 6.0); }
            break;
        }
        case 39: {
            if (x <= (T)-1) { val = (T)-1; if (NEED_DERIV) deriv = (T)0; }
            else if (x >= (T)1) { val = (T)1; if (NEED_DERIV) deriv = (T)0; }
            else { val = x; if (NEED_DERIV) deriv = (T)1; }
            break;
        }
        case 40: { T d = (T)1 + fabs_t(x); val = x / d; if (NEED_DERIV) deriv = (T)1 / (d * d); break; }
        case 41: { val = erf_t(x); if (NEED_DERIV) deriv = (T)M_2_SQRTPI * exp_t(-(x * x)); break; }
        case 42: { dom_ok = dom_ok && (x > (T)0) && (x < (T)1); val = log_t(x / ((T)1 - x)); if (NEED_DERIV) deriv = (T)1 / (x * ((T)1 - x)); break; }
        case 43: { val = (x >= (T)0) ? (T)1 : (T)0; if (NEED_DERIV) deriv = (T)0; break; }
        case 44: { val = sign_zero(x); if (NEED_DERIV) deriv = (T)0; break; }
        case 45: { T mx = (x > (T)0) ? x : (T)0; val = mx + log1p_t(exp_t(-fabs_t(x))); if (NEED_DERIV) deriv = sigmoid_t(x); break; }
        case 46: { val = exp_t(x); if (NEED_DERIV) deriv = val; break; }
        case 47: { val = expm1_t(x); if (NEED_DERIV) deriv = exp_t(x); break; }
        case 48: { dom_ok = dom_ok && (x > (T)0); val = log_t(x); if (NEED_DERIV) deriv = (T)1 / x; break; }
        case 49: { dom_ok = dom_ok && (x > (T)-1); val = log1p_t(x); if (NEED_DERIV) deriv = (T)1 / ((T)1 + x); break; }
        case 50: { dom_ok = dom_ok && (x < (T)2); T d = (T)2 - x; val = -log_t(d); if (NEED_DERIV) deriv = (T)1 / d; break; }
        case 51: { val = exp_t(-(x * x)); if (NEED_DERIV) deriv = (T)-2 * x * val; break; }
        case 52: { val = exp_t(-fabs_t(x)); if (NEED_DERIV) deriv = -sign_zero(x) * val; break; }
        case 53: { T inv = (T)1 / ((T)1 + x * x); val = inv; if (NEED_DERIV) deriv = (T)-2 * x * inv * inv; break; }
        case 54: {
            T cx = (x < (T)-100) ? (T)-100 : ((x > (T)100) ? (T)100 : x);
            T s = cx * cx;
            T e = exp_t((T)-0.5 * s);
            val = ((T)1 - s) * e;
            if (NEED_DERIV) deriv = (x >= (T)-100 && x <= (T)100) ? (cx * (s - (T)3) * e) : (T)0;
            break;
        }
        case 55: {
            T e = exp_t(-(x * x));
            if (NEED_DERIV) { T s, c; sincos_t(x, &s, &c); val = e * c; deriv = -e * ((T)2 * x * c + s); }
            else { val = e * cos_t(x); }
            break;
        }
        case 56: {
            T u = (T)1 - fabs_t(x);
            if (u > (T)0) { val = u; if (NEED_DERIV) deriv = -sign_zero(x); }
            else { val = (T)0; if (NEED_DERIV) deriv = (T)0; }
            break;
        }
        case 57: {
            T ax = fabs_t(x);
            if (ax < (T)1) { T inv = (T)1 / ((T)1 - x * x); val = exp_t((T)1 - inv); if (NEED_DERIV) deriv = (T)-2 * x * inv * inv * val; }
            else { val = (T)0; if (NEED_DERIV) deriv = (T)0; }
            break;
        }
    }
}

template <typename T>
__device__ __forceinline__ void adam_scalar_step(
    T& param, T gk, T* m1_ptr, T* m2_ptr, T ss, T corr
) {
    T m1 = (T)0.9 * (*m1_ptr) + (T)0.1 * gk;
    T m2 = (T)0.999 * (*m2_ptr) + (T)0.001 * gk * gk;
    *m1_ptr = m1;
    *m2_ptr = m2;
    param = param + (ss * m1) / (sqrt_t(m2) / corr + (T)1e-8);
}

template <typename T, int D, int B_STATIC, bool ALLOW_JACOBI>
__device__ void train_pairs_v3_impl(
    const int* __restrict__ pair_indices, // indirection into [M_full] arrays
    const int* __restrict__ act1_ids,
    const int* __restrict__ act2_ids,
    const T* __restrict__ batch_x_all,
    const T* __restrict__ batch_y_all,
    const T* __restrict__ adam_step_sizes,
    const T* __restrict__ adam_corrections,
    T* __restrict__ params,
    T* __restrict__ exp_avg,
    T* __restrict__ exp_avg_sq,
    signed char* __restrict__ status,
    int* __restrict__ completed,
    int M_sub, int S, int step_start, int step_end, int B, int static_batch
) {
    const int P = D + 4;
    const int sub_idx = blockIdx.y;
    const int seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool in_bounds = (sub_idx < M_sub) && (seed_idx < S);

    const int pair_idx = in_bounds ? pair_indices[sub_idx] : 0;
    const int act1 = in_bounds ? act1_ids[pair_idx] : 0;
    const int act2 = in_bounds ? act2_ids[pair_idx] : 0;

    const long long fit_idx = (long long)pair_idx * S + seed_idx;
    const long long base = fit_idx * P;
    T w0 = 0, w1 = 0, w2 = 0, w3 = 0, c_val = 0, omega = 0, phi = 0, b_val = 0;
    signed char st = 0;
    int comp = 0;
    bool active = false;

    if (in_bounds) {
        st = status[fit_idx];
        comp = completed[fit_idx];
        active = (st == 0);
        w0 = params[base + 0];
        w1 = params[base + 1];
        if constexpr (D == 4) {
            w2 = params[base + 2];
            w3 = params[base + 3];
        }
        c_val = params[base + D];
        omega = params[base + D + 1];
        phi   = params[base + D + 2];
        b_val = params[base + D + 3];
    }

    __shared__ T sx[B_STATIC * D];
    __shared__ T sy[B_STATIC];

    if (static_batch) {
        for (int i = threadIdx.x; i < B; i += blockDim.x) {
            #pragma unroll
            for (int d = 0; d < D; ++d) sx[i * D + d] = batch_x_all[i * D + d];
            sy[i] = batch_y_all[i];
        }
        __syncthreads();
    }

    const T inv_B = (T)1 / (T)B;

    for (int step = step_start; step < step_end; ++step) {
        if (!static_batch) {
            if ((step & 7) == 0) {
                if (!__syncthreads_or(active ? 1 : 0)) break;
            }
            const long long row_off = (long long)step * B;
            for (int i = threadIdx.x; i < B; i += blockDim.x) {
                #pragma unroll
                for (int d = 0; d < D; ++d) sx[i * D + d] = batch_x_all[(row_off + i) * D + d];
                sy[i] = batch_y_all[row_off + i];
            }
            __syncthreads();
        }

        if (active) {
            T g0 = 0, g1 = 0, g2 = 0, g3 = 0, gc = 0, gom = 0, gph = 0, gb = 0;
            T loss_acc = 0;
            bool bad_proj = false, bad_dom1 = false, bad_dom2 = false;
            bool bad_nf1 = false, bad_nf2 = false, bad_loss = false;

            for (int i = 0; i < B; ++i) {
                T x0 = sx[i * D + 0];
                T x1 = sx[i * D + 1];
                T z = w0 * x0 + w1 * x1 + c_val;
                T x2 = 0, x3 = 0;
                if constexpr (D == 4) {
                    x2 = sx[i * D + 2];
                    x3 = sx[i * D + 3];
                    z += w2 * x2 + w3 * x3;
                }
                T u = omega * z + phi;
                if (!isfinite_t(z) || !isfinite_t(u)) {
                    bad_proj = true;
                    break;
                }
                T phase, dphase, gate, dgate;
                bool dom1, dom2;
                eval_act_impl<T, true, ALLOW_JACOBI>(act1, u, phase, dphase, dom1);
                eval_act_impl<T, true, ALLOW_JACOBI>(act2, z, gate, dgate, dom2);
                if (!dom1) bad_dom1 = true;
                if (!dom2) bad_dom2 = true;
                if (!isfinite_t(phase)) bad_nf1 = true;
                if (!isfinite_t(gate)) bad_nf2 = true;

                T logit = (T)2 * (phase * gate + b_val);
                if (!isfinite_t(logit)) bad_loss = true;
                T y = sy[i];
                T max_l = (logit > (T)0) ? logit : (T)0;
                loss_acc += max_l - logit * y;

                T sig = sigmoid_t(logit);
                T ga = (T)2 * (sig - y);
                T d_u = (ga * gate) * dphase;
                T d_z = d_u * omega + (ga * phase) * dgate;

                g0 += d_z * x0;
                g1 += d_z * x1;
                if constexpr (D == 4) {
                    g2 += d_z * x2;
                    g3 += d_z * x3;
                }
                gc  += d_z;
                gom += d_u * z;
                gph += d_u;
                gb  += ga;
            }

            if (!isfinite_t(loss_acc * inv_B)) bad_loss = true;
            signed char code = 0;
            if (bad_proj)      code = 1;
            else if (bad_dom1) code = 2;
            else if (bad_dom2) code = 3;
            else if (bad_nf1)  code = 4;
            else if (bad_nf2)  code = 5;
            else if (bad_loss) code = 6;
            else {
                g0 *= inv_B; g1 *= inv_B; gc *= inv_B;
                gom *= inv_B; gph *= inv_B; gb *= inv_B;
                bool gok = isfinite_t(g0) && isfinite_t(g1) && isfinite_t(gc) &&
                           isfinite_t(gom) && isfinite_t(gph) && isfinite_t(gb);
                if constexpr (D == 4) {
                    g2 *= inv_B; g3 *= inv_B;
                    gok = gok && isfinite_t(g2) && isfinite_t(g3);
                }
                if (!gok) code = 7;
            }

            if (code != 0) {
                st = code;
                active = false;
            } else {
                const T ss = adam_step_sizes[comp];
                const T corr = adam_corrections[comp];
                comp += 1;
                adam_scalar_step(w0, g0, exp_avg + base + 0, exp_avg_sq + base + 0, ss, corr);
                adam_scalar_step(w1, g1, exp_avg + base + 1, exp_avg_sq + base + 1, ss, corr);
                if constexpr (D == 4) {
                    adam_scalar_step(w2, g2, exp_avg + base + 2, exp_avg_sq + base + 2, ss, corr);
                    adam_scalar_step(w3, g3, exp_avg + base + 3, exp_avg_sq + base + 3, ss, corr);
                }
                adam_scalar_step(c_val, gc,  exp_avg + base + D,     exp_avg_sq + base + D,     ss, corr);
                adam_scalar_step(omega, gom, exp_avg + base + D + 1, exp_avg_sq + base + D + 1, ss, corr);
                adam_scalar_step(phi,   gph, exp_avg + base + D + 2, exp_avg_sq + base + D + 2, ss, corr);
                adam_scalar_step(b_val, gb,  exp_avg + base + D + 3, exp_avg_sq + base + D + 3, ss, corr);
            }
        }
        if (!static_batch) __syncthreads();
    }

    if (in_bounds) {
        status[fit_idx] = st;
        completed[fit_idx] = comp;
        params[base + 0] = w0;
        params[base + 1] = w1;
        if constexpr (D == 4) {
            params[base + 2] = w2;
            params[base + 3] = w3;
        }
        params[base + D]     = c_val;
        params[base + D + 1] = omega;
        params[base + D + 2] = phi;
        params[base + D + 3] = b_val;
    }
}

template <typename T, int D>
__device__ void eval_pairs_dense_impl(
    const int* __restrict__ act1_ids,
    const int* __restrict__ act2_ids,
    const T* __restrict__ test_x,
    const T* __restrict__ test_y,
    const T* __restrict__ params,
    const signed char* __restrict__ train_status,
    signed char* __restrict__ eval_status,
    double* __restrict__ out_loss,
    double* __restrict__ out_acc,
    int M, int S, int N_test
) {
    const int P = D + 4;
    const int pair_idx = blockIdx.y;
    const int seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool in_bounds = (pair_idx < M) && (seed_idx < S);

    const long long fit_idx = (long long)pair_idx * S + seed_idx;
    const int act1 = in_bounds ? act1_ids[pair_idx] : 0;
    const int act2 = in_bounds ? act2_ids[pair_idx] : 0;
    signed char st = in_bounds ? train_status[fit_idx] : 1;
    T p[P];
    if (in_bounds && st == 0) {
        const long long base = fit_idx * P;
        #pragma unroll
        for (int k = 0; k < P; ++k) p[k] = params[base + k];
    }

    __shared__ T sx[256 * D];
    __shared__ T sy[256];

    double loss_sum = 0.0;
    double correct_sum = 0.0;

    for (int start = 0; start < N_test; start += 256) {
        int chunk = N_test - start;
        if (chunk > 256) chunk = 256;
        for (int i = threadIdx.x; i < chunk; i += blockDim.x) {
            #pragma unroll
            for (int d = 0; d < D; ++d) sx[i * D + d] = test_x[(start + i) * D + d];
            sy[i] = test_y[start + i];
        }
        __syncthreads();

        if (in_bounds && st == 0) {
            T batch_loss_acc = (T)0;
            double batch_hits = 0.0;
            bool bad_proj = false, bad_dom1 = false, bad_dom2 = false;
            bool bad_nf1 = false, bad_nf2 = false, bad_loss = false;

            const T c_val = p[D];
            const T omega = p[D + 1];
            const T phi   = p[D + 2];
            const T b_val = p[D + 3];

            for (int i = 0; i < chunk; ++i) {
                T z = c_val;
                #pragma unroll
                for (int d = 0; d < D; ++d) z += p[d] * sx[i * D + d];
                T u = omega * z + phi;
                if (!isfinite_t(z) || !isfinite_t(u)) bad_proj = true;
                T phase, dphase, gate, dgate;
                bool dom1, dom2;
                eval_act_impl<T, false, true>(act1, u, phase, dphase, dom1);
                eval_act_impl<T, false, true>(act2, z, gate, dgate, dom2);
                if (!dom1) bad_dom1 = true;
                if (!dom2) bad_dom2 = true;
                if (!isfinite_t(phase)) bad_nf1 = true;
                if (!isfinite_t(gate)) bad_nf2 = true;

                T logit = (T)2 * (phase * gate + b_val);
                if (!isfinite_t(logit)) bad_loss = true;
                T y = sy[i];
                T max_l = (logit > (T)0) ? logit : (T)0;
                T bce = max_l - logit * y + log1p_t(exp_t(-fabs_t(logit)));
                batch_loss_acc += bce;
                if ((logit >= (T)0) == (y > (T)0.5)) batch_hits += 1.0;
            }
            T batch_mean_loss = batch_loss_acc / (T)chunk;
            if (!isfinite_t(batch_mean_loss)) bad_loss = true;

            signed char code = 0;
            if (bad_proj)      code = 1;
            else if (bad_dom1) code = 2;
            else if (bad_dom2) code = 3;
            else if (bad_nf1)  code = 4;
            else if (bad_nf2)  code = 5;
            else if (bad_loss) code = 6;

            if (code != 0) {
                st = code;
            } else {
                loss_sum += (double)batch_mean_loss * (double)chunk;
                correct_sum += batch_hits;
            }
        }
        __syncthreads();
    }

    if (in_bounds) {
        eval_status[fit_idx] = st;
        if (st == 0) {
            out_loss[fit_idx] = loss_sum / (double)(N_test > 0 ? N_test : 1);
            out_acc[fit_idx]  = correct_sum / (double)(N_test > 0 ? N_test : 1);
        } else {
            out_loss[fit_idx] = nan("");
            out_acc[fit_idx]  = nan("");
        }
    }
}

template <typename T>
__device__ void eval_pairs_ltr_impl(
    const int* __restrict__ act1_ids,
    const int* __restrict__ act2_ids,
    const T* __restrict__ test_x,
    const T* __restrict__ test_y,
    const int* __restrict__ q_starts,
    const int* __restrict__ q_ends,
    const int* __restrict__ q_pos,
    const T* __restrict__ params,
    const signed char* __restrict__ train_status,
    signed char* __restrict__ eval_status,
    double* __restrict__ out_loss,
    double* __restrict__ out_acc,
    double* __restrict__ out_mrr,
    double* __restrict__ out_r1,
    double* __restrict__ out_r5,
    double* __restrict__ out_r10,
    double* __restrict__ out_ndcg10,
    int M, int S, int N_test, int N_q
) {
    const int D = 4;
    const int P = 8;
    const int pair_idx = blockIdx.y;
    const int seed_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool in_bounds = (pair_idx < M) && (seed_idx < S);

    const long long fit_idx = (long long)pair_idx * S + seed_idx;
    const int act1 = in_bounds ? act1_ids[pair_idx] : 0;
    const int act2 = in_bounds ? act2_ids[pair_idx] : 0;
    signed char st = in_bounds ? train_status[fit_idx] : 1;
    T p[P];
    if (in_bounds && st == 0) {
        const long long base = fit_idx * P;
        #pragma unroll
        for (int k = 0; k < P; ++k) p[k] = params[base + k];
    }

    __shared__ T sx[256 * 4];
    __shared__ T sy[256];

    double loss_sum = 0.0, correct_sum = 0.0;
    double rr_sum = 0.0, r1_sum = 0.0, r5_sum = 0.0, r10_sum = 0.0, ndcg10_sum = 0.0;

    for (int q = 0; q < N_q; ++q) {
        int s0 = q_starts[q];
        int s1 = q_ends[q];
        int pos_local = q_pos[q];
        int qlen = s1 - s0;

        for (int i = threadIdx.x; i < qlen; i += blockDim.x) {
            #pragma unroll
            for (int d = 0; d < D; ++d) sx[i * D + d] = test_x[(s0 + i) * D + d];
            sy[i] = test_y[s0 + i];
        }
        __syncthreads();

        if (in_bounds && st == 0) {
            const T c_val = p[D];
            const T omega = p[D + 1];
            const T phi   = p[D + 2];
            const T b_val = p[D + 3];

            T pos_score = (T)0;
            if (pos_local >= 0) {
                T zp = c_val;
                #pragma unroll
                for (int d = 0; d < D; ++d) zp += p[d] * sx[pos_local * D + d];
                T up = omega * zp + phi;
                T ph, dph, gt, dgt;
                bool dm1, dm2;
                eval_act_impl<T, false, true>(act1, up, ph, dph, dm1);
                eval_act_impl<T, false, true>(act2, zp, gt, dgt, dm2);
                pos_score = (T)2 * (ph * gt + b_val);
            }

            T batch_loss_acc = (T)0;
            double batch_hits = 0.0;
            int greater = 0;
            int equal_cnt = 0;
            bool bad_proj = false, bad_dom1 = false, bad_dom2 = false;
            bool bad_nf1 = false, bad_nf2 = false, bad_loss = false;

            for (int i = 0; i < qlen; ++i) {
                T z = c_val;
                #pragma unroll
                for (int d = 0; d < D; ++d) z += p[d] * sx[i * D + d];
                T u = omega * z + phi;
                if (!isfinite_t(z) || !isfinite_t(u)) bad_proj = true;
                T phase, dphase, gate, dgate;
                bool dom1, dom2;
                eval_act_impl<T, false, true>(act1, u, phase, dphase, dom1);
                eval_act_impl<T, false, true>(act2, z, gate, dgate, dom2);
                if (!dom1) bad_dom1 = true;
                if (!dom2) bad_dom2 = true;
                if (!isfinite_t(phase)) bad_nf1 = true;
                if (!isfinite_t(gate)) bad_nf2 = true;

                T logit = (T)2 * (phase * gate + b_val);
                if (!isfinite_t(logit)) bad_loss = true;
                T y = sy[i];
                T max_l = (logit > (T)0) ? logit : (T)0;
                T bce = max_l - logit * y + log1p_t(exp_t(-fabs_t(logit)));
                batch_loss_acc += bce;
                if ((logit >= (T)0) == (y > (T)0.5)) batch_hits += 1.0;

                if (pos_local >= 0) {
                    if (logit > pos_score) greater += 1;
                    else if (logit == pos_score) equal_cnt += 1;
                }
            }

            T batch_mean_loss = batch_loss_acc / (T)qlen;
            if (!isfinite_t(batch_mean_loss)) bad_loss = true;

            signed char code = 0;
            if (bad_proj)      code = 1;
            else if (bad_dom1) code = 2;
            else if (bad_dom2) code = 3;
            else if (bad_nf1)  code = 4;
            else if (bad_nf2)  code = 5;
            else if (bad_loss) code = 6;

            if (code != 0) {
                st = code;
            } else {
                loss_sum += (double)batch_mean_loss * (double)qlen;
                correct_sum += batch_hits;
                if (pos_local >= 0) {
                    int ties = equal_cnt > 1 ? (equal_cnt - 1) : 0;
                    double rank = 1.0 + (double)greater + 0.5 * (double)ties;
                    rr_sum += 1.0 / rank;
                    if (rank <= 1.0)  r1_sum += 1.0;
                    if (rank <= 5.0)  r5_sum += 1.0;
                    if (rank <= 10.0) {
                        r10_sum += 1.0;
                        ndcg10_sum += 1.0 / log2(rank + 1.0);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (in_bounds) {
        eval_status[fit_idx] = st;
        if (st == 0) {
            double inv_n = 1.0 / (double)(N_test > 0 ? N_test : 1);
            double inv_q = 1.0 / (double)(N_q > 0 ? N_q : 1);
            out_loss[fit_idx]   = loss_sum * inv_n;
            out_acc[fit_idx]    = correct_sum * inv_n;
            out_mrr[fit_idx]    = rr_sum * inv_q;
            out_r1[fit_idx]     = r1_sum * inv_q;
            out_r5[fit_idx]     = r5_sum * inv_q;
            out_r10[fit_idx]    = r10_sum * inv_q;
            out_ndcg10[fit_idx] = ndcg10_sum * inv_q;
        } else {
            double qnan = nan("");
            out_loss[fit_idx]   = qnan;
            out_acc[fit_idx]    = qnan;
            out_mrr[fit_idx]    = qnan;
            out_r1[fit_idx]     = qnan;
            out_r5[fit_idx]     = qnan;
            out_r10[fit_idx]    = qnan;
            out_ndcg10[fit_idx] = qnan;
        }
    }
}

template <typename T>
__device__ void jacobi_tensor_impl(
    const T* __restrict__ angle,
    const T* __restrict__ coeff,
    const T* __restrict__ scale,
    T* __restrict__ val_out,
    T* __restrict__ deriv_out,
    long long total, int N
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long fk = idx / N;
    T sc = scale[fk];
    T s = angle[idx] * sc;
    T s1, c1;
    sincos_t(s, &s1, &c1);
    T s2 = (T)2 * s1 * c1;
    T c2 = c1 * c1 - s1 * s1;
    T sk = s1, ck = c1;
    T sum = (T)0, dsum = (T)0;
    const T* cptr = coeff + fk * 16;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        T cn = cptr[n];
        sum += cn * sk;
        dsum += cn * (T)(2 * n + 1) * ck;
        T sn_next = sk * c2 + ck * s2;
        T cn_next = ck * c2 - sk * s2;
        sk = sn_next;
        ck = cn_next;
    }
    val_out[idx] = sum;
    deriv_out[idx] = dsum * sc;
}

extern "C" {

#define DEFINE_TRAIN_KERNEL(NAME, T, D, B_STATIC, ALLOW_JAC) \
__global__ void NAME( \
    const int* pair_idx, const int* act1_ids, const int* act2_ids, \
    const T* bx, const T* by, const T* ss, const T* co, \
    T* params, T* exp_avg, T* exp_avg_sq, signed char* status, int* completed, \
    int M_sub, int S, int step_start, int step_end, int B, int static_batch \
) { \
    train_pairs_v3_impl<T, D, B_STATIC, ALLOW_JAC>( \
        pair_idx, act1_ids, act2_ids, bx, by, ss, co, \
        params, exp_avg, exp_avg_sq, status, completed, \
        M_sub, S, step_start, step_end, B, static_batch \
    ); \
}

DEFINE_TRAIN_KERNEL(train_fast_f32_d2_b4,   float,  2,   4, false)
DEFINE_TRAIN_KERNEL(train_jac_f32_d2_b4,    float,  2,   4, true)
DEFINE_TRAIN_KERNEL(train_fast_f64_d2_b4,   double, 2,   4, false)
DEFINE_TRAIN_KERNEL(train_jac_f64_d2_b4,    double, 2,   4, true)
DEFINE_TRAIN_KERNEL(train_fast_f32_d2_b256, float,  2, 256, false)
DEFINE_TRAIN_KERNEL(train_jac_f32_d2_b256,  float,  2, 256, true)
DEFINE_TRAIN_KERNEL(train_fast_f64_d2_b256, double, 2, 256, false)
DEFINE_TRAIN_KERNEL(train_jac_f64_d2_b256,  double, 2, 256, true)
DEFINE_TRAIN_KERNEL(train_fast_f32_d4_b256, float,  4, 256, false)
DEFINE_TRAIN_KERNEL(train_jac_f32_d4_b256,  float,  4, 256, true)
DEFINE_TRAIN_KERNEL(train_fast_f64_d4_b256, double, 4, 256, false)
DEFINE_TRAIN_KERNEL(train_jac_f64_d4_b256,  double, 4, 256, true)

__global__ void eval_pairs_dense_f32_d2(
    const int* act1_ids, const int* act2_ids, const float* test_x, const float* test_y,
    const float* params, const signed char* train_status, signed char* eval_status,
    double* out_loss, double* out_acc, int M, int S, int N_test
) {
    eval_pairs_dense_impl<float, 2>(act1_ids, act2_ids, test_x, test_y, params, train_status, eval_status, out_loss, out_acc, M, S, N_test);
}

__global__ void eval_pairs_dense_f64_d2(
    const int* act1_ids, const int* act2_ids, const double* test_x, const double* test_y,
    const double* params, const signed char* train_status, signed char* eval_status,
    double* out_loss, double* out_acc, int M, int S, int N_test
) {
    eval_pairs_dense_impl<double, 2>(act1_ids, act2_ids, test_x, test_y, params, train_status, eval_status, out_loss, out_acc, M, S, N_test);
}

__global__ void eval_pairs_ltr_f32(
    const int* act1_ids, const int* act2_ids, const float* test_x, const float* test_y,
    const int* q_starts, const int* q_ends, const int* q_pos,
    const float* params, const signed char* train_status, signed char* eval_status,
    double* out_loss, double* out_acc,
    double* out_mrr, double* out_r1, double* out_r5, double* out_r10, double* out_ndcg10,
    int M, int S, int N_test, int N_q
) {
    eval_pairs_ltr_impl<float>(act1_ids, act2_ids, test_x, test_y, q_starts, q_ends, q_pos, params, train_status, eval_status, out_loss, out_acc, out_mrr, out_r1, out_r5, out_r10, out_ndcg10, M, S, N_test, N_q);
}

__global__ void eval_pairs_ltr_f64(
    const int* act1_ids, const int* act2_ids, const double* test_x, const double* test_y,
    const int* q_starts, const int* q_ends, const int* q_pos,
    const double* params, const signed char* train_status, signed char* eval_status,
    double* out_loss, double* out_acc,
    double* out_mrr, double* out_r1, double* out_r5, double* out_r10, double* out_ndcg10,
    int M, int S, int N_test, int N_q
) {
    eval_pairs_ltr_impl<double>(act1_ids, act2_ids, test_x, test_y, q_starts, q_ends, q_pos, params, train_status, eval_status, out_loss, out_acc, out_mrr, out_r1, out_r5, out_r10, out_ndcg10, M, S, N_test, N_q);
}

__global__ void jacobi_tensor_f32(
    const float* angle, const float* coeff, const float* scale,
    float* val_out, float* deriv_out, long long total, int N
) {
    jacobi_tensor_impl<float>(angle, coeff, scale, val_out, deriv_out, total, N);
}

__global__ void jacobi_tensor_f64(
    const double* angle, const double* coeff, const double* scale,
    double* val_out, double* deriv_out, long long total, int N
) {
    jacobi_tensor_impl<double>(angle, coeff, scale, val_out, deriv_out, total, N);
}

} // extern "C"
"""

_MODULE_CACHE: dict[int, cp.RawModule] = {}


def get_module(device_index: int = 0) -> cp.RawModule:
    mod = _MODULE_CACHE.get(device_index)
    if mod is not None:
        return mod
    with cp.cuda.Device(device_index):
        mod = cp.RawModule(code=_CUDA_COMMON_HEADER, options=("--std=c++17",))
        variants = ((0.90, False), (0.99, False), (0.90, True), (0.99, True))
        coeff64 = np.empty((4, 16), dtype=np.float64)
        scale64 = np.empty((4,), dtype=np.float64)
        for idx, (m, norm) in enumerate(variants):
            c, sc, _ = engine.jacobi_fourier_series(m, 16)
            coeff64[idx] = c
            scale64[idx] = 1.0 if norm else sc
        coeff32 = coeff64.astype(np.float32)
        scale32 = scale64.astype(np.float32)

        cp.ndarray((4, 16), dtype=cp.float64, memptr=mod.get_global("c_jacobi_coeff_f64"))[...] = cp.asarray(coeff64)
        cp.ndarray((4,), dtype=cp.float64, memptr=mod.get_global("c_jacobi_scale_f64"))[...] = cp.asarray(scale64)
        cp.ndarray((4, 16), dtype=cp.float32, memptr=mod.get_global("c_jacobi_coeff_f32"))[...] = cp.asarray(coeff32)
        cp.ndarray((4,), dtype=cp.float32, memptr=mod.get_global("c_jacobi_scale_f32"))[...] = cp.asarray(scale32)
        cp.cuda.Device(device_index).synchronize()
        _MODULE_CACHE[device_index] = mod
    return mod


def _prepare_cell_fused_buffers(cell: engine.PreparedCell) -> dict[str, Any]:
    cache = getattr(cell, "_fused_cache", None)
    if cache is not None:
        return cache
    torch = cell.torch
    if cell.schedule is None:
        bx_all = cell.train_x.contiguous()
        by_all = cell.train_y.contiguous()
        static_batch = 1
        batch_b = int(cell.train_x.shape[0])
    else:
        bx_all = cell.train_x.index_select(0, cell.schedule.reshape(-1)).reshape(
            cell.steps, cell.schedule.shape[1], cell.dataset.input_dim
        ).contiguous()
        by_all = cell.train_y.index_select(0, cell.schedule.reshape(-1)).reshape(
            cell.steps, cell.schedule.shape[1]
        ).contiguous()
        static_batch = 0
        batch_b = int(cell.schedule.shape[1])

    q_starts = q_ends = q_pos = None
    if cell.dataset.is_ltr:
        slices = cell.dataset.test_query_slices
        q_starts = torch.tensor([s[0] for s in slices], device=cell.device, dtype=torch.int32)
        q_ends = torch.tensor([s[1] for s in slices], device=cell.device, dtype=torch.int32)
        q_pos = torch.tensor([s[2] for s in slices], device=cell.device, dtype=torch.int32)
        max_qlen = max(s[1] - s[0] for s in slices)
        if max_qlen > 256:
            raise ValueError(f"Fused LTR kernel supports query length <= 256, got {max_qlen}")

    cache = {
        "bx_all": bx_all,
        "by_all": by_all,
        "static_batch": static_batch,
        "batch_b": batch_b,
        "test_x": cell.test_x.contiguous(),
        "test_y": cell.test_y.contiguous(),
        "q_starts": q_starts,
        "q_ends": q_ends,
        "q_pos": q_pos,
    }
    cell._fused_cache = cache
    return cache


def run_pair_batch_fused(
    cell: engine.PreparedCell,
    entries: tuple[engine.PairEntry, ...],
    seed_ids: tuple[int, ...],
    *,
    steps: int | None = None,
    score: bool = True,
    block_size: int = 128,
    steps_per_launch: int | None = None,
) -> dict[str, Any]:
    """Train and evaluate a batch of Wiggle pairs with V3 zero-spill fused CUDA kernels."""
    import time

    torch = cell.torch
    total_steps = cell.steps if steps is None else steps
    M = len(entries)
    S = len(seed_ids)
    D = cell.dataset.input_dim
    dev_index = torch.device(cell.device).index or 0
    mod = get_module(dev_index)
    buf = _prepare_cell_fused_buffers(cell)
    B = buf["batch_b"]
    static_batch = buf["static_batch"]
    dtype_tag = "f32" if cell.dtype == "float32" else "f64"

    if B == 4 and D == 2:
        shape_tag = "d2_b4"
    elif B == 256 and D == 2:
        shape_tag = "d2_b256"
    elif B == 256 and D == 4:
        shape_tag = "d4_b256"
    else:
        raise ValueError(f"Unsupported fused shape: D={D}, B={B}")

    fast_kernel = mod.get_function(f"train_fast_{dtype_tag}_{shape_tag}")
    jac_kernel = mod.get_function(f"train_jac_{dtype_tag}_{shape_tag}")

    if steps_per_launch is None:
        if static_batch:
            steps_per_launch = total_steps
        elif cell.dtype == "float32":
            steps_per_launch = 500 if M <= 64 else 250
        else:
            steps_per_launch = 100 if M <= 64 else 50

    a1_list = [ACTIVATION_NAME_TO_ID[e.part1] for e in entries]
    a2_list = [ACTIVATION_NAME_TO_ID[e.part2] for e in entries]
    fast_list = [i for i in range(M) if a1_list[i] not in _JACOBI_IDS and a2_list[i] not in _JACOBI_IDS]
    jac_list = [i for i in range(M) if a1_list[i] in _JACOBI_IDS or a2_list[i] in _JACOBI_IDS]

    with torch.cuda.device(cell.device), cp.cuda.Device(dev_index):
        torch.cuda.synchronize(cell.device)
        torch.cuda.reset_peak_memory_stats(cell.device)
        baseline_bytes = torch.cuda.memory_allocated(cell.device)
        t_start = time.perf_counter()

        starting_points, (step_sizes, corrections) = cell.pair_inputs(seed_ids)
        params = starting_points.repeat((M, 1)).contiguous()
        exp_avg = torch.zeros_like(params)
        exp_avg_sq = torch.zeros_like(params)
        status = torch.zeros((M, S), device=cell.device, dtype=torch.int8)
        completed = torch.zeros((M, S), device=cell.device, dtype=torch.int32)

        act1_ids = torch.tensor(a1_list, device=cell.device, dtype=torch.int32)
        act2_ids = torch.tensor(a2_list, device=cell.device, dtype=torch.int32)

        grid_x = (S + block_size - 1) // block_size
        block = (block_size,)
        pt_stream = torch.cuda.current_stream(cell.device)
        cp_stream = cp.cuda.ExternalStream(pt_stream.cuda_stream)

        def launch_subset(kernel, idxs: list[int], chunk: int) -> None:
            if not idxs:
                return
            idx_t = torch.tensor(idxs, device=cell.device, dtype=torch.int32)
            m_sub = len(idxs)
            grid = (grid_x, m_sub)
            with cp_stream:
                for s0 in range(0, total_steps, chunk):
                    s1 = min(s0 + chunk, total_steps)
                    kernel(
                        grid, block,
                        (
                            idx_t.data_ptr(), act1_ids.data_ptr(), act2_ids.data_ptr(),
                            buf["bx_all"].data_ptr(), buf["by_all"].data_ptr(),
                            step_sizes.data_ptr(), corrections.data_ptr(),
                            params.data_ptr(), exp_avg.data_ptr(), exp_avg_sq.data_ptr(),
                            status.data_ptr(), completed.data_ptr(),
                            np.int32(m_sub), np.int32(S), np.int32(s0), np.int32(s1),
                            np.int32(B), np.int32(static_batch),
                        ),
                    )

        launch_subset(fast_kernel, fast_list, steps_per_launch)
        launch_subset(jac_kernel, jac_list, max(25, steps_per_launch // 2) if not static_batch else steps_per_launch)
        torch.cuda.synchronize(cell.device)
        train_seconds = time.perf_counter() - t_start

        score_seconds = 0.0
        metrics: dict[str, np.ndarray] = {}
        if score:
            t_score = time.perf_counter()
            eval_status = torch.empty((M, S), device=cell.device, dtype=torch.int8)
            out_loss = torch.empty((M, S), device=cell.device, dtype=torch.float64)
            out_acc = torch.empty((M, S), device=cell.device, dtype=torch.float64)
            n_test = int(buf["test_x"].shape[0])
            eval_grid = (grid_x, M)

            if cell.dataset.is_ltr:
                out_mrr = torch.empty((M, S), device=cell.device, dtype=torch.float64)
                out_r1 = torch.empty((M, S), device=cell.device, dtype=torch.float64)
                out_r5 = torch.empty((M, S), device=cell.device, dtype=torch.float64)
                out_r10 = torch.empty((M, S), device=cell.device, dtype=torch.float64)
                out_ndcg10 = torch.empty((M, S), device=cell.device, dtype=torch.float64)
                n_q = int(buf["q_starts"].shape[0])
                eval_kernel = mod.get_function(f"eval_pairs_ltr_{dtype_tag}")
                with cp_stream:
                    eval_kernel(
                        eval_grid, block,
                        (
                            act1_ids.data_ptr(), act2_ids.data_ptr(),
                            buf["test_x"].data_ptr(), buf["test_y"].data_ptr(),
                            buf["q_starts"].data_ptr(), buf["q_ends"].data_ptr(), buf["q_pos"].data_ptr(),
                            params.data_ptr(), status.data_ptr(), eval_status.data_ptr(),
                            out_loss.data_ptr(), out_acc.data_ptr(),
                            out_mrr.data_ptr(), out_r1.data_ptr(), out_r5.data_ptr(),
                            out_r10.data_ptr(), out_ndcg10.data_ptr(),
                            np.int32(M), np.int32(S), np.int32(n_test), np.int32(n_q),
                        ),
                    )
                torch.cuda.synchronize(cell.device)
                metrics["mrr"] = out_mrr.cpu().numpy()
                metrics["recall_at_1"] = out_r1.cpu().numpy()
                metrics["recall_at_5"] = out_r5.cpu().numpy()
                metrics["recall_at_10"] = out_r10.cpu().numpy()
                metrics["ndcg_at_10"] = out_ndcg10.cpu().numpy()
            else:
                eval_kernel = mod.get_function(f"eval_pairs_dense_{dtype_tag}_d2")
                with cp_stream:
                    eval_kernel(
                        eval_grid, block,
                        (
                            act1_ids.data_ptr(), act2_ids.data_ptr(),
                            buf["test_x"].data_ptr(), buf["test_y"].data_ptr(),
                            params.data_ptr(), status.data_ptr(), eval_status.data_ptr(),
                            out_loss.data_ptr(), out_acc.data_ptr(),
                            np.int32(M), np.int32(S), np.int32(n_test),
                        ),
                    )
                torch.cuda.synchronize(cell.device)

            metrics["status"] = eval_status.cpu().numpy().astype(np.int8, copy=False)
            metrics["loss"] = out_loss.cpu().numpy()
            metrics["accuracy"] = out_acc.cpu().numpy()
            score_seconds = time.perf_counter() - t_score
        else:
            metrics["status"] = status.cpu().numpy().astype(np.int8, copy=False)

        metrics["steps"] = completed.cpu().numpy().astype(np.int32, copy=False)
        peak = torch.cuda.max_memory_allocated(cell.device)
        peak_reserved = torch.cuda.max_memory_reserved(cell.device)

    shape = (M, S)
    healthy = metrics["status"] == 0
    for name in ("accuracy", "loss", "mrr", "recall_at_1", "recall_at_5", "recall_at_10", "ndcg_at_10"):
        arr = metrics.setdefault(name, np.full(shape, np.nan, dtype=np.float64))
        arr[~healthy] = np.nan

    return {
        **metrics,
        "train_seconds": train_seconds,
        "score_seconds": score_seconds,
        "peak_memory_bytes": peak,
        "peak_reserved_bytes": peak_reserved,
        "baseline_memory_bytes": baseline_bytes,
        "loop_steps": total_steps,
        "execution": "cuda_fused_nvrtc_v3",
        "graph_fallback": [],
    }


def _make_fused_jacobi_fn(torch):
    class _FusedJacobiSn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, angle, coeff, scale):
            angle_c = angle.contiguous()
            coeff_c = coeff.contiguous()
            scale_c = scale.contiguous()
            val = torch.empty_like(angle_c)
            deriv = torch.empty_like(angle_c)
            total = angle_c.numel()
            n_col = int(angle_c.shape[-1])
            dev_idx = angle_c.device.index or 0
            mod = get_module(dev_idx)
            kname = "jacobi_tensor_f32" if angle_c.dtype == torch.float32 else "jacobi_tensor_f64"
            kernel = mod.get_function(kname)
            pt_stream = torch.cuda.current_stream(angle_c.device)
            cp_stream = cp.cuda.ExternalStream(pt_stream.cuda_stream)
            block = 256
            grid = (total + block - 1) // block
            with cp.cuda.Device(dev_idx), cp_stream:
                kernel(
                    (grid,), (block,),
                    (
                        angle_c.data_ptr(), coeff_c.data_ptr(), scale_c.data_ptr(),
                        val.data_ptr(), deriv.data_ptr(),
                        np.int64(total), np.int32(n_col),
                    ),
                )
            ctx.save_for_backward(deriv)
            return val

        @staticmethod
        def backward(ctx, grad_out):
            (deriv,) = ctx.saved_tensors
            return grad_out * deriv, None, None

    return _FusedJacobiSn.apply


_FUSED_JACOBI_FN = None


def fused_jacobi_standalone(torch, angle, coeff, scale):
    global _FUSED_JACOBI_FN
    if _FUSED_JACOBI_FN is None:
        _FUSED_JACOBI_FN = _make_fused_jacobi_fn(torch)
    return _FUSED_JACOBI_FN(angle, coeff, scale)
