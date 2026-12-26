/*
 * fire_model.h — on-device TinyML inference for the Wildfire Early-Warning Node
 * ---------------------------------------------------------------------------
 * A hand-written forward pass of the 6-16-8-1 MLP trained in Google Colab.
 * Weights, scaler statistics and the decision threshold come from
 * model_params.h, which the notebook generates automatically.
 *
 * Why hand-written instead of TensorFlow Lite Micro?
 *  - 257 parameters / 232 multiply-accumulates: an interpreter would add
 *    ~20-60 kB of flash and an arena for a model that is ~1 kB.
 *  - Pure C runs identically in the Wokwi simulator and on real hardware.
 *  - The notebook re-implements this exact maths in NumPy (Section 9), so
 *    device output can be verified against Colab to ~1e-6.
 *
 * Pipeline (must match the notebook exactly):
 *   raw reading + clean-air baseline -> baseline-relative feature
 *   (log-ratio for TVOC/eCO2/PM2.5, difference otherwise) -> z-score
 *   -> Dense(16,ReLU) -> Dense(8,ReLU) -> Dense(1,sigmoid) -> P(fire)
 *
 * Baseline-relative inputs make the model independent of each sensor's
 * absolute offset and of slow drift: the node learns "clean air" for its own
 * site during a 30 s self-calibration at start-up (see sketch.ino).
 */
#pragma once
#include <math.h>

/* Returns P(fire) for one reading. x_raw and base each hold N_FEATURES values
 * in the order listed in model_params.h. ~120 bytes of stack, no heap. */
static inline float fire_infer(const float *x_raw, const float *base) {
  float x[N_FEATURES], h1[MLP_H1], h2[MLP_H2];

  /* 1) Preprocess: identical to rel_transform() + StandardScaler in Colab */
  for (int i = 0; i < N_FEATURES; i++) {
    float v;
    if (LOG_MASK[i]) v = log1pf(fmaxf(x_raw[i], 0.0f)) - log1pf(fmaxf(base[i], 0.0f));
    else             v = x_raw[i] - base[i];
    x[i] = (v - SCALER_MEAN[i]) / SCALER_STD[i];
  }
  /* 2) Hidden layer 1: weights stored row-major as [out][in] */
  for (int o = 0; o < MLP_H1; o++) {
    float acc = MLP_B1[o];
    for (int i = 0; i < N_FEATURES; i++) acc += MLP_W1[o * N_FEATURES + i] * x[i];
    h1[o] = acc > 0.0f ? acc : 0.0f;                       /* ReLU */
  }
  /* 3) Hidden layer 2 */
  for (int o = 0; o < MLP_H2; o++) {
    float acc = MLP_B2[o];
    for (int i = 0; i < MLP_H1; i++) acc += MLP_W2[o * MLP_H1 + i] * h1[i];
    h2[o] = acc > 0.0f ? acc : 0.0f;
  }
  /* 4) Output neuron + sigmoid */
  float z = MLP_B3[0];
  for (int i = 0; i < MLP_H2; i++) z += MLP_W3[i] * h2[i];
  return 1.0f / (1.0f + expf(-z));
}
