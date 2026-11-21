/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

// iop/contrastadv.c: the parts of the pixel path that can be checked
// without a pipe

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>

#include <cmocka.h>

#include "iop/contrastadv.c"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

// with no noise bias the gate passes everything, down to the deepest shadow
static void test_gate_without_bias_is_open(void **state)
{
  for(float c = 1.0f; c > 1e-9f; c *= 0.5f)
    assert_float_equal(_wiener_gate(c, 0.0f), 1.0f, 0.0f);
}

// with a bias it is the wiener gain 1 - n^2 / c^2, in the shadows too
static void test_gate_is_wiener_gain(void **state)
{
  const float n = 0.001f;
  for(float c = 0.32f; c > 1.5e-3f; c *= 0.5f)
  {
    const double expected = 1.0 - ((double)n * n) / ((double)c * c);
    assert_float_equal(_wiener_gate(c, n), (float)expected, 1e-6f);
  }
  assert_float_equal(_wiener_gate(0.5f * n, n), 0.0f, 0.0f);
}

// every band's correction for a frame with edges and texture, at a given
// exposure; params as given, a 256 px roi of a 1024 px frame
static float *_correction_at(const dt_iop_contrast_params_t *const p, const float ev)
{
  const int W = 256, H = 256;
  const size_t n = (size_t)W * H;
  dt_dev_pixelpipe_t pipe = { 0 };
  dt_dev_pixelpipe_iop_t piece = { 0 };
  piece.pipe = &pipe;
  piece.iwidth = 1024;
  piece.iheight = 1024;
  init_pipe(NULL, &pipe, &piece);
  commit_params(NULL, (dt_iop_params_t *)p, &pipe, &piece);
  dt_iop_roi_t roi_out = { 0, 0, W, H, 0.25f }, roi_in = roi_out;
  modify_roi_in(NULL, &piece, &roi_out, &roi_in);

  float *lum = dt_alloc_align_float(n), *coarsest = dt_alloc_align_float(n);
  float *correction = dt_alloc_align_float(n);
  for(int j = 0; j < H; j++)
    for(int i = 0; i < W; i++)
    {
      const float tile = ((i / 64 + j / 64) % 2) ? 1.5f : -1.5f;
      const float texture = 0.2f * sinf(0.7f * i) * cosf(0.45f * j) + 0.1f * sinf(0.13f * (i + 2 * j));
      lum[(size_t)j * W + i] = 0.32f * exp2f(tile + texture + ev);
    }
  _decompose_and_accumulate(lum, correction, coarsest, W, H, piece.data, -1, NULL);
  dt_free_align(lum);
  dt_free_align(coarsest);
  cleanup_pipe(NULL, &pipe, &piece);
  return correction;
}

static float _max_abs_diff(const float *const a, const float *const b, const size_t n)
{
  float mx = 0.0f;
  for(size_t k = 0; k < n; k++) mx = fmaxf(mx, fabsf(a[k] - b[k]));
  return mx;
}

static void _params(dt_iop_contrast_params_t *const p)
{
  memset(p, 0, sizeof(*p));
  p->gain_local_contrast = 1.0f;
  for(int k = 0; k < CT_BANDS; k++) p->band[k] = 1.5f;
  p->filter_iterations = 1;
}

// with no noise bias the bands do not depend on exposure, deep shadows
// included: eigf's own floors stay out of the luminance range
static void test_eigf_exposure_invariant(void **state)
{
  dt_iop_contrast_params_t p;
  _params(&p);
  float *ref = _correction_at(&p, 0.0f);
  for(int e = -10; e <= 4; e += 7)
  {
    float *c = _correction_at(&p, (float)e);
    assert_true(_max_abs_diff(ref, c, 256 * 256) < 1e-4f);
    dt_free_align(c);
  }
  dt_free_align(ref);
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_gate_without_bias_is_open),
    cmocka_unit_test(test_gate_is_wiener_gain),
    cmocka_unit_test(test_eigf_exposure_invariant),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
