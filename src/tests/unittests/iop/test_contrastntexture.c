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

// the detail level area picker of iop/contrastntexture.c: what it measures,
// and whether the level it turns that into does what the picker promises
// with the module's own filter

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>

#include <cmocka.h>

#include "iop/contrastntexture.c"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

#define SIZE 512

static uint64_t _rng_state;

static double _uniform(void)
{
  _rng_state ^= _rng_state << 13;
  _rng_state ^= _rng_state >> 7;
  _rng_state ^= _rng_state << 17;
  return ((_rng_state >> 11) + 0.5) / 9007199254740992.0;
}

static double _rms(const float *const v, const size_t n)
{
  double s = 0.0, s2 = 0.0;
  for(size_t k = 0; k < n; k++)
  {
    s += v[k];
    s2 += (double)v[k] * v[k];
  }
  s /= n;
  return sqrt(fmax(s2 / n - s * s, 0.0));
}

static void _normalize(float *const v, const size_t n, const double rms)
{
  double mean = 0.0;
  for(size_t k = 0; k < n; k++) mean += v[k];
  mean /= n;
  const double f = rms / _rms(v, n);
  for(size_t k = 0; k < n; k++) v[k] = (float)((v[k] - mean) * f);
}

// three gratings of one wavelength, 60 degrees apart, in EV
static void _plaid(float *const v, const int size, const double wavelength, const double rms)
{
  for(int j = 0; j < size; j++)
    for(int i = 0; i < size; i++)
    {
      double sum = 0.0;
      for(int o = 0; o < 3; o++)
      {
        const double th = 0.13 + o * M_PI / 3.0;
        sum += sin(2.0 * M_PI * (i * cos(th) + j * sin(th)) / wavelength + o);
      }
      v[(size_t)j * size + i] = (float)sum;
    }
  _normalize(v, (size_t)size * size, rms);
}

// the base layer process() leaves under a log luminance field v, interior only.
// with every gain at 1 the band weights add up to 1, so log2(out / in) is the
// whole detail and the base is the log luminance minus that
static double _base_rms(const float *const v, const int size, const float level, const int margin)
{
  const size_t n = (size_t)size * size;
  float *const in = dt_alloc_align_float(4 * n);
  float *const out = dt_alloc_align_float(4 * n);
  float *const base = dt_alloc_align_float(n);
  assert_non_null(in);
  assert_non_null(out);
  assert_non_null(base);
  for(size_t k = 0; k < n; k++)
  {
    in[4 * k] = in[4 * k + 1] = in[4 * k + 2] = MIDDLE_GREY * exp2f(v[k]);
    in[4 * k + 3] = 1.0f;
  }

  dt_develop_t dev = { 0 };
  dt_iop_module_t self = { 0 };
  self.dev = &dev;

  dt_iop_contrastntexture_params_t p = { 0 };
  p.gain_coarse = p.gain_medium = p.gain_fine = 1.0f;
  p.base_detail_level = level;

  dt_dev_pixelpipe_t pipe = { 0 };
  dt_dev_pixelpipe_iop_t piece = { 0 };
  piece.pipe = &pipe;
  piece.colors = 4;
  piece.iwidth = piece.iheight = size;
  piece.iscale = 1.0f;
  init_pipe(&self, &pipe, &piece);
  commit_params(&self, (dt_iop_params_t *)&p, &pipe, &piece);
  dt_iop_roi_t roi_in = { 0, 0, size, size, 1.0f };
  const dt_iop_roi_t roi_out = roi_in;
  modify_roi_in(&self, &piece, &roi_out, &roi_in);
  process(&self, &piece, in, out, &roi_in, &roi_out);
  cleanup_pipe(&self, &pipe, &piece);

  size_t m = 0;
  for(int j = margin; j < size - margin; j++)
    for(int i = margin; i < size - margin; i++)
    {
      const size_t k = (size_t)j * size + i;
      base[m++] = v[k] - log2f(out[4 * k] / in[4 * k]);
    }
  const double rms = _rms(base, m);

  dt_free_align(base);
  dt_free_align(out);
  dt_free_align(in);
  return rms;
}

static void test_level_carries_across_scales(void **state)
{
  // a preview a quarter of the size sees a quarter of the wavelength
  assert_float_equal(_detail_level_for_wavelength(10.0, 1000.0),
                     _detail_level_for_wavelength(40.0, 4000.0), 1e-9);

  // the base level's sigma comes out at CT_SIGMA_PER_WAVELENGTH wavelengths
  const double level = _detail_level_for_wavelength(37.0, 6000.0);
  assert_float_equal(SIZE_TO_SIGMA * 6000.0 * exp2(-level), CT_SIGMA_PER_WAVELENGTH * 37.0, 1e-9);
}

static void test_measures_model_texture(void **state)
{
  // white noise smoothed to sigma = L / (2 pi) is the texture the fit models,
  // so it has to come back at L
  const size_t n = (size_t)SIZE * SIZE;
  const double wavelength = 24.0;
  float *const noise = dt_alloc_align_float(n);
  float *const v = dt_alloc_align_float(n);
  float *const tmp = dt_alloc_align_float(n);
  assert_non_null(noise);
  assert_non_null(v);
  assert_non_null(tmp);
  _rng_state = 0x9e3779b97f4a7c15ull;
  for(size_t k = 0; k < n; k++)
    noise[k] = (float)(sqrt(-2.0 * log(_uniform())) * cos(2.0 * M_PI * _uniform()));
  _gauss_blur(noise, v, tmp, SIZE, SIZE, (float)(wavelength / (2.0 * M_PI)));
  _normalize(v, n, 0.15);

  const _ct_region_t region = { .lum = v, .stride = SIZE, .x0 = 0, .y0 = 0,
                                .width = SIZE, .height = SIZE };
  const double measured = _measure_detail_scale(&region);
  assert_true(fabs(log2(measured / wavelength)) < 0.15);

  dt_free_align(tmp);
  dt_free_align(v);
  dt_free_align(noise);
}

static void test_level_separates_texture_from_coarser(void **state)
{
  // the picker promises to boost the texture and nothing coarser. at the level
  // it sets for a wavelength L, most of a texture of that wavelength has to
  // leave the base layer, and most of one an octave coarser has to stay in it.
  // keeping sigma at L / 2 leaves only 18% of the coarser texture in the base,
  // and a detail size of L / 2 keeps 35% of the texture itself
  const size_t n = (size_t)SIZE * SIZE;
  const double wavelength = 32.0;
  const float level = (float)_detail_level_for_wavelength(wavelength, SIZE);
  const float sigma = SIZE_TO_SIGMA * SIZE * exp2f(-level);
  const int margin = (int)ceilf(4.0f * sigma) + 4;
  float *const v = dt_alloc_align_float(n);
  assert_non_null(v);

  _plaid(v, SIZE, wavelength, 0.15);
  const double texture_kept = _base_rms(v, SIZE, level, margin) / 0.15;
  _plaid(v, SIZE, 2.0 * wavelength, 0.15);
  const double coarser_kept = _base_rms(v, SIZE, level, margin) / 0.15;

  assert_true(texture_kept < 0.25);
  assert_true(coarser_kept > 0.45);

  dt_free_align(v);
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_level_carries_across_scales),
    cmocka_unit_test(test_measures_model_texture),
    cmocka_unit_test(test_level_separates_texture_from_coarser),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
