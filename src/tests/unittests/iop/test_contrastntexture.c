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

// one grating, off axis so that it does not line up with the pixel grid
static void _grating(float *const v, const int size, const double wavelength, const double rms)
{
  for(int j = 0; j < size; j++)
    for(int i = 0; i < size; i++)
      v[(size_t)j * size + i] =
        (float)sin(2.0 * M_PI * (i * cos(0.13) + j * sin(0.13)) / wavelength);
  _normalize(v, (size_t)size * size, rms);
}

// white noise of the given rms, added to v
static void _add_noise(float *const v, const size_t n, const double rms)
{
  for(size_t k = 0; k < n; k++)
    v[k] += (float)(rms * sqrt(-2.0 * log(_uniform())) * cos(2.0 * M_PI * _uniform()));
}

// a 1/f amplitude field, the spectrum of most of a natural picture, added to v:
// sinusoids of equal amplitude at log-uniform frequencies put the same power
// into every octave. each row is a rotation, so only its start needs sin()
static void _add_pink(float *const v, const int size, const double rms)
{
  const size_t n = (size_t)size * size;
  float *const f = dt_alloc_align_float(n);
  assert_non_null(f);
  memset(f, 0, n * sizeof(float));
  for(int c = 0; c < 256; c++)
  {
    const double freq = exp(log(1.0 / size) + _uniform() * log(size / 2.5));
    const double th = 2.0 * M_PI * _uniform();
    const double ph = 2.0 * M_PI * _uniform();
    const double kx = 2.0 * M_PI * freq * cos(th), ky = 2.0 * M_PI * freq * sin(th);
    const double cr = cos(kx), sr = sin(kx);
    for(int j = 0; j < size; j++)
    {
      double s = sin(ky * j + ph), co = cos(ky * j + ph);
      for(int i = 0; i < size; i++)
      {
        f[(size_t)j * size + i] += (float)s;
        const double s2 = s * cr + co * sr;
        co = co * cr - s * sr;
        s = s2;
      }
    }
  }
  _normalize(f, n, rms);
  for(size_t k = 0; k < n; k++) v[k] += f[k];
  dt_free_align(f);
}

static double _measure_all(const float *const v)
{
  const _ct_region_t region = { .lum = v, .stride = SIZE, .x0 = 0, .y0 = 0,
                                .width = SIZE, .height = SIZE };
  return _measure_detail_scale(&region);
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

static void test_measures_gratings(void **state)
{
  // a grating has nothing above its own size, which the smoothed noise model
  // cannot follow: a 16 px one used to read as 4.2 px. a grating is also what
  // a plaid or a woven fabric is made of
  const size_t n = (size_t)SIZE * SIZE;
  float *const v = dt_alloc_align_float(n);
  assert_non_null(v);
  _rng_state = 0x2545f4914f6cdd1dull;

  const double wavelengths[] = { 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0 };
  for(int k = 0; k < (int)(sizeof(wavelengths) / sizeof(wavelengths[0])); k++)
  {
    _grating(v, SIZE, wavelengths[k], 0.15);
    const double measured = _measure_all(v);
    assert_true(fabs(log2(measured / wavelengths[k])) < 0.3);
  }

  // with a little sensor noise on top, and on a natural 1/f background
  for(double wavelength = 16.0; wavelength <= 32.0; wavelength *= 2.0)
  {
    _grating(v, SIZE, wavelength, 0.15);
    _add_noise(v, n, 0.05);
    assert_true(fabs(log2(_measure_all(v) / wavelength)) < 0.3);

    _grating(v, SIZE, wavelength, 0.15);
    _add_pink(v, SIZE, 0.5);
    assert_true(fabs(log2(_measure_all(v) / wavelength)) < 0.3);
  }

  dt_free_align(v);
}

static void test_self_similar_stays_fine(void **state)
{
  // a self-similar area has no size of its own, its ladder is flat, and the
  // fit has to settle at the finest size it can report
  const double sigmas[] = { 1.35, 1.70, 2.14, 2.69, 3.39, 4.28, 5.39, 6.79,
                            8.55, 10.78, 13.58, 17.11, 21.55, 27.15, 34.21, 43.10 };
  double flat[16], flat_weights[16];
  for(int i = 0; i < 16; i++)
  {
    flat[i] = 1e-3;
    flat_weights[i] = 44.0;
  }
  assert_float_equal(_fit_texture_scale(sigmas, flat, flat_weights, 16),
                     M_PI * sigmas[0], 1e-9);

  // the ladder a 4x preview of a 2 px texture on a 1/f background measured:
  // flat, then rising over the last two, sparsely sampled rungs. the narrow
  // shapes explain that uptick slightly better than the smoothed noise does,
  // and fitted without restraint it read as 249 px
  const double energies[] = { 9.071e-4, 9.282e-4, 9.558e-4, 9.631e-4, 9.640e-4, 9.509e-4,
                              9.288e-4, 8.917e-4, 8.760e-4, 7.947e-4, 7.768e-4, 7.513e-4,
                              8.146e-4, 9.495e-4, 1.542e-3, 1.716e-3 };
  const double weights[] = { 44.4, 44.4, 44.3, 44.3, 44.2, 44.0, 43.6, 43.1,
                             42.1, 39.6, 35.6, 29.2, 25.9, 15.7, 5.4, 4.6 };
  const double fitted = _fit_texture_scale(sigmas, energies, weights, 16);
  assert_true(fitted > 0.0 && fitted < 16.0);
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
    cmocka_unit_test(test_measures_gratings),
    cmocka_unit_test(test_self_similar_stays_fine),
    cmocka_unit_test(test_level_separates_texture_from_coarser),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
