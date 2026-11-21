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

/*
DOCUMENTATION
This module implements a scene-referred local contrast enhancement algorithm,
designed to enhance local details while preserving edges and avoiding artifacts.

It builds upon the original proof-of-concept algorithm proposed by WileCoyote:
https://discuss.pixls.us/t/experiments-with-a-scene-referred-local-contrast-module-proof-of-concept/55402

And then further explored and optimized by Christian Bouhon
https://discuss.pixls.us/t/contrast-management-rgb-a-new-scene-referred-approach-poc/56004

Current status as implemented by Jandren:
- Local contrast based on the gaussian guided filter surface blur in log space.
- The local contrast is extracted and manipulated in multiple pyramid levels.
  The filtering is done top to bottom and each new level is filtering the
  filtered result of the one above, extracted details are the log difference between the two levels.
- The user controls the size of the pyramid's base and the amount in three
  interpolated segments along the pyramid, fine to coarse (top to bottom).
- The final very smooth filtered image at the base level is used as a base
  for highlights and shadows sliders which alter the contrast above and below middle grey.

TERMINOLOGY:
- detail level: absolute scale, log2(image size / detail size), 0 == full image size.
  The detail size is in pixels, the filter gets a gaussian sigma of 0.375 x detail size.
- pyramid level: index of a filter instance, 0 == the base detail level slider, +1 == half size.
  detail level = base detail level + pyramid level
- max pyramid level: where the "fine" band reaches 100%.
- max used pyramid level: last level filtered at the current preview scale.
*/

/* Work around a compiler bug, see
   https://github.com/darktable-org/darktable/issues/21801
*/
#if __GNUC__ == 16
#pragma GCC optimize ("no-ipa-cp")
#endif

#include "common/extra_optimizations.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "bauhaus/bauhaus.h"
#include "common/darktable.h"
#include "common/fast_gaussian_guided_filter.h"
#include "common/color_picker.h"
#include "common/opencl.h"
#include "common/gaussian.h"
#include "develop/tiling.h"
#include "control/conf.h"
#include "control/control.h"
#include "develop/blend.h"
#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/imageop_math.h"
#include "develop/imageop_gui.h"
#include "gui/accelerators.h"
#include "gui/draw.h"
#include "dtgtk/drawingarea.h"
#include "dtgtk/paint.h"
#include "dtgtk/togglebutton.h"
#include "dtgtk/expander.h"
#include "gui/color_picker_proxy.h"
#include "gui/gtk.h"
#include "gui/presets.h"
#include "iop/iop_api.h"
#include "libs/lib.h"
#include "common/iop_group.h"

#ifdef _OPENMP
#include <omp.h>
#endif

DT_MODULE_INTROSPECTION(3, dt_iop_contrastntexture_params_t)

// Standard scene-referred midtone pivot.
#define MIDDLE_GREY 0.1845f
// Detail sizes in pixels for the low pass filter, a size of 1 px is the nyquist limit "half period".
// Detail size 1 px barely extracts any feature, 2 px is therefore where the max_pyramid_level is placed.
#define NYQUIST_SIZE 1.0f
#define MINIMUM_SIZE (2.0f * NYQUIST_SIZE)
// Gaussian sigma that gives a -6 dB response at the Nyquist frequency
#define SIZE_TO_SIGMA 0.375f

typedef struct dt_iop_contrastntexture_params_t
{
  float gain_coarse;     // $MIN: -1.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "coarse details"
  float gain_medium;     // $MIN: -1.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "medium details"
  float gain_fine;       // $MIN: -1.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "fine details"
  float base_detail_level; // $MIN: 1.0 $MAX: 15.0 $DEFAULT: 5.0 $DESCRIPTION: "base detail level"
  float halo_control;    // $MIN: -10.0 $MAX: 10.0 $DEFAULT: 0.0 $DESCRIPTION: "halo control"
  float noise_bias;      // $MIN: 0.0 $MAX: 1.0 $DEFAULT: 0.001 $DESCRIPTION: "noise bias"
  float gain_shadows;    // $MIN: -5.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "shadows"
  float gain_highlights; // $MIN: -5.0 $MAX: 5.0 $DEFAULT: 0.0 $DESCRIPTION: "highlights"
} dt_iop_contrastntexture_params_t;

typedef enum dt_iop_contrastntexture_details_display_t
{
  DT_LC_MASK_OFF = -1,
  DT_LC_MASK_COARSE = 0,
  DT_LC_MASK_MEDIUM = 1,
  DT_LC_MASK_FINE = 2,
  DT_LC_MASK_LAST = 3
} dt_iop_contrastntexture_details_display_t;

#define MAX_ITERATIONS 20

typedef struct dt_iop_contrastntexture_data_t
{
  float gain_details[DT_LC_MASK_LAST];
  // indexed by pyramid level
  float size_details[MAX_ITERATIONS];
  float scale_details[MAX_ITERATIONS];
  float noise_bias[MAX_ITERATIONS];
  float max_pyramid_level;
  int   max_used_pyramid_level;
  float feathering;
  float slope_shadows;
  float slope_highlights;
  float midtones_pivot;
  float midtones_width;
  float midtones_polynomial[3];
} dt_iop_contrastntexture_data_t;

typedef struct dt_iop_contrastntexture_global_data_t
{
  int kernel_luminance;
  int kernel_details;
  int kernel_apply;
  int kernel_display_details;
  int kernel_display_lowpass;
  int kernel_guided_filter_pack;
} dt_iop_contrastntexture_global_data_t;

// the journey of one pick between two threads: color_picker_apply() arms it on
// the GUI thread, process() claims and measures it on the pipe thread, and the
// preview-pipe-finished handler commits the result back on the GUI thread. the
// claim is what keeps a second drag from being swallowed: the measurement
// takes tens of milliseconds, and without it an in-flight result would land on
// top of a newer request and strand it.
typedef enum _ct_auto_state_t
{
  CT_AUTO_IDLE = 0,   // nothing pending
  CT_AUTO_REQUESTED,  // a pick is waiting for a preview pass to measure it
  CT_AUTO_MEASURING,  // process() has claimed that pick and is working on it
  CT_AUTO_READY       // a result is waiting for the GUI thread to commit
} _ct_auto_state_t;

// what the measurement had to say for itself
typedef enum _ct_auto_result_t
{
  CT_AUTO_MEASURED = 0, // auto_detail_level holds a size
  CT_AUTO_NOTHING,      // too small an area, or nothing in it to size
  CT_AUTO_NO_MEMORY
} _ct_auto_result_t;

typedef struct dt_iop_contrastntexture_gui_data_t
{
  // Preview widgets and data for the GUI
  // Read-only graph of the total gain per detail size
  dt_iop_contrastntexture_details_display_t details_display;
  GtkWidget *gain_graph;
  dt_gui_collapsible_section_t graph_section;

  // GTK widgets adjustments
  GtkWidget *gain_details[DT_LC_MASK_LAST]; // coarse, medium, and fine
  GtkWidget *gain_shadows;
  GtkWidget *gain_highlights;

  // GTK widgets filter settings
  GtkWidget *base_detail_level;
  GtkWidget *halo_control;
  GtkWidget *noise_bias;

  // area picker that measures the base detail level. a separate button rather
  // than the slider's quad, which shows the low pass preview.
  GtkWidget *detail_level_picker;

  // cross-thread hand-off for the detail level area picker. every read and
  // write of these three goes through dt_iop_gui_enter/leave_critical_section.
  _ct_auto_state_t auto_state;
  _ct_auto_result_t auto_result;
  float auto_detail_level;
} dt_iop_contrastntexture_gui_data_t;


const char *name()
{
  return _("contrast & texture");
}

const char *aliases()
{
  return _("local contrast|texture|clarity|detail enhancement|highlights and shadows");
}

const char **description(dt_iop_module_t *self)
{
  return dt_iop_set_description
    (self, _("enhance local contrast and handle highlights and shadows"),
     _("creative"),
     _("linear, RGB, scene-referred"),
     _("linear, RGB"),
     _("linear, RGB, scene-referred"));
}

int default_group()
{
  return IOP_GROUP_EFFECTS;
}

int flags()
{
  return IOP_FLAGS_INCLUDE_IN_STYLES | IOP_FLAGS_SUPPORTS_BLENDING;
}

dt_iop_colorspace_type_t default_colorspace(dt_iop_module_t *self,
                                            dt_dev_pixelpipe_t *pipe,
                                            dt_dev_pixelpipe_iop_t *piece)
{
  return IOP_CS_RGB;
}

int legacy_params(dt_iop_module_t *self,
                  const void *const old_params,
                  const int old_version,
                  void **new_params,
                  int32_t *new_params_size,
                  int *new_version)
{
  if(old_version == 1)
  {
    typedef struct dt_iop_contrastntexture_params_v1_t
    {
      float gain_local_contrast;
      float detail_level;
      float edge_protection;
      int filter_iterations;
      float noise_bias;
    } dt_iop_contrastntexture_params_v1_t;

    dt_iop_contrastntexture_params_v1_t *o = (dt_iop_contrastntexture_params_v1_t *)old_params;
    dt_iop_contrastntexture_params_t *n = malloc(sizeof(dt_iop_contrastntexture_params_t));
    n->gain_coarse = o->gain_local_contrast - 1.0f;
    n->gain_medium = o->gain_local_contrast - 1.0f;
    n->gain_fine = o->gain_local_contrast - 1.0f;
    n->base_detail_level = o->detail_level;
    n->halo_control = o->edge_protection;
    n->noise_bias = o->noise_bias;
    n->gain_highlights = 0.0f;
    n->gain_shadows = 0.0f;

    *new_params = n;
    *new_params_size = sizeof(dt_iop_contrastntexture_params_t);
    *new_version = 2;
    return 0;
  }
  if(old_version == 2)
  {
    // v3 changed the filter sigma from 0.5 x detail size to SIZE_TO_SIGMA x detail size.
    // Lowering the base detail level by log2(0.5 / SIZE_TO_SIGMA) keeps the sigma of every filter
    // instance as it was. Exact except where the hard minimum of the slider clamps it.
    dt_iop_contrastntexture_params_t *n = calloc(1, sizeof(dt_iop_contrastntexture_params_t));
    memcpy(n, old_params, sizeof(dt_iop_contrastntexture_params_t));
    n->base_detail_level = fmaxf(n->base_detail_level - log2f(0.5f / SIZE_TO_SIGMA), 1.0f);

    *new_params = n;
    *new_params_size = sizeof(dt_iop_contrastntexture_params_t);
    *new_version = 3;
    return 0;
  }
  return 1;
}

// ---------------------------------------------------------------------------
// measuring the detail level off a picked area
// ---------------------------------------------------------------------------
//
// base_detail_level is a low-pass size: the detail size is 2^-base_detail_level
// of the image's long edge, the filter's sigma is SIZE_TO_SIGMA times that, and
// everything finer than that filter ends up in the high-pass term this module
// boosts. so "the right detail level" is really the
// question "how large is the texture in this part of the picture?", and that
// is the classic scale-selection problem.
//
// Lindeberg's answer is to look for the scale at which a normalized derivative
// operator responds most strongly. for blob-like structure the operator is the
// scale-normalized Laplacian t^gamma * grad^2 L_t (t = sigma^2), and the
// normalization is what makes responses at different scales comparable at all:
// an unnormalized Laplacian simply decays with scale on any real image, so its
// argmax carries no information.
//
// gamma = 1 is the right exponent here, and not by convention. for an image
// whose power spectrum goes as f^-beta the expected energy of t*grad^2 L_t
// works out as t^(2 - (6-beta)/2) = t^((beta-2)/2): dead flat exactly when
// beta = 2, which is the spectrum natural images actually have. so on a patch
// of featureless fractal texture this measure has no opinion, and any peak it
// does report is a real departure from 1/f^2 -- a texture with a size --
// rather than an artifact of the falling spectrum.
//
// two conveniences make this cheap:
//
//  - a difference of Gaussians approximates the normalized Laplacian:
//    L_(k*sigma) - L_sigma ~ (k-1) * t * grad^2 L_t. k is constant along a
//    geometric ladder, so the mean squared DoG *is* the normalized Laplacian
//    energy up to one constant factor, and no explicit t^gamma appears.
//  - t*grad^2 is invariant under rescaling of the coordinates, so running the
//    same fixed sigma ladder on each level of a Gaussian pyramid produces
//    energies that are directly comparable across octaves -- and costs 4/3 of
//    a single full-resolution pass in total.
//
// what a picked area is short of is ladder. the hump is located by its flanks,
// so the ladder has to reach past the texture on both sides, and every octave
// of it costs the mirrored border twice over -- while a pyramid that decimates
// costs, on top of that, the strip it crops and half of what is left. on a
// full frame none of that is felt; on a box drawn over one sleeve it is the
// whole budget, and the ladder used to run out while the texture was still
// ahead of it, which reads back as a texture that is smaller than it is. so
// the two economies are separated: decimate while decimating is free, and
// after that keep the pixels and climb by doubling the ladder itself. that is
// what lets a 24-pixel box be measured at all, and what keeps a 120-pixel one
// honest about texture four times coarser than it could previously report.
//
// the whole thing runs on log2 luminance, which is the space the module's own
// detail extraction works in, so the measurement sees exactly the signal that
// will be boosted -- including the shadow-noise suppression from the noise
// bias slider, since it is measured on the same biased luminance buffer.

#define CT_SCALES_PER_OCTAVE 3    // DoG bands per octave of the ladder
#define CT_SIGMA_BASE 1.2f        // finest sigma of the ladder, in analysis pixels
#define CT_MAX_OCTAVES 12
#define CT_MAX_BANDS (CT_MAX_OCTAVES * CT_SCALES_PER_OCTAVE)
#define CT_KERNEL_RADIUS_MAX 32
// smallest interior a level may still be measured on, per axis
#define CT_MIN_INTERIOR ((size_t)8)
// below this much detail there is nothing in the area worth enhancing and so
// nothing to size: 0.008 EV rms is half a percent of luminance, and even at
// this module's largest gain it stays under three percent, which is invisible.
// clear sky and out-of-focus background sit well below it; the grain of dry
// asphalt, about the faintest thing anyone would pick deliberately, sits
// comfortably above.
#define CT_FLAT_RMS_EV 0.008
#define CT_FLAT_ENERGY (CT_FLAT_RMS_EV * CT_FLAT_RMS_EV)
// grid resolution of the model fit's texture size, per octave
#define CT_FIT_STEPS_PER_OCTAVE 8.0
// the fit's other grid: the self-similar floor as a fraction of the hump's
// height, scanned over 2^-CT_FIT_RATIO_FLOOR .. 2^(STEPS - FLOOR)
#define CT_FIT_RATIO_STEPS 16
#define CT_FIT_RATIO_FLOOR 12.0
// and its third: how many hump shapes, from smoothed noise to a single
// wavelength, and what a narrower one has to improve the residual by to be
// believed. see _fit_texture_scale()
#define CT_FIT_SHAPES 7
#define CT_FIT_SHAPE_COST 2.0
// rungs this far below the peak are left out of the fit: it is the lowest
// floor the model can put under its hump, so no candidate comes near them
#define CT_ENERGY_FLOOR exp2(-CT_FIT_RATIO_FLOOR)
// how far an idealized hump is expected to sit from a real texture's ladder,
// as a fraction. it is the floor under every rung's error bar: past a couple
// of hundred independent samples a rung stops getting more trustworthy, so
// extra pixels stop buying it extra weight.
#define CT_MODEL_ERROR 0.15
// what the fit needs to be worth trusting, and so what decides the smallest
// area that can be measured at all. the hump is located by its flanks, so what
// matters is the *range* of sizes the ladder covers rather than how many rungs
// it took to cover them: one full octave, plus enough rungs to outnumber the
// model's three parameters. together these put the floor at 24 pixels on the
// short axis.
#define CT_MIN_SPAN 2.0
#define CT_MIN_BANDS 4
// sigma of the base level's filter per pixel of picked texture wavelength,
// sqrt(ln 4 / 2) / pi: see _detail_level_for_wavelength()
#define CT_SIGMA_PER_WAVELENGTH 0.265

// the rectangle an area picker asked us to measure, inside the single-channel
// luminance buffer process() has already built for its own use.
typedef struct _ct_region_t
{
  const float *lum;      // start of the buffer, one float per pixel
  size_t stride;         // buffer width, in pixels
  size_t x0, y0;         // region origin within the buffer
  size_t width, height;  // region size
} _ct_region_t;

static int _gauss_kernel(const float sigma, float *const restrict kern)
{
  const int r = MIN((int)ceilf(3.0f * sigma), CT_KERNEL_RADIUS_MAX);
  float sum = 0.0f;
  for(int i = -r; i <= r; i++)
  {
    const float w = expf(-0.5f * (float)(i * i) / (sigma * sigma));
    kern[i + r] = w;
    sum += w;
  }
  for(int i = 0; i < 2 * r + 1; i++) kern[i] /= sum;
  return r;
}

// whole-sample symmetric reflection: ... 2 1 0 1 2 ... rather than the usual
// edge replication. this matters more than it looks. replication continues a
// texture with a flat plateau, which is a structure the picture does not
// contain: the two rungs of a DoG resolve that plateau differently and the
// band picks up energy that isn't there, biasing every level's border. a
// mirrored texture is still a texture with the same statistics, so the bias
// is second order and a modest margin is enough to absorb what remains.
static inline int _mirror(int x, const int n)
{
  if(n < 2) return 0;
  const int period = 2 * n - 2;
  x = x % period;
  if(x < 0) x += period;
  return (x < n) ? x : period - x;
}

// the sigma of ladder rung s, in the pixels of the level it is measured on
static inline double _rung_sigma(const double unit, const int s)
{
  return unit * exp2((double)s / CT_SCALES_PER_OCTAVE);
}

// how far the mirrored border reaches into each rung, in that level's own
// pixels: the strip that has to be dropped from the energy sums, and from the
// top rung before it is handed down to the next octave.
//
// this is the kernel radius of the single blur that produces the rung from its
// octave's base image, which is the whole reason each rung is blurred straight
// from that base rather than from the rung below it. a chain of blurs reaches
// as far as the *sum* of its radii -- radii add where sigmas combine in
// quadrature -- and on a small picked area that sum is most of what there is
// to measure. going back to the base each time costs a few more kernel taps
// and buys back roughly a third of the usable width.
//
// so this is the reach from the level's *base*, and it is the reach from the
// picked area itself only where the two coincide: on the first octave, and on
// every octave after a decimation, which crops the reached strip away. a
// ladder climbing in place (see _measure_detail_scale) inherits its base's
// reach uncounted, and a couple of pixels per side of already-mirrored texture
// leak back into its sums. that is deliberate. mirroring is exact under
// composition -- symmetric reflection commutes with symmetric convolution, so
// the level is the honest blur of the mirror-extended area rather than
// anything corrupted -- and what remains is the second-order bias of measuring
// a locally even field, worth two or three hundredths of an octave where
// counting the inherited reach costs three or four tenths in lost ladder.
//
// radii are computed from the same _gauss_kernel() the blurs themselves use,
// so they cannot drift away from them.
static void _ladder_radii(const double unit,
                          const double base_sigma,
                          int *const restrict radii)
{
  float kern[2 * CT_KERNEL_RADIUS_MAX + 1];

  for(int s = 0; s <= CT_SCALES_PER_OCTAVE; s++)
  {
    const double sigma = _rung_sigma(unit, s);
    const double var = sigma * sigma - base_sigma * base_sigma;
    radii[s] = var > 0.0 ? _gauss_kernel((float)sqrt(var), kern) : 0;
  }
}

// separable Gaussian with mirrored borders. sigma is bounded here -- a level
// climbs at most one octave above its own base, and a ladder that has to climb
// in place instead of decimating (see _measure_detail_scale) is stopped once
// its kernel reaches CT_KERNEL_RADIUS_MAX -- so a short explicit kernel is
// both exact and cheap.
static void _gauss_blur(const float *const restrict src,
                        float *const restrict dst,
                        float *const restrict tmp,
                        const size_t width,
                        const size_t height,
                        const float sigma)
{
  float kern[2 * CT_KERNEL_RADIUS_MAX + 1];
  const int r = _gauss_kernel(sigma, kern);

  // the horizontal pass needs a wrap decision per tap, so it is split into
  // the two borders, where _mirror() earns its integer division, and the
  // interior, where by construction no tap can leave the row. the vertical
  // pass below needs no such treatment: it hoists the row pointer out of the
  // inner loop already, so it mirrors once per row and tap rather than once
  // per pixel and tap.
  const size_t edge = MIN((size_t)r, width);
  const size_t inner_end = (width > (size_t)r) ? width - (size_t)r : edge;

  DT_OMP_FOR()
  for(size_t j = 0; j < height; j++)
  {
    const float *const row = src + j * width;
    float *const out = tmp + j * width;

    for(size_t i = 0; i < edge; i++)
    {
      float acc = 0.0f;
      for(int t = -r; t <= r; t++)
        acc += kern[t + r] * row[_mirror((int)i + t, (int)width)];
      out[i] = acc;
    }
    for(size_t i = edge; i < inner_end; i++)
    {
      float acc = 0.0f;
      for(int t = -r; t <= r; t++)
        acc += kern[t + r] * row[i + t];
      out[i] = acc;
    }
    for(size_t i = inner_end; i < width; i++)
    {
      float acc = 0.0f;
      for(int t = -r; t <= r; t++)
        acc += kern[t + r] * row[_mirror((int)i + t, (int)width)];
      out[i] = acc;
    }
  }

  DT_OMP_FOR()
  for(size_t j = 0; j < height; j++)
  {
    float *const out = dst + j * width;
    memset(out, 0, width * sizeof(float));
    for(int t = -r; t <= r; t++)
    {
      const float *const row = tmp + (size_t)_mirror((int)j + t, (int)height) * width;
      const float weight = kern[t + r];
      for(size_t i = 0; i < width; i++) out[i] += weight * row[i];
    }
  }
}

// produce ladder rung s from the octave's base image
static void _ladder_rung(const float *const restrict base,
                         float *const restrict dst,
                         float *const restrict scratch,
                         const size_t width,
                         const size_t height,
                         const double unit,
                         const double base_sigma,
                         const int s)
{
  const double sigma = _rung_sigma(unit, s);
  const double var = sigma * sigma - base_sigma * base_sigma;

  if(var > 0.0)
    _gauss_blur(base, dst, scratch, width, height, (float)sqrt(var));
  else
    memcpy(dst, base, width * height * sizeof(float));  // already there
}

// mean squared difference of two neighbouring rungs, over the interior only
static double _band_energy(const float *const restrict a,
                           const float *const restrict b,
                           const size_t width,
                           const size_t height,
                           const size_t margin)
{
  const size_t iw = width - 2 * margin;
  const size_t ih = height - 2 * margin;
  double sum = 0.0;

  DT_OMP_FOR(reduction(+ : sum))
  for(size_t j = margin; j < height - margin; j++)
  {
    for(size_t i = margin; i < width - margin; i++)
    {
      const double d = (double)a[j * width + i] - (double)b[j * width + i];
      sum += d * d;
    }
  }

  return sum / (double)(iw * ih);
}

// plain subsampling by two, of the interior only. the source has just been
// blurred to twice the ladder's base sigma, which puts the new grid's Nyquist
// frequency about four sigma out, so there is nothing left up there to alias.
//
// dropping the reached border here rather than carrying it along is what keeps
// the pyramid honest. whatever border bias a level has left, passing it down would
// halve it and then have the next octave's own blurs widen it again -- a
// recurrence that settles well inside the interior the energies are summed
// over, so the first band of each octave comes out inflated and the ladder
// develops a sawtooth that swamps the peak it is supposed to reveal. cropping
// makes every octave start clean instead, at the cost of that reach in pixels
// per side per octave.
static void _decimate2_interior(const float *const restrict src,
                                const size_t width,
                                const size_t margin,
                                const size_t new_width,
                                const size_t new_height,
                                float *const restrict dst)
{
  DT_OMP_FOR()
  for(size_t j = 0; j < new_height; j++)
    for(size_t i = 0; i < new_width; i++)
      dst[j * new_width + i] = src[(margin + 2 * j) * width + margin + 2 * i];
}

// the size the ladder is best explained by, as a wavelength in the pixels the
// ladder was measured in, or 0 if it does not describe a texture at all.
//
// the argmax is a hopeless estimator here and it is worth being explicit about
// why: the normalized-Laplacian curve of a texture with a characteristic size
// is extremely broad -- an octave either side of its peak it has only fallen
// by about a sixth -- so a few percent of sampling noise on one rung walks the
// argmax a whole octave, and in practice it does, constantly. what actually
// locates the size is not the flat top but the two flanks, which are steep
// (the energy climbs as t^2 below the peak and falls as 1/t above it) and span
// decades. so fit the whole curve's shape, and fit it in log energy, where
// those decades carry their proper weight and each rung's roughly constant
// *relative* error becomes a constant absolute one.
//
// the shape is available in closed form for the simplest thing that counts as
// "texture of a size": white noise smoothed to sigma_t, whose spectrum is
// exp(-4 pi^2 f^2 sigma_t^2). integrating the normalized-Laplacian response
// against it gives A * t^2 / (t + tau)^3 with tau = sigma_t^2, a single hump
// peaking at t = 2 tau, whose height turns out to depend only on the texture's
// contrast and not on its size -- so two textures of equal contrast and
// different size compete on equal terms. anything self-similar underneath --
// the 1/f^2 part of the picture, which is most of it -- contributes a constant
// instead, which is precisely what the gamma = 1 normalization was chosen to
// arrange.
//
// smoothed noise still holds every frequency below its size, and that is what
// makes its hump fall as slowly as 1/t. a band-limited texture (a grating, a
// weave, a regular pattern of leaves) has nothing below its size, so its
// curve falls off a cliff past the peak, and the slow hump can only follow
// that cliff by moving finer: it read a 16 px grating as 10 px and an 8 px one
// at the bottom of the grid. so the hump is one of a family. read as a
// distribution of k^2, the smoothed noise's spectrum is exponential with mean
// 1 / tau; a gamma distribution of the same mean and shape nu gives
//
//   t^2 / (1 + t / (nu tau))^(nu + 2),
//
// which is the smoothed noise at nu = 1 and t^2 exp(-t / tau), a single
// wavelength, as nu grows without bound. every member peaks at t = 2 tau, so
// the wavelength a fit stands for does not depend on which member it chose.
//
// that leaves four parameters: the hump's size tau, its shape nu, its height,
// and the floor under it. only the first one matters to the answer, and in log
// energy the height is a pure vertical offset, solved in closed form by a
// mean. so scan the other three over a grid and take the triple with the
// smallest residual.
//
// the rungs are not equally trustworthy -- one measured on the last, nearly
// exhausted level of a small area rests on a handful of independent samples
// where one from the full width rests on thousands -- so every sum below is
// weighted by how many samples the rung actually had.
static double _fit_texture_scale(const double *const restrict sigmas,
                                 const double *const restrict energies,
                                 const double *const restrict weights,
                                 const int nbands)
{
  // the smallest area that can be measured at all covers exactly one octave,
  // so this comparison is met on the nose there and is given a rounding's
  // worth of slack rather than being left to turn on an ulp.
  if(nbands < CT_MIN_BANDS
     || sigmas[nbands - 1] < CT_MIN_SPAN * sigmas[0] * (1.0 - 1e-9))
    return 0.0;

  double peak_e = 0.0;
  for(int i = 0; i < nbands; i++)
    peak_e = fmax(peak_e, energies[i]);

  // nothing there at any scale: a blank sky, a blown highlight, a black frame
  if(peak_e <= CT_FLAT_ENERGY) return 0.0;

  // a rung that has fallen this far below the peak is left out rather than
  // clipped. a band-limited texture (a grating, a woven fabric) empties every
  // rung above its own size, and clipped to a floor no candidate can reach,
  // those rungs dominated the log residual: the seven of a 16 px grating
  // dragged the fit down to the finest size the grid has. the clipped value
  // only keeps the log finite.
  double y[CT_MAX_BANDS], w[CT_MAX_BANDS];
  double n = 0.0;
  for(int i = 0; i < nbands; i++)
  {
    const gboolean empty = energies[i] < peak_e * CT_ENERGY_FLOOR;
    y[i] = log(fmax(energies[i], peak_e * CT_ENERGY_FLOOR));
    w[i] = empty ? 0.0 : weights[i];
    n += w[i];
  }

  // candidate texture sizes: from half the finest rung to the coarsest one.
  // the top of that range puts the hump's peak just past the end of the
  // ladder, which is as far as the rising flank alone can honestly be pushed.
  // the rising flank is t^2 for every shape, though, so a narrower one is only
  // offered where half an octave of its falling flank is on the ladder: past
  // that it could only latch onto the uptick the last, sparsely sampled rungs
  // of a 1/f background often show, and a 2 px texture on a preview read as
  // 270 px that way.
  const double lo = sigmas[0] * 0.5;
  const double hi = sigmas[nbands - 1];
  const double hi_narrow = sigmas[nbands - 1] * 0.5;
  const int steps = MAX((int)(CT_FIT_STEPS_PER_OCTAVE * log2(hi / lo)), 1);

  // the best fit of the smoothed noise, and of any narrower shape
  double best_residual[2] = { DBL_MAX, DBL_MAX };
  double best_sigma_t[2] = { 0.0, 0.0 };

  for(int v = 0; v < CT_FIT_SHAPES; v++)
  {
    // nu = 1, 2, 4 ... and, last, nu = 0 for the single wavelength
    const double nu = v < CT_FIT_SHAPES - 1 ? exp2((double)v) : 0.0;
    const int narrow = v > 0;

    for(int q = 0; q <= steps; q++)
    {
      const double sigma_t = lo * exp2((double)q / CT_FIT_STEPS_PER_OCTAVE);
      if(narrow && sigma_t > hi_narrow) break;
      const double tau = sigma_t * sigma_t;

      double shape[CT_MAX_BANDS];
      for(int i = 0; i < nbands; i++)
      {
        // the hump, scaled to unit height so that the ratio scanned below is
        // directly the floor's height as a fraction of the hump's
        const double x = sigmas[i] * sigmas[i] / tau;
        const double fall = nu > 0.0
          ? (nu + 2.0) * (log1p(x / nu) - log1p(2.0 / nu))
          : x - 2.0;
        shape[i] = exp(2.0 * log(0.5 * x) - fall);
      }

      for(int m = 0; m <= CT_FIT_RATIO_STEPS; m++)
      {
        const double ratio = exp2((double)m - CT_FIT_RATIO_FLOOR);

        double model[CT_MAX_BANDS];
        double offset = 0.0;
        for(int i = 0; i < nbands; i++)
        {
          model[i] = log(shape[i] + ratio);
          offset += w[i] * (y[i] - model[i]);
        }
        offset /= n;  // the hump's height, in closed form

        double residual = 0.0;
        for(int i = 0; i < nbands; i++)
        {
          const double d = y[i] - model[i] - offset;
          residual += w[i] * d * d;
        }

        if(residual < best_residual[narrow])
        {
          best_residual[narrow] = residual;
          best_sigma_t[narrow] = sigma_t;
        }
      }
    }
  }

  // a model with one more parameter always fits a little better, and on the
  // ragged ladder of a 1/f background the narrow shapes win by half a unit
  // for no reason but that. the weights make the residual a chi-square, so
  // charge the shape what an information criterion charges a parameter. a
  // grating clears that by hundreds.
  const int narrow = best_residual[1] + CT_FIT_SHAPE_COST < best_residual[0];

  if(best_sigma_t[narrow] <= 0.0) return 0.0;

  // note what happens when the area is self-similar -- dry grass, sand, plain
  // sensor noise -- and has no one size at all: the ladder comes out flat, no
  // position of the hump explains it better than any other, and the fit
  // settles at the fine end of the grid because that is where the hump's own
  // rising flank is shortest and disturbs the flat fit least. reporting the
  // finest measurable size for such an area is the right answer anyway: it is
  // the setting that boosts the texture without reaching up into structure
  // that isn't there, and it is the one that cannot produce halos.

  // the hump peaks at t = 2 tau, i.e. at sigma = sqrt(2) * sigma_t, and the
  // normalized Laplacian of a sinusoid of wavelength L peaks at
  // sigma = L / (pi * sqrt(2)) -- so the wavelength this stands for is simply
  // 2 * pi * sigma_t.
  return 2.0 * M_PI * best_sigma_t[narrow];
}

// returns the dominant texture wavelength over the region, in pixels of the
// buffer it was measured on; 0 if there is nothing measurable there, and a
// negative value if it could not get the memory to look.
static double _measure_detail_scale(const _ct_region_t *const region)
{
  const size_t w0 = region->width, h0 = region->height;
  const size_t npixels = w0 * h0;

  {
    // the finest band of the first octave is the least this can possibly do
    int radii[CT_SCALES_PER_OCTAVE + 1];
    _ladder_radii(CT_SIGMA_BASE, 0.0, radii);
    const size_t smallest = 2 * (size_t)radii[1] + CT_MIN_INTERIOR;
    if(w0 < smallest || h0 < smallest) return 0.0;
  }

  // the first three are handed around between the roles below, so they are
  // left unqualified: at any moment they still name three distinct buffers.
  float *base = dt_alloc_align_float(npixels);
  float *buf_lo = dt_alloc_align_float(npixels);
  float *buf_hi = dt_alloc_align_float(npixels);
  float *const restrict scratch = dt_alloc_align_float(npixels);
  if(!base || !buf_lo || !buf_hi || !scratch)
  {
    dt_free_align(base);
    dt_free_align(buf_lo);
    dt_free_align(buf_hi);
    dt_free_align(scratch);
    return -1.0;
  }

  // the module boosts differences of log2 luminance, so that is what has to be
  // measured. the buffer handed in is compute_luminance()'s output: already
  // log2, and already carrying the noise bias, exactly as extract_details()
  // sees it.
  const float *const restrict lum = region->lum;
  const size_t stride = region->stride;
  const size_t x0 = region->x0, y0 = region->y0;

  double mean_ev = 0.0;

  DT_OMP_FOR(reduction(+ : mean_ev))
  for(size_t j = 0; j < h0; j++)
  {
    float *const out = base + j * w0;
    const float *const row = lum + (y0 + j) * stride + x0;
    double rowsum = 0.0;
    for(size_t i = 0; i < w0; i++)
    {
      out[i] = row[i];
      rowsum += out[i];
    }
    mean_ev += rowsum;
  }
  mean_ev /= (double)npixels;

  // subtract the area's own level. everything downstream is a difference of
  // blurs and so ignores this offset mathematically -- but not numerically:
  // the bands being measured are a few thousandths of an EV riding on an
  // absolute level that is wherever the exposure happens to put it, and
  // leaving it in makes the answer depend on that exposure through float
  // rounding alone. centering pins the working range around zero and makes
  // the measurement exactly invariant to how the image is exposed.
  const float offset = (float)mean_ev;

  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
    base[k] -= offset;

  double sigmas[CT_MAX_BANDS], energies[CT_MAX_BANDS], weights[CT_MAX_BANDS];
  int nbands = 0;
  size_t cw = w0, ch = h0;

  // the ladder's base sigma in the *current buffer's* pixels, and how many
  // level-0 pixels one of those covers. decimating leaves the first unchanged
  // and doubles the second; climbing without decimating does the opposite.
  double unit = CT_SIGMA_BASE;
  double step = 1.0;
  gboolean base_is_raw = TRUE;

  for(int octave = 0; octave < CT_MAX_OCTAVES; octave++)
  {
    // octave zero's base is the raw region, so its rungs carry the whole blur
    // up from nothing; afterwards the base always arrives at exactly `unit`.
    const double base_sigma = base_is_raw ? 0.0 : unit;

    int radii[CT_SCALES_PER_OCTAVE + 1];
    _ladder_radii(unit, base_sigma, radii);

    float *lo = buf_lo, *hi = buf_hi;
    _ladder_rung(base, lo, scratch, cw, ch, unit, base_sigma, 0);

    int produced = 0;
    for(int s = 0; s < CT_SCALES_PER_OCTAVE; s++)
    {
      // a band is bounded by the coarser of its two rungs. the radii grow
      // with s, so once one band does not fit, neither does any above it.
      const size_t margin = (size_t)radii[s + 1];
      if(radii[s + 1] >= CT_KERNEL_RADIUS_MAX
         || cw < 2 * margin + CT_MIN_INTERIOR
         || ch < 2 * margin + CT_MIN_INTERIOR)
        break;

      _ladder_rung(base, hi, scratch, cw, ch, unit, base_sigma, s + 1);

      energies[nbands] = _band_energy(lo, hi, cw, ch, margin);
      // the DoG's own peak frequency sits within a percent of the one the
      // geometric mean of its two sigmas predicts, so label the band with that
      // and carry it back to level-0 pixels.
      const double sigma_here = sqrt(_rung_sigma(unit, s) * _rung_sigma(unit, s + 1));
      sigmas[nbands] = sigma_here * step;

      // and how much this rung is worth to the fit, as one over the variance
      // its log carries.
      //
      // one part of that is sampling: a mean of squares over n independent
      // samples has a relative variance of 2/n, and the samples of a band stop
      // being independent about sigma pixels apart, so the interior it was
      // summed over is worth roughly its area divided by sigma squared.
      //
      // the other part does not shrink with n at all. the hump being fitted is
      // an idealization, and a real texture departs from it by some percent no
      // matter how many pixels are averaged. without that floor the weights
      // span two orders of magnitude across a deep pyramid -- each octave has
      // four times fewer samples than the one below -- and the fine rungs
      // drown out the coarse flank entirely, which is precisely the half of
      // the curve that says a texture is large.
      const double interior = (double)(cw - 2 * margin) * (double)(ch - 2 * margin);
      const double samples = fmax(interior / (sigma_here * sigma_here), 1.0);
      weights[nbands] =
        1.0 / (CT_MODEL_ERROR * CT_MODEL_ERROR + 2.0 / samples);
      nbands++;
      produced++;

      float *const swap = lo; lo = hi; hi = swap;
    }

    // the ladder is bounded by the *region*: a small picked area cannot show
    // that the texture keeps growing past its own edge, so it saturates at a
    // finer answer. picking large is what makes a coarse answer available.
    // stop as soon as an octave cannot be completed -- without its top rung
    // there is nothing to carry forward.
    if(produced < CT_SCALES_PER_OCTAVE) break;

    // lo now holds the rung at twice the base sigma, which is the next
    // octave's base image either way. the only question is how to get there.
    const size_t crop = (size_t)radii[CT_SCALES_PER_OCTAVE];
    const size_t nw = cw > 2 * crop ? (cw - 2 * crop) / 2 : 0;
    const size_t nh = ch > 2 * crop ? (ch - 2 * crop) / 2 : 0;

    // what the child would need to be worth having: enough room for its
    // *coarsest* band, not just its finest. handing down a level that dies
    // half way through its octave is worse than not decimating at all.
    int child_radii[CT_SCALES_PER_OCTAVE + 1];
    _ladder_radii(unit, unit, child_radii);
    const size_t child_min =
      2 * (size_t)child_radii[CT_SCALES_PER_OCTAVE] + CT_MIN_INTERIOR;

    if(nw >= child_min && nh >= child_min)
    {
      // decimating is what keeps this linear in the area, and on anything of
      // a decent size it is free: the image is already blurred to twice the
      // base sigma, so its Nyquist frequency is four sigma out and there is
      // nothing left up there to alias.
      _decimate2_interior(lo, cw, crop, nw, nh, base);
      cw = nw;
      ch = nh;
      step *= 2.0;
    }
    else
    {
      // but on a small area it is ruinous -- the crop and the halving together
      // are the difference between another octave of ladder and none -- and
      // the speed it buys is worth nothing there anyway. so keep the pixels
      // and climb by doubling the ladder itself instead. the rungs get wider
      // kernels and the borders reach further, which is what eventually stops
      // this, but it stops one or two octaves later than decimating would.
      float *const previous = base;
      if(lo == buf_lo) { base = buf_lo; buf_lo = previous; }
      else             { base = buf_hi; buf_hi = previous; }
      unit *= 2.0;
    }

    base_is_raw = FALSE;
  }

  dt_free_align(base);
  dt_free_align(buf_lo);
  dt_free_align(buf_hi);
  dt_free_align(scratch);

  return _fit_texture_scale(sigmas, energies, weights, nbands);
}

// the base detail level for a texture of the given wavelength, unclamped.
// frame_size is the long edge of the frame the wavelength was measured on, in
// the same pixels, so only their ratio matters and a preview measurement
// carries over to full resolution unchanged.
//
// the base level filters with sigma = SIZE_TO_SIGMA * frame_size * 2^-level,
// and since process() runs the pyramid fine to coarse, the base layer ends up
// blurred by sqrt(4/3) times that. the level has to take the texture out of
// the base while leaving structure an octave coarser in it. for a gaussian
// the boost of the one minus that of the other, exp(-c / 4) - exp(-c) with
// c = 2 pi^2 * 4/3 * (sigma / L)^2, peaks at sigma = L * sqrt(ln 4 / 2) / pi.
// on the module's own filter the optimum moves from 0.22 L for faint texture
// to 0.31 L for 0.4 EV rms texture or a halo control of +3, and this sigma
// stays within 4% of the best separation over that range. it leaves 13-31%
// of the texture in the base and 54-65% of the structure an octave coarser.
static double _detail_level_for_wavelength(const double wavelength,
                                           const double frame_size)
{
  return log2(SIZE_TO_SIGMA * frame_size / (CT_SIGMA_PER_WAVELENGTH * wavelength));
}

// Compute the greyscale log luminance from linear rgb input
__DT_CLONE_TARGETS__
static inline void compute_luminance(const float *const restrict linear_rgb,
                                      float *const restrict log_luminance,
                                      const dt_iop_roi_t *const roi_in,
                                      const float noise_bias)
{
  const size_t width = (size_t)roi_in->width;
  const size_t height = (size_t)roi_in->height;
  const size_t npixels = width * height;

  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    float rgb_square_sum = 0.0f;
    for_three_channels(c)
    {
      const float channel_value = linear_rgb[4 * k + c];
      rgb_square_sum += channel_value * channel_value;
    }
    const float rgb_norm = INVERSE_SQRT_3 * sqrtf(rgb_square_sum) + noise_bias;
    log_luminance[k] = log2f(fmaxf(rgb_norm, NORM_MIN));
  }
}

// Compute smoothed luminance mask using edge-aware filters
__DT_CLONE_TARGETS__
static inline void compute_mask(float *const restrict log_smoothed_luminance,
                                const dt_iop_roi_t *const roi_in,
                                const dt_iop_contrastntexture_data_t *const d,
                                const int pyramid_level)
{
  const size_t width = (size_t)roi_in->width;
  const size_t height = (size_t)roi_in->height;
  const float sigma = SIZE_TO_SIGMA * d->size_details[pyramid_level];

  fast_gaussian_guided_filter(log_smoothed_luminance, width, height,
                              sigma, d->feathering, d->midtones_pivot);
}

// Extract logarithmic high pass detail in log space (EV):
// How much brighter/darker is this pixel compared to the smooth version.
// The caller supplies the smoothed luminance in linear space too, as it needs it as well.
__DT_CLONE_TARGETS__
static inline float extract_details(const float log_luminance_pixel,
                                    const float log_luminance_smoothed,
                                    const float smoothed_luminance,
                                    const float noise_power)
{
  const float combined_power = smoothed_luminance * smoothed_luminance;
  const float wiener_gain = fmaxf(combined_power - noise_power, 0.0f) / fmaxf(combined_power, NORM_MIN);
  return wiener_gain * fmaxf(fminf(log_luminance_pixel - log_luminance_smoothed, 5.0f), -5.0f);
}

// Squared cosine/sine crossfade weight of a given band (coarse/medium/fine) at a pyramid level
static inline float band_weight(const dt_iop_contrastntexture_details_display_t band,
                                const float pyramid_level,
                                const float max_pyramid_level)
{
  // with no room for a crossfade (max_pyramid_level <= 0) every level is at or beyond
  // the fine end, so avoid the division and give the fine band full weight
  float t = max_pyramid_level > 0.0f ? pyramid_level / max_pyramid_level - 0.5f : 0.5f;
  t = fmaxf(fminf(t, 0.5f), -0.5f);

  float weight = 0.0f;
  switch(band)
  {
    case DT_LC_MASK_COARSE: weight = t < 0.0f ? sinf(M_PI_F * t) : 0.0f; break;
    case DT_LC_MASK_MEDIUM: weight = cosf(M_PI_F * t); break;
    case DT_LC_MASK_FINE: weight = t >= 0.0f ? sinf(M_PI_F * t) : 0.0f; break;
    default: weight = 0.0f; break;
  }
  return weight * weight;
}

// The pyramid level where the detail size == MINIMUM_SIZE for a full resolution image, i.e. where the
// "fine" band reaches 100%. It is independent of the preview scale, so the band weights match
// between the preview and the full pipe.
static inline float max_pyramid_level_for(const float max_image_size,
                                          const float base_detail_level)
{
  return log2f(max_image_size) - log2f(MINIMUM_SIZE) - base_detail_level;
}

// Apply shadow and highlight enhancement
// Different slopes for shadows and highlights, with a smooth transition in the midtones
__DT_CLONE_TARGETS__
static inline float apply_shadows_highlights(const float log_luminance_lowpass,
                                             const dt_iop_contrastntexture_data_t *const d)
{
  const float slope_shadows = d->slope_shadows;
  const float slope_highlights = d->slope_highlights;
  const float midtones_width = d->midtones_width;
  const float a0 = d->midtones_polynomial[0];
  const float a1 = d->midtones_polynomial[1];
  const float a2 = d->midtones_polynomial[2];
  const float pivot_offset = d->midtones_pivot;

  float correction_ev = 0.0f;
  // Low pass correction for shadows and highlights
  const float normalized_ev = log_luminance_lowpass - pivot_offset;
  if(normalized_ev <= -midtones_width)
    correction_ev += slope_shadows * normalized_ev;
  else if(normalized_ev >= midtones_width)
    correction_ev += slope_highlights * normalized_ev;
  else
  {
    const float shifted_ev = normalized_ev + midtones_width; // Shift to [0, 2*midtones_width] for polynomial evaluation
    correction_ev += (a0 + a1 * shifted_ev + a2 * shifted_ev * shifted_ev);
  }
  return correction_ev - normalized_ev; // It is the difference from the identity line that matters for correction
}

/*
 Display the detail mask (difference between pixel and smoothed luminance)
 Output is a grayscale image normalized to [0, 1] where:
 - 0.5 = no local detail (pixel matches neighborhood)
 - < 0.5 = pixel darker than neighborhood
 - > 0.5 = pixel brighter than neighborhood
 */
__DT_CLONE_TARGETS__
static inline void display_local_mask(const float *const restrict corrections,
                                      float *const restrict out,
                                      const dt_iop_roi_t *const roi_in)
{
  const size_t npixels = roi_in->width * roi_in->height;

  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    const float local_ev = corrections[k];

    // Detail in log space, mapped to [0, 1] for display
    // Detail range roughly [-2, +2] EV mapped to [0, 1]
    const float intensity = local_ev / sqrtf(local_ev * local_ev + 1.0f) * 0.5f + 0.5f; // Smooth mapping to [0, 1]

    // Set all RGB channels to the same intensity (grayscale)
    for_three_channels(c)
    {
      out[4 * k + c] = intensity;
    }
    // Full opacity
    out[4 * k + 3] = 1.0f;
  }
}

/*
 Display the final low pass filter result with a tint, i.e. the value fed into the
 shadows (blue) and highlights (yellow) control, mapped to linear [0, 1].
 */
__DT_CLONE_TARGETS__
static inline void display_lowpass_mask(const float *const restrict log_luminance_lowpass,
                                        float *const restrict out,
                                        const dt_iop_roi_t *const roi_in,
                                        const dt_iop_contrastntexture_data_t *const d)
{
  const size_t npixels = roi_in->width * roi_in->height;
  const float pivot_offset = d->noise_bias[0] + MIDDLE_GREY;

  const dt_aligned_pixel_t blue = {0.0f, 0.0f, 1.0f};
  const dt_aligned_pixel_t yellow = {1.0f, 1.0f, 0.0f};

  DT_OMP_FOR()
  for(size_t k = 0; k < npixels; k++)
  {
    // Low contrast sigmoid for the preview.
    const float linear_luminance = exp2f(log_luminance_lowpass[k]);
    const float display_intensity = linear_luminance / (pivot_offset + linear_luminance);
    float display_saturation = (display_intensity - 0.5f) * 2.0f;
    display_saturation *= display_saturation;

    for_three_channels(c)
    {
      if(display_intensity < 0.5f)
        out[4 * k + c] = display_intensity * ((1.0f - display_saturation) + display_saturation * blue[c]);
      else
        out[4 * k + c] = display_intensity * ((1.0f - display_saturation) + display_saturation * yellow[c]);
    }
    out[4 * k + 3] = 1.0f;
  }
}

// measure the area the picker was dragged over and hand the resulting detail
// level back to the GUI thread.
static void _auto_detail_level(dt_iop_module_t *self,
                               dt_iop_contrastntexture_gui_data_t *g,
                               const float *const restrict log_luminance,
                               const dt_iop_roi_t *const roi_in,
                               const dt_dev_pixelpipe_iop_t *const piece)
{
  // the picker hands back a mean over the area, which is of no use here -- we
  // need a scale-space ladder over the actual pixels -- so take the box it drew
  // and do the measuring ourselves. the region defaults to the whole frame,
  // which is also the fallback if the box cannot be mapped into this module's
  // coordinates.
  _ct_region_t region = { .lum = log_luminance,
                          .stride = roi_in->width,
                          .x0 = 0, .y0 = 0,
                          .width = roi_in->width,
                          .height = roi_in->height };

  const dt_colorpicker_sample_t *const sample =
    darktable.lib->proxy.colorpicker.primary_sample;
  int box[4];
  if(sample
     && sample->size == DT_LIB_COLORPICKER_SIZE_BOX
     && !dt_color_picker_box(self, roi_in, sample, PIXELPIPE_PICKER_INPUT, box))
  {
    region.x0 = box[0];
    region.y0 = box[1];
    region.width = box[2] - box[0];
    region.height = box[3] - box[1];
  }

  const double wavelength = _measure_detail_scale(&region);

  _ct_auto_result_t result = wavelength < 0.0 ? CT_AUTO_NO_MEMORY : CT_AUTO_NOTHING;
  float level = 0.0f;
  if(wavelength > 0.0)
  {
    // modify_roi_in() sizes the pyramid off max_size * roi->scale, the frame
    // in the pixels the wavelength was measured in. what the preview cannot
    // resolve is texture finer than a few of its own pixels, which is what
    // bounds the fine end of the answer. the slider's own range is applied
    // on commit.
    const double max_size = MAX(piece->iwidth, piece->iheight);
    const double scale = fmax((double)roi_in->scale, 1e-6);
    level = (float)CLAMP(_detail_level_for_wavelength(wavelength, max_size * scale), 1.0, 15.0);
    result = CT_AUTO_MEASURED;
  }

  dt_iop_gui_enter_critical_section(self);
  // only publish if this is still the pick we claimed. if a newer one arrived
  // while we were measuring it has already asked for its own preview pass, so
  // leave it armed and drop what we just computed rather than committing a
  // size for an area the user has moved on from; and if focus left the module
  // in the meantime, drop it as well.
  if(g->auto_state == CT_AUTO_MEASURING)
  {
    g->auto_detail_level = level;
    g->auto_result = result;
    g->auto_state = CT_AUTO_READY;
  }
  dt_iop_gui_leave_critical_section(self);
}

// a pick waiting for this pipe run to measure it. only the CPU path can serve
// one, since the measurement needs the luminance buffer on the host.
static gboolean _auto_pick_pending(dt_iop_module_t *self,
                                   const dt_iop_contrastntexture_gui_data_t *const g,
                                   const dt_dev_pixelpipe_iop_t *const piece)
{
  if(!g || !self->dev->gui_attached
     || !dt_pipe_is_preview(piece->pipe)
     || piece->pipe->tiling)
    return FALSE;

  dt_iop_gui_enter_critical_section(self);
  const gboolean pending = g->auto_state == CT_AUTO_REQUESTED;
  dt_iop_gui_leave_critical_section(self);
  return pending;
}

void process(dt_iop_module_t *self,
             dt_dev_pixelpipe_iop_t *piece,
             const void *const restrict ivoid,
             void *const restrict ovoid,
             const dt_iop_roi_t *const roi_in,
             const dt_iop_roi_t *const roi_out)
{
  const dt_iop_contrastntexture_data_t *const d = piece->data;
  dt_iop_contrastntexture_gui_data_t *const g = self->gui_data;

  // Validate input format
  if(!dt_iop_have_required_input_format(4, self, piece->colors,
                                        ivoid, ovoid, roi_in, roi_out))
    return;

  const float *const restrict in = (float *const)ivoid;
  float *const restrict out = (float *const)ovoid;

  const size_t npixels = roi_in->width * roi_in->height;
  float *restrict log_luminance_highpass = dt_alloc_align_float(npixels);
  float *restrict log_luminance_lowpass = dt_alloc_align_float(npixels);
  float *restrict corrections = dt_alloc_align_float(npixels);
    if(!log_luminance_lowpass ||
      !log_luminance_highpass ||
     !corrections)
  {
    dt_control_log(_("contrast and texture failed to allocate memory, check your RAM settings"));
    dt_free_align(log_luminance_highpass);
    dt_free_align(log_luminance_lowpass);
    dt_free_align(corrections);
    return;
  }

  // The actual gain per pyramid level is computed here in process() instead of
  // in commit params as it is affected by the display mask option.
  float gain_per_pyramid_level[MAX_ITERATIONS] = { 0.0f };

  // Display output
  dt_iop_contrastntexture_details_display_t details_display = DT_LC_MASK_OFF;
  gboolean display_mask = FALSE;
  if(self->dev->gui_attached && g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    details_display = g->details_display;
    display_mask = g->details_display != DT_LC_MASK_OFF
                   && dt_pipe_is_full(piece->pipe);
    dt_iop_gui_leave_critical_section(self);
  }

  if(display_mask)
  {
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
    // Preview the displayed band alone, at full strength, across all pyramid levels
    // (the lowpass preview does not use band weights, the final log_luminance_lowpass suffices)
    if(details_display != DT_LC_MASK_LAST)
    {
      for(int pyramid_level = 0; pyramid_level <= d->max_used_pyramid_level; pyramid_level++)
      {
        gain_per_pyramid_level[pyramid_level]
          = band_weight(details_display, pyramid_level, d->max_pyramid_level);
      }
    }
  }
  else
  {
    // Smoothly interpolate the 3 sliders (coarse/medium/fine) across all pyramid
    // levels using squared cosine/sine crossfade weights, so neighboring levels blend
    // instead of jumping discretely between the 3 gains.
    for(int pyramid_level = 0; pyramid_level <= d->max_used_pyramid_level; pyramid_level++)
    {
      for(int band = 0; band < DT_LC_MASK_LAST; band++)
      {
        gain_per_pyramid_level[pyramid_level]
          += d->gain_details[band] * band_weight(band, pyramid_level, d->max_pyramid_level);
      }
    }
  }

  const float max_noise_bias = d->noise_bias[d->max_used_pyramid_level];
  compute_luminance(in, log_luminance_lowpass, roi_in, max_noise_bias);

  // an area measurement needs to see a whole, contiguous frame, so skip it
  // while the pipe hands us one tile at a time -- the request simply stays
  // pending and is served by the next untiled preview run. it runs here, on
  // the biased log luminance, before the pyramid below overwrites it.
  if(_auto_pick_pending(self, g, piece))
  {
    // claim the pending pick before the slow part, so that a second drag
    // arriving mid-measurement stays armed instead of being overwritten
    dt_iop_gui_enter_critical_section(self);
    const gboolean claimed = g->auto_state == CT_AUTO_REQUESTED;
    if(claimed) g->auto_state = CT_AUTO_MEASURING;
    dt_iop_gui_leave_critical_section(self);

    if(claimed)
      _auto_detail_level(self, g, log_luminance_lowpass, roi_in, piece);
  }
  memset(corrections, 0, npixels * sizeof(float));

  for(int pyramid_level = d->max_used_pyramid_level; pyramid_level >= 0; pyramid_level--)
  {
    memcpy(log_luminance_highpass, log_luminance_lowpass, npixels * sizeof(float));
    compute_mask(log_luminance_lowpass, roi_in, d, pyramid_level);

    const float level_gain = gain_per_pyramid_level[pyramid_level];
    const float noise_power = d->noise_bias[pyramid_level] * d->noise_bias[pyramid_level];
    const float bias_diff = pyramid_level > 0
                            ? d->noise_bias[pyramid_level] - d->noise_bias[pyramid_level - 1]
                            : 0.0f;

    DT_OMP_FOR()
    for(size_t k = 0; k < npixels; k++)
    {
      const float smoothed_luminance = exp2f(log_luminance_lowpass[k]);

      // Details as the bandpass difference
      corrections[k] += level_gain * extract_details(log_luminance_highpass[k],
                                                     log_luminance_lowpass[k],
                                                     smoothed_luminance,
                                                     noise_power);

      // Reduce the noise bias to the next pyramid level
      if(pyramid_level > 0)
      {
        const float linear_luminance = smoothed_luminance - bias_diff;
        log_luminance_lowpass[k] = log2f(fmaxf(linear_luminance, NORM_MIN));
      }
    }
  }

  if(display_mask)
  {
    if(details_display == DT_LC_MASK_LAST)
      display_lowpass_mask(log_luminance_lowpass, out, roi_in, d);
    else
      display_local_mask(corrections, out, roi_in);
  }
  else
  {
    DT_OMP_FOR()
    for(size_t k = 0; k < npixels; k++)
    {
      // Low pass correction for shadows and highlights
      const float lowpass_correction = apply_shadows_highlights(log_luminance_lowpass[k], d);

      // Apply correction in linear space
      const float multiplier = exp2f(corrections[k] + lowpass_correction);
      for_three_channels(c)
        out[4 * k + c] = in[4 * k + c] * multiplier;
      out[4 * k + 3] = in[4 * k + 3];
    }
  }

  dt_free_align(log_luminance_highpass);
  dt_free_align(log_luminance_lowpass);
  dt_free_align(corrections);
}

void modify_roi_in(dt_iop_module_t *self,
                   dt_dev_pixelpipe_iop_t *piece,
                   const dt_iop_roi_t *roi_out,
                   dt_iop_roi_t *roi_in)
{
  dt_iop_contrastntexture_data_t *const d = piece->data;

  // Detail size in pixels of each pyramid level at the current scale
  const float max_size = (float)((piece->iwidth > piece->iheight) ? piece->iwidth : piece->iheight);
  for(int pyramid_level = 0; pyramid_level < MAX_ITERATIONS; pyramid_level++)
  {
    const float base_diameter = max_size * roi_in->scale;
    d->size_details[pyramid_level] = base_diameter * d->scale_details[pyramid_level];
  }

  // The last level, i.e. the top of the pyramid that still has a usable size, level 0 is always processed.
  d->max_used_pyramid_level = 0;
  for(int pyramid_level = 1; pyramid_level < MAX_ITERATIONS; pyramid_level++)
  {
    if(d->size_details[pyramid_level] < NYQUIST_SIZE) break;
    d->max_used_pyramid_level = pyramid_level;
  }
}

void commit_params(dt_iop_module_t *self,
                   dt_iop_params_t *p1,
                   dt_dev_pixelpipe_t *pipe,
                   dt_dev_pixelpipe_iop_t *piece)
{
  const dt_iop_contrastntexture_params_t *p = (dt_iop_contrastntexture_params_t *)p1;
  dt_iop_contrastntexture_data_t *d = piece->data;

  d->gain_details[DT_LC_MASK_COARSE] = p->gain_coarse;
  d->gain_details[DT_LC_MASK_MEDIUM] = p->gain_medium;
  d->gain_details[DT_LC_MASK_FINE] = p->gain_fine;

  // Log slope of shadows and highlights, .i.e. the power the modify them with.
  d->slope_shadows = powf(2.0f, -p->gain_shadows);
  d->slope_highlights = powf(2.0f, p->gain_highlights);

  // Quadratic polynomial for the midtones pivot transition.
  // First order smooth with aligned slopes at [0, 2*width]
  d->midtones_width = 0.3f;
  d->midtones_polynomial[0] = -d->slope_shadows * d->midtones_width;
  d->midtones_polynomial[1] = d->slope_shadows;
  d->midtones_polynomial[2] = (d->slope_highlights - d->slope_shadows) / (4.0f * d->midtones_width);

  const float max_piece_size = (float)((piece->iwidth > piece->iheight) ? piece->iwidth : piece->iheight);
  const float max_image_size = max_piece_size * piece->iscale;
  d->max_pyramid_level = max_pyramid_level_for(max_image_size, p->base_detail_level);

  // UI contrast scale is inverse logarithmic with 0 as 100% of image width.
  // Convert it to a linear scale for processing. Scales are separated by powers of 2 for each step in the UI.
  // The noise bias is reduced for each pyramid level.
  for(int pyramid_level = 0; pyramid_level < MAX_ITERATIONS; pyramid_level++)
  {
    d->scale_details[pyramid_level] = powf(2.0f, -p->base_detail_level - (float)pyramid_level);
    d->noise_bias[pyramid_level]
      = p->noise_bias * powf(2.0f, fminf((float)pyramid_level - d->max_pyramid_level, 0.0f));
  }
  // Pre-compute the midtones pivot based on the noise bias at the base pyramid level and the middle grey reference.
  d->midtones_pivot = log2f(d->noise_bias[0] + MIDDLE_GREY);

  // UI feathering is inverted (higher = stricter halo control).
  const float default_feathering = 0.2f;  // Base value based on Christian's experiments for a good balance of halo control and contrast boost at default settings.
  d->feathering = default_feathering * powf(2.0f, -p->halo_control);
}

// The default implementation sizes piece->data by params_size, which is only correct while the data struct
// is no larger than the params struct. Ours is not: dt_iop_contrast_data_t carries contrast_scale, feathering and
// radius_local in place of the params' detail_level and edge_protection, and one field more besides, so noise_bias
// would land past the end of the allocation, written by commit_params and then read back by process().
void init_pipe(dt_iop_module_t *self,
               dt_dev_pixelpipe_t *pipe,
               dt_dev_pixelpipe_iop_t *piece)
{
  piece->data = dt_calloc1_align_type(dt_iop_contrastntexture_data_t);
}

void cleanup_pipe(dt_iop_module_t *self,
                  dt_dev_pixelpipe_t *pipe,
                  dt_dev_pixelpipe_iop_t *piece)
{
  dt_free_align(piece->data);
  piece->data = NULL;
}

void tiling_callback(dt_iop_module_t *self,
                     dt_dev_pixelpipe_iop_t *piece,
                     const dt_iop_roi_t *roi_in,
                     const dt_iop_roi_t *roi_out,
                     dt_develop_tiling_t *tiling)
{
  // in and out plus the three grey full size buffers of process(). On the CPU,
  // fast_eigf_surface_blur() adds a full size mask and 4 channel averages. On
  // the GPU, the two grey buffers of process_cl() add the two channel moments
  // and the two temporary two channel buffers of their gaussian
  tiling->factor = 2.0f + 3.0f / 4.0f + 1.0f / 4.0f + 1.0f;
  tiling->factor_cl = 2.0f + 2.0f / 4.0f + 2.0f / 4.0f + 4.0f / 4.0f;
  tiling->maxbuf = 1.0f;
  tiling->maxbuf_cl = 1.0f;
  tiling->overhead = 0;
  tiling->overlap = 0;
  tiling->align = 1;
}

#ifdef HAVE_OPENCL
// fast_gaussian_guided_filter() of common/fast_gaussian_guided_filter.h, with
// the centered value and its square blurred as the two channels of one gaussian. The
// details kernel finishes the filter, so this leaves the blurred moments in
// dev_moments and dev_image untouched
static cl_int _gaussian_guided_filter_moments_cl(const int devid,
                                                 const dt_iop_contrastntexture_global_data_t *const gd,
                                                 cl_mem dev_image,
                                                 cl_mem dev_moments,
                                                 const int width,
                                                 const int height,
                                                 const float sigma,
                                                 const float center)
{
  cl_int err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_guided_filter_pack, width, height,
                 CLARG(dev_image), CLARG(dev_moments), CLARG(width), CLARG(height), CLARG(center));
  if(err != CL_SUCCESS) return err;

  // the CPU bounds the gaussian by the range of the values. A blur stays
  // within that range up to rounding, so wide bounds save a min/max
  // reduction here. The square keeps its lower bound of 0
  const float range = 1.0e9f;
  const float max[2] = { range, range };
  const float min[2] = { -range, 0.0f };
  dt_gaussian_cl_t *g = dt_gaussian_init_cl(devid, width, height, 2, max, min, sigma, 0);
  if(!g) return CL_MEM_OBJECT_ALLOCATION_FAILURE;
  err = dt_gaussian_blur_cl_buffer(g, dev_moments, dev_moments);
  dt_gaussian_free_cl(g);
  return err;
}

int process_cl(dt_iop_module_t *self,
               dt_dev_pixelpipe_iop_t *piece,
               cl_mem dev_in,
               cl_mem dev_out,
               const dt_iop_roi_t *const roi_in,
               const dt_iop_roi_t *const roi_out)
{
  const dt_iop_contrastntexture_data_t *const d = piece->data;
  const dt_iop_contrastntexture_global_data_t *const gd = self->global_data;
  dt_iop_contrastntexture_gui_data_t *const g = self->gui_data;

  if(piece->colors != 4) return DT_OPENCL_PROCESS_CL;

  // hand a preview run with a pick waiting over to process(), which measures
  // it. the pipe falls back to the CPU for this one module and run only.
  if(_auto_pick_pending(self, g, piece)) return DT_OPENCL_PROCESS_CL;

  const int devid = piece->pipe->devid;
  const int width = roi_in->width;
  const int height = roi_in->height;
  const size_t bsize = (size_t)width * height * sizeof(float);

  // the gains per pyramid level and the mask display, as in process()
  float gain_per_pyramid_level[MAX_ITERATIONS] = { 0.0f };
  dt_iop_contrastntexture_details_display_t details_display = DT_LC_MASK_OFF;
  gboolean display_mask = FALSE;
  if(self->dev->gui_attached && g && dt_pipe_is_full(piece->pipe))
  {
    dt_iop_gui_enter_critical_section(self);
    details_display = g->details_display;
    display_mask = g->details_display != DT_LC_MASK_OFF;
    dt_iop_gui_leave_critical_section(self);
  }

  if(display_mask)
  {
    piece->pipe->mask_display = DT_DEV_PIXELPIPE_DISPLAY_PASSTHRU;
    if(details_display != DT_LC_MASK_LAST)
      for(int pyramid_level = 0; pyramid_level <= d->max_used_pyramid_level; pyramid_level++)
        gain_per_pyramid_level[pyramid_level]
          = band_weight(details_display, pyramid_level, d->max_pyramid_level);
  }
  else
  {
    for(int pyramid_level = 0; pyramid_level <= d->max_used_pyramid_level; pyramid_level++)
      for(int band = 0; band < DT_LC_MASK_LAST; band++)
        gain_per_pyramid_level[pyramid_level]
          += d->gain_details[band] * band_weight(band, pyramid_level, d->max_pyramid_level);
  }

  cl_int err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
  cl_mem dev_lowpass = dt_opencl_alloc_device_buffer(devid, bsize);
  cl_mem dev_moments = dt_opencl_alloc_device_buffer(devid, 2 * bsize);
  cl_mem dev_corrections = dt_opencl_alloc_device_buffer(devid, bsize);
  if(!dev_lowpass || !dev_moments || !dev_corrections) goto error;

  const float max_noise_bias = d->noise_bias[d->max_used_pyramid_level];
  err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_luminance, width, height,
          CLARG(dev_in), CLARG(dev_lowpass), CLARG(width), CLARG(height), CLARG(max_noise_bias));
  if(err != CL_SUCCESS) goto error;

  for(int pyramid_level = d->max_used_pyramid_level; pyramid_level >= 0; pyramid_level--)
  {
    const float sigma = SIZE_TO_SIGMA * d->size_details[pyramid_level];
    err = _gaussian_guided_filter_moments_cl(devid, gd, dev_lowpass, dev_moments, width, height, sigma,
                                             d->midtones_pivot);
    if(err != CL_SUCCESS) goto error;

    const float gain = gain_per_pyramid_level[pyramid_level];
    const float noise_bias = d->noise_bias[pyramid_level];
    const float next_bias_step = pyramid_level > 0
                                 ? d->noise_bias[pyramid_level] - d->noise_bias[pyramid_level - 1]
                                 : 0.0f;
    // the first level starts the sum, so the corrections need no clearing
    const int accumulate = pyramid_level < d->max_used_pyramid_level;
    const int last_level = pyramid_level == 0;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_details, width, height,
            CLARG(dev_lowpass), CLARG(dev_moments), CLARG(dev_corrections),
            CLARG(width), CLARG(height), CLARG(d->feathering), CLARG(gain), CLARG(noise_bias),
            CLARG(next_bias_step), CLARG(accumulate), CLARG(last_level), CLARG(d->midtones_pivot));
    if(err != CL_SUCCESS) goto error;
  }

  if(display_mask && details_display == DT_LC_MASK_LAST)
  {
    const float pivot_offset = d->noise_bias[0] + MIDDLE_GREY;
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_display_lowpass, width, height,
            CLARG(dev_out), CLARG(dev_lowpass), CLARG(width), CLARG(height), CLARG(pivot_offset));
  }
  else if(display_mask)
  {
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_display_details, width, height,
            CLARG(dev_out), CLARG(dev_corrections), CLARG(width), CLARG(height));
  }
  else
  {
    const float polynomial[4] = { d->midtones_polynomial[0], d->midtones_polynomial[1],
                                  d->midtones_polynomial[2], 0.0f };
    err = dt_opencl_enqueue_kernel_2d_args(devid, gd->kernel_apply, width, height,
            CLARG(dev_in), CLARG(dev_out), CLARG(dev_lowpass), CLARG(dev_corrections),
            CLARG(width), CLARG(height), CLARG(d->slope_shadows), CLARG(d->slope_highlights),
            CLARG(d->midtones_width), CLFLARRAY(4, polynomial), CLARG(d->midtones_pivot));
  }

error:
  dt_opencl_release_mem_object(dev_corrections);
  dt_opencl_release_mem_object(dev_moments);
  dt_opencl_release_mem_object(dev_lowpass);
  return err;
}
#endif

void init_global(dt_iop_module_so_t *self)
{
  const int program = 46; // contrastntexture.cl, from programs.conf
  dt_iop_contrastntexture_global_data_t *gd = malloc(sizeof(dt_iop_contrastntexture_global_data_t));
  self->data = gd;
  gd->kernel_luminance = dt_opencl_create_kernel(program, "contrastntexture_luminance");
  gd->kernel_details = dt_opencl_create_kernel(program, "contrastntexture_details");
  gd->kernel_apply = dt_opencl_create_kernel(program, "contrastntexture_apply");
  gd->kernel_display_details = dt_opencl_create_kernel(program, "contrastntexture_display_details");
  gd->kernel_display_lowpass = dt_opencl_create_kernel(program, "contrastntexture_display_lowpass");
  gd->kernel_guided_filter_pack = dt_opencl_create_kernel(program, "contrastntexture_guided_filter_pack");
}

void cleanup_global(dt_iop_module_so_t *self)
{
  const dt_iop_contrastntexture_global_data_t *gd = self->data;
  dt_opencl_free_kernel(gd->kernel_luminance);
  dt_opencl_free_kernel(gd->kernel_details);
  dt_opencl_free_kernel(gd->kernel_apply);
  dt_opencl_free_kernel(gd->kernel_display_details);
  dt_opencl_free_kernel(gd->kernel_display_lowpass);
  dt_opencl_free_kernel(gd->kernel_guided_filter_pack);
  free(self->data);
  self->data = NULL;
}

static void _preview_pipe_finished_callback(gpointer instance, dt_iop_module_t *self)
{
  dt_iop_contrastntexture_gui_data_t *g = self->gui_data;
  if(!g) return;

  dt_iop_gui_enter_critical_section(self);
  const gboolean ready = g->auto_state == CT_AUTO_READY;
  const _ct_auto_result_t result = g->auto_result;
  const float level = g->auto_detail_level;
  if(ready) g->auto_state = CT_AUTO_IDLE;
  dt_iop_gui_leave_critical_section(self);

  if(!ready) return;

  if(result == CT_AUTO_NO_MEMORY)
  {
    dt_control_log(_("contrast and texture failed to allocate memory, check your RAM settings"));
    return;
  }
  if(result != CT_AUTO_MEASURED)
  {
    dt_control_log(_("the picked area is too small, or has nothing in it to measure a detail size from"));
    return;
  }

  // write into params and commit *before* refreshing the widget: the refresh
  // below runs under the gui-update guard and so deliberately writes nothing
  // back, which is the whole point of that guard -- it normally runs the other
  // way around, syncing widgets to params that have already changed. the
  // slider's hard maximum depends on the image size (see gui_update()), so
  // the result is held to it here rather than in the pipe.
  dt_iop_contrastntexture_params_t *p = self->params;
  p->base_detail_level = CLAMP(level,
                               dt_bauhaus_slider_get_hard_min(g->base_detail_level),
                               dt_bauhaus_slider_get_hard_max(g->base_detail_level));

  dt_dev_add_history_item(darktable.develop, self, TRUE);

  // pull the bound widgets back from params by hand rather than through
  // dt_iop_gui_update(): that also refreshes the blending UI, which switches
  // the color picker off outright (keep = FALSE) whenever blending is not in
  // parametric mode -- and the picker that asked for this measurement is meant
  // to stay armed so the area can be dragged again.
  DT_ENTER_GUI_UPDATE();
  dt_bauhaus_update_from_field(self, NULL, NULL, NULL);
  DT_LEAVE_GUI_UPDATE();
  gtk_widget_queue_draw(g->gain_graph);
}

// the area picker lands here once the pipe has sampled its box. we ignore the
// sampled color itself -- what we want is the pixels underneath it, which only
// process() can see -- so this just asks for one more preview pass to measure
// on.
//
// the picker machinery only calls us when the box has actually moved, so
// applying the result (which commits history and re-runs the pipe) cannot
// bounce straight back in here: the measurement runs once per drag.
void color_picker_apply(dt_iop_module_t *self,
                        GtkWidget *picker,
                        dt_dev_pixelpipe_t *pipe)
{
  DT_GUARD_GUI_UPDATE();

  dt_iop_contrastntexture_gui_data_t *g = self->gui_data;
  if(!g || picker != g->detail_level_picker) return;

  dt_iop_gui_enter_critical_section(self);
  g->auto_state = CT_AUTO_REQUESTED;
  dt_iop_gui_leave_critical_section(self);

  dt_dev_reprocess_preview(self->dev, self->iop_order);
}

static void show_details_callback(GtkWidget *togglebutton, dt_iop_module_t *self)
{
  DT_GUARD_GUI_UPDATE();
  // early return if blend module is already displaying a mask
  if(self->request_mask_display)
  {
    dt_control_log(_("cannot display masks when the blending mask is displayed"));
    dt_bauhaus_widget_set_quad_active(GTK_WIDGET(togglebutton), FALSE);
    return;
  }

  dt_iop_request_focus(self);
  // Activate the module if it wasn't
  gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(self->off), TRUE);

  dt_iop_contrastntexture_gui_data_t *g = self->gui_data;

  const gboolean toggle_is_active = dt_bauhaus_widget_get_quad_active(GTK_WIDGET(togglebutton));

  dt_iop_gui_enter_critical_section(self);
  g->details_display = DT_LC_MASK_OFF;
  if(toggle_is_active)
  {
    if(togglebutton == g->base_detail_level)
    {
      g->details_display = DT_LC_MASK_LAST;
    }
    else
    {
      for(int i = 0; i < DT_LC_MASK_LAST; i++)
      {
        if(togglebutton == g->gain_details[i])
        {
          g->details_display = i;
          break;
        }
      }
    }
  }
  dt_iop_gui_leave_critical_section(self);

  for(int i = 0; i < DT_LC_MASK_LAST; i++)
  {
    dt_bauhaus_widget_set_quad_active(GTK_WIDGET(g->gain_details[i]), g->details_display == i);
  }
  dt_bauhaus_widget_set_quad_active(GTK_WIDGET(g->base_detail_level), g->details_display == DT_LC_MASK_LAST);
  gtk_widget_queue_draw(g->gain_graph);
  dt_iop_refresh_center(self);
}

void gui_focus(dt_iop_module_t *self, const gboolean in)
{
  DT_GUARD_GUI_UPDATE();
  if(!in)
  {
    dt_iop_contrastntexture_gui_data_t *g = self->gui_data;
    const gboolean was_mask = g->details_display != DT_LC_MASK_OFF;
    g->details_display = DT_LC_MASK_OFF;
    for(int i = 0; i < DT_LC_MASK_LAST; i++)
      dt_bauhaus_widget_set_quad_active(GTK_WIDGET(g->gain_details[i]), FALSE);
    dt_bauhaus_widget_set_quad_active(GTK_WIDGET(g->base_detail_level), FALSE);
    gtk_widget_queue_draw(g->gain_graph);
    if(was_mask)
      dt_iop_refresh_center(self);

    dt_iop_color_picker_reset(self, TRUE);

    // and drop any pick that has not been served yet. a request only gets
    // measured on a preview pass that reaches this module untiled, which may
    // never come -- the pipe may tile, or the module may be switched off first.
    // left armed, it would be picked up by whatever preview pass happens next,
    // reading whatever box the color picker holds by then, and would rewrite the
    // detail level and push a history item with no user action behind it.
    dt_iop_gui_enter_critical_section(self);
    g->auto_state = CT_AUTO_IDLE;
    dt_iop_gui_leave_critical_section(self);
  }
}

static void draw_label(cairo_t *cr,
                       PangoLayout *layout,
                       const char *text,
                       const double x,
                       const double y,
                       const double ax,
                       const double ay)
{
  PangoRectangle ink;
  pango_layout_set_text(layout, text, -1);
  pango_layout_get_pixel_extents(layout, &ink, NULL);
  cairo_move_to(cr, x - ax * (ink.x + ink.width), y - ay * (ink.y + ink.height));
  pango_cairo_show_layout(cr, layout);
}

// the image dimensions are unknown until the image is loaded
static float gui_max_image_size(const dt_iop_module_t *self)
{
  const dt_image_t *img = &self->dev->image_storage;
  const float image_size = (float)MAX(img->width, img->height);
  return image_size > 1.0f ? image_size : 4096.0f;
}

static gboolean gain_graph_draw(GtkWidget *widget,
                                cairo_t *cr,
                                dt_iop_module_t *self)
{
  const dt_iop_contrastntexture_params_t *p = self->params;
  const dt_iop_contrastntexture_gui_data_t *g = self->gui_data;

  const float max_image_size = gui_max_image_size(self);

  const float x_min = 1.0f;
  const float x_max = fmaxf(max_pyramid_level_for(max_image_size, 0.0f) + 1.0f, x_min);
  const float max_pyramid_level = max_pyramid_level_for(max_image_size, p->base_detail_level);
  const float band_gains[DT_LC_MASK_LAST] = { p->gain_coarse, p->gain_medium, p->gain_fine };

  GtkAllocation allocation;
  gtk_widget_get_allocation(widget, &allocation);

  PangoFontDescription *desc = dt_gui_get_font();
  PangoLayout *layout = pango_cairo_create_layout(cr);
  pango_layout_set_font_description(layout, desc);
  pango_cairo_context_set_resolution(pango_layout_get_context(layout), darktable.gui->dpi);
  PangoRectangle ink;
  pango_layout_set_text(layout, "-100%", -1);
  pango_layout_get_pixel_extents(layout, &ink, NULL);

  const double margin_left = ink.width + DT_PIXEL_APPLY_DPI(6);
  const double margin_bottom = DT_PIXEL_APPLY_DPI(4);
  const double margin_top = DT_PIXEL_APPLY_DPI(4);
  const double margin_right = DT_PIXEL_APPLY_DPI(4);
  const double width = allocation.width - margin_left - margin_right;
  const double height = allocation.height - margin_top - margin_bottom;
  if(width < 10.0 || height < 10.0)
  {
    pango_font_description_free(desc);
    g_object_unref(layout);
    return FALSE;
  }

  // Determine whether a single band is being previewed, which affects the y-axis range and the total gain calculation.
  const gboolean band_preview = g->details_display != DT_LC_MASK_OFF && g->details_display != DT_LC_MASK_LAST;

  // The band weights sum to 1 at every level, so the total gain is a weighted average of the band gains
  // and never leaves their range. The y-range can therefore be set up front. A previewed band is
  // shown alone at full strength, i.e. 0 to 100%.
  float y_min = -0.5f, y_max = 0.5f;
  if(band_preview)
  {
    y_max = 1.0f;
  }
  else
  {
    for(int band = 0; band < DT_LC_MASK_LAST; band++)
    {
      y_min = fminf(y_min, band_gains[band]);
      y_max = fmaxf(y_max, band_gains[band]);
    }
  }
  const float y_pad = 0.05f * (y_max - y_min);
  y_min -= y_pad;
  y_max += y_pad;

  // The curve is a stair function to reflect the underlying detail structure:
  // it only changes at whole pyramid levels, so one value per pyramid level is enough.
  const int level_count = CLAMP((int)floorf(x_max - p->base_detail_level) + 1, 1, MAX_ITERATIONS);
  float total_gain_per_level[MAX_ITERATIONS];
  for(int pyramid_level = 0; pyramid_level < level_count; pyramid_level++)
  {
    float total_gain = 0.0f;
    if(band_preview)
      total_gain = band_weight(g->details_display, pyramid_level, max_pyramid_level);
    else
    {
      for(int band = 0; band < DT_LC_MASK_LAST; band++)
      {
        total_gain += band_gains[band] * band_weight(band, pyramid_level, max_pyramid_level);
      }
    }
    total_gain_per_level[pyramid_level] = total_gain;
  }

  cairo_translate(cr, margin_left, margin_top);
  set_color(cr, darktable.bauhaus->graph_bg);
  cairo_rectangle(cr, 0, 0, width, height);
  cairo_fill(cr);

  // y(value) and x(value) to pixel coordinates
#define GRAPH_X(v) (((v) - x_min) / (x_max - x_min) * width)
#define GRAPH_Y(v) ((1.0 - ((v) - y_min) / (y_max - y_min)) * height)

  // filter instances in use, one per pyramid level starting at the base detail level
  int max_used_pyramid_level = 0;
  for(int pyramid_level = 0; pyramid_level < MAX_ITERATIONS; pyramid_level++)
  {
    const float scale = powf(2.0f, -p->base_detail_level - (float)pyramid_level);
    const float detail_size = max_image_size * scale;
    if(pyramid_level > 0 && detail_size < NYQUIST_SIZE) break;
    max_used_pyramid_level = pyramid_level;
  }
  cairo_save(cr);
  cairo_rectangle(cr, 0, 0, width, height);
  cairo_clip(cr);
  const gboolean lowpass_preview = g->details_display == DT_LC_MASK_LAST;
  const double dashes[] = { DT_PIXEL_APPLY_DPI(5), DT_PIXEL_APPLY_DPI(5) };
  cairo_set_dash(cr, dashes, 2, 0);
  set_color(cr, darktable.bauhaus->graph_overlay);
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
  for(int pyramid_level = 0; pyramid_level <= max_used_pyramid_level; pyramid_level++)
  {
    const float detail = p->base_detail_level + (float)pyramid_level;
    if(detail < x_min || detail > x_max) continue;
    // the base detail level is solid and brighter than the other filter instances
    if(pyramid_level == 0)
    {
      cairo_set_dash(cr, NULL, 0, 0);
      // highlighted while the base detail level preview shows the low pass of that level
      set_color(cr, lowpass_preview ? darktable.bauhaus->graph_fg_active : darktable.bauhaus->graph_fg);
      if(lowpass_preview) cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(3.0));
    }
    cairo_move_to(cr, GRAPH_X(detail), 0);
    cairo_line_to(cr, GRAPH_X(detail), height);
    cairo_stroke(cr);
    if(pyramid_level == 0)
    {
      cairo_set_dash(cr, dashes, 2, 0);
      set_color(cr, darktable.bauhaus->graph_overlay);
      cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
    }
  }
  cairo_restore(cr);

  // y zero line
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
  set_color(cr, darktable.bauhaus->graph_overlay);
  cairo_move_to(cr, 0, GRAPH_Y(0.0f));
  cairo_line_to(cr, width, GRAPH_Y(0.0f));
  cairo_stroke(cr);

  // total gain curve
  cairo_set_line_width(cr, DT_PIXEL_APPLY_DPI(1.5));
  set_color(cr, darktable.bauhaus->graph_fg_active);
  // detail levels finer than the base detail level are not processed, so the curve starts there
  for(int pyramid_level = 0; pyramid_level < level_count; pyramid_level++)
  {
    const float detail_start = p->base_detail_level + (float)pyramid_level;
    const float detail_end = fminf(detail_start + 1.0f, x_max);
    const double pixel_y = GRAPH_Y(total_gain_per_level[pyramid_level]);
    if(pyramid_level == 0) cairo_move_to(cr, GRAPH_X(detail_start), pixel_y);
    else cairo_line_to(cr, GRAPH_X(detail_start), pixel_y);
    cairo_line_to(cr, GRAPH_X(detail_end), pixel_y);
  }
  cairo_stroke(cr);

  // labels
  set_color(cr, darktable.bauhaus->graph_fg);
  char text[32];
  const float y_values[3] = { y_min + y_pad, 0.0f, y_max - y_pad };
  for(int i = 0; i < 3; i++)
  {
    snprintf(text, sizeof(text), "%.0f%%", 100.0f * y_values[i]);
    draw_label(cr, layout, text, -DT_PIXEL_APPLY_DPI(3), GRAPH_Y(y_values[i]), 1.0, 0.5);
  }
#undef GRAPH_X
#undef GRAPH_Y

  pango_font_description_free(desc);
  g_object_unref(layout);
  return FALSE;
}

void gui_changed(dt_iop_module_t *self,
                 GtkWidget *w,
                 void *previous)
{
  dt_iop_contrastntexture_gui_data_t *g = self->gui_data;
  gtk_widget_queue_draw(g->gain_graph);
}

void gui_update(dt_iop_module_t *self)
{
  dt_iop_contrastntexture_gui_data_t *g = self->gui_data;

  // at the maximum, coarse, medium and fine each sit on exactly one pyramid level
  const float hard_min = dt_bauhaus_slider_get_hard_min(g->base_detail_level);
  const float hard_max = fmaxf(max_pyramid_level_for(gui_max_image_size(self), 2.0f), hard_min);
  dt_bauhaus_slider_set_hard_max(g->base_detail_level, hard_max);

  gui_changed(self, NULL, NULL);
}

void gui_init(dt_iop_module_t *self)
{
  dt_iop_contrastntexture_gui_data_t *g = IOP_GUI_ALLOC(contrastntexture);
  dt_iop_gui_enter_critical_section(self);
  g->details_display = DT_LC_MASK_OFF;
  g->auto_state = CT_AUTO_IDLE;
  g->auto_result = CT_AUTO_NOTHING;
  dt_iop_gui_leave_critical_section(self);

  DT_CONTROL_SIGNAL_HANDLE(DT_SIGNAL_DEVELOP_PREVIEW_PIPE_FINISHED, _preview_pipe_finished_callback);

  // Main container
  self->widget = dt_gui_vbox();

  dt_gui_new_collapsible_section(&g->graph_section, "plugins/darkroom/contrastntexture/expand_gain_graph",
                                 _("show gain graph"), GTK_BOX(self->widget), DT_ACTION(self));
  g->gain_graph = dtgtk_drawing_area_new_with_aspect_ratio(0.5f);
  gtk_widget_set_tooltip_text(g->gain_graph,
     _("total gain applied per detail size.\n"
       "solid vertical line: base detail level\n"
       "dashed vertical lines: filter instances (pyramid levels) in use"));
  g_signal_connect(G_OBJECT(g->gain_graph), "draw", G_CALLBACK(gain_graph_draw), self);
  dt_gui_box_add(g->graph_section.container, g->gain_graph);

  g->base_detail_level = dt_bauhaus_slider_from_params(self, "base_detail_level");
  gtk_widget_set_tooltip_text(g->base_detail_level,
     _("adjust the detail level used for highlights, shadows, and coarse details.\n"
       "higher = more contrast boost in finer details\n"
       "lower = more contrast boost in coarser details\n"
       "press the mask button to preview the low pass filter result used for shadows/highlights."));
  dt_bauhaus_widget_set_quad(g->base_detail_level, self, dtgtk_cairo_paint_showmask, TRUE, show_details_callback,
                             _("preview the low pass filter result used for shadows(blue)/highlights(yellow)."));

  g->detail_level_picker = dt_color_picker_new(self, DT_COLOR_PICKER_AREA, NULL);
  gtk_widget_set_tooltip_text
    (g->detail_level_picker,
     _("pick an area: measure how large the texture in it actually is, and set\n"
       "the base detail level so that texture -- and nothing coarser -- is what gets\n"
       "boosted.\n"
       "click to use the whole frame, then drag on the image to work from the\n"
       "subject that matters instead. a small box cannot report structure\n"
       "larger than itself, so pick over as much of the texture as you want\n"
       "counted.\n"
       "an area with nothing in it to enhance -- clear sky, an out-of-focus\n"
       "background -- is declined rather than guessed at. if a pick over deep\n"
       "shadow comes back at the finest setting it is reading sensor noise;\n"
       "raise the noise bias and pick again."));
  dt_action_define_iop(self, NULL, N_("measure detail level"), g->detail_level_picker, &dt_action_def_color_picker);
  dt_gui_box_add(self->widget, dt_gui_hbox(dt_gui_expand(dt_ui_label_new(_("measure detail level"))),
                                           g->detail_level_picker));

  // Details boost sliders
  dt_gui_box_add(self->widget, dt_ui_section_label_new(_("texture")));
  const char *labels[DT_LC_MASK_LAST] = {"gain_coarse", "gain_medium", "gain_fine"};
  for(int i = 0; i < DT_LC_MASK_LAST; i++)
  {
    g->gain_details[i] = dt_bauhaus_slider_from_params(self, labels[i]);
    dt_bauhaus_slider_set_soft_range(g->gain_details[i], -1.0, 1.5);
    dt_bauhaus_slider_set_digits(g->gain_details[i], 2);
    dt_bauhaus_slider_set_format(g->gain_details[i], "%");
    dt_bauhaus_slider_set_factor(g->gain_details[i], 100.0);
  }
  gtk_widget_set_tooltip_text(g->gain_details[DT_LC_MASK_COARSE],
                              _("adjust coarse, low frequency content.\n"
                                "press the mask button to preview the effect."));
  dt_bauhaus_widget_set_quad(g->gain_details[DT_LC_MASK_COARSE], self, dtgtk_cairo_paint_showmask, TRUE, show_details_callback,
                             _("preview the size of the coarse details to adjust."));

  gtk_widget_set_tooltip_text(g->gain_details[DT_LC_MASK_MEDIUM],
                              _("adjust medium, frequency content between coarse and fine.\n"
                                "press the mask button to preview the effect."));
  dt_bauhaus_widget_set_quad(g->gain_details[DT_LC_MASK_MEDIUM], self, dtgtk_cairo_paint_showmask, TRUE, show_details_callback,
                             _("preview the size of the medium details to adjust."));

  gtk_widget_set_tooltip_text(g->gain_details[DT_LC_MASK_FINE],
                              _("adjust fine, high frequency content.\n"
                                "press the mask button to preview the effect."));
  dt_bauhaus_widget_set_quad(g->gain_details[DT_LC_MASK_FINE], self, dtgtk_cairo_paint_showmask, TRUE, show_details_callback,
                             _("preview the size of the fine details to adjust."));

  // Highlights and shadows sliders
  dt_gui_box_add(self->widget, dt_ui_section_label_new(_("contrast")));
  g->gain_highlights = dt_bauhaus_slider_from_params(self, "gain_highlights");
  dt_bauhaus_slider_set_soft_range(g->gain_highlights, -2.0, 2.0);
  gtk_widget_set_tooltip_text(g->gain_highlights,
    _("adjust highlights at the base detail level size."));
  g->gain_shadows = dt_bauhaus_slider_from_params(self, "gain_shadows");
  dt_bauhaus_slider_set_soft_range(g->gain_shadows, -2.0, 2.0);
  gtk_widget_set_tooltip_text(g->gain_shadows,
    _("adjust shadows at the base detail level size."));

  // Filter settings section
  dt_gui_box_add(self->widget, dt_ui_section_label_new(C_("section", "filter settings")));

  g->halo_control = dt_bauhaus_slider_from_params(self, "halo_control");
  dt_bauhaus_slider_set_soft_range(g->halo_control, -5.0, 5.0);
  dt_bauhaus_slider_set_digits(g->halo_control, 2);
  dt_bauhaus_slider_set_format(g->halo_control, "%");
  dt_bauhaus_slider_set_factor(g->halo_control, 100.0);
  gtk_widget_set_tooltip_text(g->halo_control, _("adjust the halo control of the filter.\n"
                                                 "higher = suppress halos at the expense of details around edges.\n"
                                                 "lower = allow more halos to get more local contrast and details."));

  g->noise_bias = dt_bauhaus_slider_from_params(self, "noise_bias");
  dt_bauhaus_slider_set_soft_range(g->noise_bias, 0.0, 0.2);
  dt_bauhaus_slider_set_digits(g->noise_bias, 4);
  dt_bauhaus_slider_set_step(g->noise_bias, 0.0001);
  gtk_widget_set_tooltip_text(g->noise_bias, _("add bias to reduce shadow noise amplification.\n"
                                               "only affects dark parts of the image."));
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
