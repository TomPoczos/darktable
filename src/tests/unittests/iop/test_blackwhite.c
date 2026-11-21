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

// the hand-off of the area pickers in iop/blackwhite.c between the GUI
// thread and the pipe: which runs claim a pick, which ones process_cl() has
// to hand to process(), that a superseded measurement is dropped, and that
// a result only ever writes the settings its picker owns

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>

#include <cmocka.h>

#include "iop/blackwhite.c"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

#define WIDTH 96
#define HEIGHT 64

typedef struct _fixture_t
{
  dt_iop_module_t self;
  dt_develop_t dev;
  dt_iop_blackwhite_gui_data_t g;
  dt_dev_pixelpipe_t pipe;
  dt_dev_pixelpipe_iop_t piece;
  dt_lib_t lib;
  dt_lib_t *saved_lib;
  dt_iop_blackwhite_params_t p;
  dt_iop_roi_t roi;
  float *in;
  float *out;
} _fixture_t;

// neutral grey plus two chroma waves: one along R against G+B, which comes
// out darker than its surroundings and so makes the filter pick land on
// cyan, and a weaker one along G against B, so the mix has something left
// on its blind axis for the strength pick
static void _fill(float *const in)
{
  for(int j = 0; j < HEIGHT; j++)
    for(int i = 0; i < WIDTH; i++)
    {
      const float a = 0.08f * sinf(2.f * M_PI_F * i / 16.f);
      const float b = 0.02f * cosf(2.f * M_PI_F * j / 12.f);
      float *const px = in + 4 * ((size_t)j * WIDTH + i);
      px[0] = 0.18f + a;
      px[1] = 0.18f - 0.5f * a + b;
      px[2] = 0.18f - 0.5f * a - b;
      px[3] = 1.f;
    }
}

static int _setup(void **state)
{
  _fixture_t *f = calloc(1, sizeof(_fixture_t));
  assert_non_null(f);

  // recursive, as dt_iop_gui_init() makes it: the module nests its own
  // critical sections around the hand-off's
  dt_pthread_recursive_mutex_init(&f->self.gui_lock);
  f->self.gui_data = &f->g;
  f->self.dev = &f->dev;
  f->dev.gui_attached = TRUE;

  // dt_init() is not run here, and the per-thread scratch of dt_box_mean()
  // is sized by this
  darktable.num_openmp_threads = 2;

  // no primary sample: the measurement falls back to the whole frame
  f->saved_lib = darktable.lib;
  darktable.lib = &f->lib;

  f->pipe.type = DT_DEV_PIXELPIPE_PREVIEW;
  f->piece.pipe = &f->pipe;
  f->piece.colors = 4;
  f->piece.iwidth = WIDTH;
  f->piece.iheight = HEIGHT;
  f->piece.iscale = 1.f;

  f->p = (dt_iop_blackwhite_params_t){ .filter = FALSE, .hue = 0.f, .chroma = 0.f,
                                       .chroma_contrast = 0.f, .eye_response = 0.f,
                                       .detail_radius = 1.f };
  init_pipe(&f->self, &f->pipe, &f->piece);
  commit_params(&f->self, (dt_iop_params_t *)&f->p, &f->pipe, &f->piece);

  f->roi = (dt_iop_roi_t){ .x = 0, .y = 0, .width = WIDTH, .height = HEIGHT, .scale = 1.f };
  f->in = dt_alloc_align_float((size_t)4 * WIDTH * HEIGHT);
  f->out = dt_alloc_align_float((size_t)4 * WIDTH * HEIGHT);
  assert_non_null(f->in);
  assert_non_null(f->out);
  _fill(f->in);

  *state = f;
  return 0;
}

static int _teardown(void **state)
{
  _fixture_t *f = *state;
  cleanup_pipe(&f->self, &f->pipe, &f->piece);
  dt_free_align(f->in);
  dt_free_align(f->out);
  darktable.lib = f->saved_lib;
  dt_pthread_mutex_destroy(&f->self.gui_lock);
  free(f);
  return 0;
}

// what color_picker_apply() does once the picker has sampled a new box
static void _arm(_fixture_t *f, const _bw_auto_mode_t mode)
{
  f->g.auto_mode = mode;
  dt_iop_area_pick_arm(&f->self, &f->g.pick);
}

// what process_cl() asks before it hands a run to process()
static gboolean _pending(_fixture_t *f)
{
  return dt_iop_area_pick_pending(&f->self, &f->piece, &f->g.pick, NULL);
}

static void _recommit(_fixture_t *f)
{
  commit_params(&f->self, (dt_iop_params_t *)&f->p, &f->pipe, &f->piece);
}

static void _run(_fixture_t *f)
{
  process(&f->self, &f->piece, f->in, f->out, &f->roi, &f->roi);
}

static void test_untiled_preview_serves_pick(void **state)
{
  _fixture_t *f = *state;
  f->p.eye_response = 0.4f;
  f->p.chroma_contrast = 0.3f;
  f->p.detail_radius = 2.f;
  _recommit(f);
  _arm(f, BW_AUTO_FILTER);

  _run(f);

  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_READY);
  const dt_iop_blackwhite_params_t *r = &f->g.auto_params;
  assert_true(r->filter);
  assert_float_equal(r->hue, 180.f, 1.f);
  assert_true(r->chroma >= 0.15f && r->chroma <= 0.6f);
  // seeded from what this run rendered with, so anything the filter picker
  // does not own comes back as it was
  assert_float_equal(r->eye_response, 0.4f, 0.f);
  assert_float_equal(r->chroma_contrast, 0.3f, 0.f);
  assert_float_equal(r->detail_radius, 2.f, 0.f);
}

static void test_strength_pick_keeps_filter(void **state)
{
  _fixture_t *f = *state;
  f->p.filter = TRUE;
  f->p.hue = 40.f;
  f->p.chroma = 0.3f;
  _recommit(f);
  _arm(f, BW_AUTO_CHROMA_CONTRAST);

  _run(f);

  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_READY);
  const dt_iop_blackwhite_params_t *r = &f->g.auto_params;
  assert_true(r->filter);
  assert_float_equal(r->hue, 40.f, 0.f);
  assert_float_equal(r->chroma, 0.3f, 0.f);
  assert_true(r->chroma_contrast > 0.f && r->chroma_contrast <= 1.f);
  assert_true(r->detail_radius >= 0.05f && r->detail_radius <= 10.f);
}

// process() skips tiles, but process_cl() has to hand a tiled run over all
// the same: the device tiling says nothing about whether the host will
static void test_tiled_run_leaves_pick_pending(void **state)
{
  _fixture_t *f = *state;
  _arm(f, BW_AUTO_ALL);

  f->pipe.tiling = TRUE;
  _run(f);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_REQUESTED);
  assert_true(_pending(f));

  f->pipe.tiling = FALSE;
  _run(f);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_READY);
  assert_false(_pending(f));
}

static void test_only_the_darkroom_preview_claims(void **state)
{
  _fixture_t *f = *state;
  _arm(f, BW_AUTO_ALL);

  f->pipe.type = DT_DEV_PIXELPIPE_FULL;
  assert_false(_pending(f));
  _run(f);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_REQUESTED);

  f->pipe.type = DT_DEV_PIXELPIPE_EXPORT;
  assert_false(_pending(f));
  _run(f);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_REQUESTED);

  f->pipe.type = DT_DEV_PIXELPIPE_PREVIEW;
  f->dev.gui_attached = FALSE;
  assert_false(_pending(f));
  _run(f);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_REQUESTED);

  f->dev.gui_attached = TRUE;
  dt_iop_area_pick_cancel(&f->self, &f->g.pick);
  assert_false(_pending(f));
}

static void test_superseded_result_is_dropped(void **state)
{
  _fixture_t *f = *state;
  _arm(f, BW_AUTO_FILTER);

  unsigned request = 0;
  _bw_auto_mode_t mode = BW_AUTO_NONE;
  assert_true(_auto_pick_claim(&f->self, &f->piece, &request, &mode));
  assert_int_equal(mode, BW_AUTO_FILTER);

  // a second drag while the first is being measured
  _arm(f, BW_AUTO_CHROMA_CONTRAST);
  const dt_iop_blackwhite_params_t stale = { .filter = TRUE, .hue = 99.f };
  _auto_pick_publish(&f->self, request, &stale);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_REQUESTED);
  assert_float_equal(f->g.auto_params.hue, 0.f, 0.f);

  // and a pick withdrawn by a focus loss
  assert_true(_auto_pick_claim(&f->self, &f->piece, &request, &mode));
  dt_iop_area_pick_cancel(&f->self, &f->g.pick);
  _auto_pick_publish(&f->self, request, &stale);
  assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_IDLE);
}

static void test_measuring_leaves_pixels_alone(void **state)
{
  _fixture_t *f = *state;
  const size_t n = (size_t)4 * WIDTH * HEIGHT;
  float *const ref = dt_alloc_align_float(n);
  assert_non_null(ref);

  for(int cc = 0; cc < 2; cc++)
  {
    f->p.filter = TRUE;
    f->p.hue = 200.f;
    f->p.chroma = 0.25f;
    f->p.eye_response = 1.f;
    f->p.chroma_contrast = cc ? 0.5f : 0.f;
    _recommit(f);

    dt_iop_area_pick_cancel(&f->self, &f->g.pick);
    _run(f);
    memcpy(ref, f->out, n * sizeof(float));

    _arm(f, BW_AUTO_ALL);
    _run(f);
    assert_int_equal(f->g.pick.state, DT_IOP_AREA_PICK_READY);
    assert_memory_equal(ref, f->out, n * sizeof(float));
  }
  dt_free_align(ref);
}

static void test_result_writes_owned_settings_only(void **state)
{
  const dt_iop_blackwhite_params_t user = { .filter = FALSE, .hue = 10.f, .chroma = 0.1f,
                                            .chroma_contrast = 0.2f, .eye_response = 0.3f,
                                            .detail_radius = 4.f };
  const dt_iop_blackwhite_params_t result = { .filter = TRUE, .hue = 250.f, .chroma = 0.5f,
                                              .chroma_contrast = 0.7f, .eye_response = 1.f,
                                              .detail_radius = 0.5f };
  dt_iop_blackwhite_params_t p = user;
  _apply_auto_result(&p, &result, BW_AUTO_FILTER);
  assert_true(p.filter);
  assert_float_equal(p.hue, 250.f, 0.f);
  assert_float_equal(p.chroma, 0.5f, 0.f);
  assert_float_equal(p.chroma_contrast, 0.2f, 0.f);
  assert_float_equal(p.eye_response, 0.3f, 0.f);
  assert_float_equal(p.detail_radius, 4.f, 0.f);

  p = user;
  _apply_auto_result(&p, &result, BW_AUTO_CHROMA_CONTRAST);
  assert_false(p.filter);
  assert_float_equal(p.hue, 10.f, 0.f);
  assert_float_equal(p.chroma, 0.1f, 0.f);
  assert_float_equal(p.chroma_contrast, 0.7f, 0.f);
  assert_float_equal(p.eye_response, 0.3f, 0.f);
  assert_float_equal(p.detail_radius, 0.5f, 0.f);

  p = user;
  _apply_auto_result(&p, &result, BW_AUTO_ALL);
  assert_memory_equal(&p, &result, sizeof(p));
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test_setup_teardown(test_untiled_preview_serves_pick, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_strength_pick_keeps_filter, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_tiled_run_leaves_pick_pending, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_only_the_darkroom_preview_claims, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_superseded_result_is_dropped, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_measuring_leaves_pixels_alone, _setup, _teardown),
    cmocka_unit_test(test_result_writes_owned_settings_only),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
