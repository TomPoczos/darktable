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

// the area pick hand-off of iop/area_pick.h on its own: which runs a pick
// waits for, which of those may claim it, and that a result only lands for
// the pick it answers

#include <setjmp.h>
#include <stdarg.h>
#include <stddef.h>

#include <cmocka.h>

#include "iop/area_pick.h"

#ifdef _WIN32
#include "win/main_wrapper.h"
#endif

typedef struct _fixture_t
{
  dt_iop_module_t self;
  dt_develop_t dev;
  dt_dev_pixelpipe_t pipe;
  dt_dev_pixelpipe_iop_t piece;
  dt_iop_area_pick_t pick;
} _fixture_t;

static int _setup(void **state)
{
  _fixture_t *f = calloc(1, sizeof(_fixture_t));
  assert_non_null(f);
  // recursive, as dt_iop_gui_init() makes it
  dt_pthread_recursive_mutex_init(&f->self.gui_lock);
  f->self.dev = &f->dev;
  f->dev.gui_attached = TRUE;
  f->pipe.type = DT_DEV_PIXELPIPE_PREVIEW;
  f->piece.pipe = &f->pipe;
  *state = f;
  return 0;
}

static int _teardown(void **state)
{
  _fixture_t *f = *state;
  dt_pthread_mutex_destroy(&f->self.gui_lock);
  free(f);
  return 0;
}

static gboolean _pending(_fixture_t *f)
{
  return dt_iop_area_pick_pending(&f->self, &f->piece, &f->pick, NULL);
}

static gboolean _claim(_fixture_t *f, unsigned *request)
{
  return dt_iop_area_pick_claim(&f->self, &f->piece, &f->pick, request);
}

static void test_zeroed_is_idle(void **state)
{
  _fixture_t *f = *state;
  unsigned request = 0;
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_IDLE);
  assert_false(_pending(f));
  assert_false(_claim(f, &request));
  assert_false(dt_iop_area_pick_take(&f->self, &f->pick));
}

static void test_only_the_darkroom_preview_waits(void **state)
{
  _fixture_t *f = *state;
  dt_iop_area_pick_arm(&f->self, &f->pick);

  f->pipe.type = DT_DEV_PIXELPIPE_FULL;
  assert_false(_pending(f));
  f->pipe.type = DT_DEV_PIXELPIPE_EXPORT;
  assert_false(_pending(f));
  f->pipe.type = DT_DEV_PIXELPIPE_THUMBNAIL;
  assert_false(_pending(f));

  f->pipe.type = DT_DEV_PIXELPIPE_PREVIEW;
  f->dev.gui_attached = FALSE;
  assert_false(_pending(f));

  f->dev.gui_attached = TRUE;
  assert_true(_pending(f));
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_REQUESTED);
}

// a tile cannot claim, but the pick is pending all the same, which is what
// process_cl() keys its hand-over to the CPU on
static void test_tile_waits_but_does_not_claim(void **state)
{
  _fixture_t *f = *state;
  dt_iop_area_pick_arm(&f->self, &f->pick);

  unsigned request = 0;
  f->pipe.tiling = TRUE;
  assert_true(_pending(f));
  assert_false(_claim(f, &request));
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_REQUESTED);

  f->pipe.tiling = FALSE;
  assert_true(_claim(f, &request));
  assert_int_equal(request, f->pick.request);
}

static void test_round_trip(void **state)
{
  _fixture_t *f = *state;
  dt_iop_area_pick_arm(&f->self, &f->pick);

  unsigned request = 0;
  assert_true(_claim(f, &request));
  assert_false(dt_iop_area_pick_take(&f->self, &f->pick));

  // the way a module moves its result: inside its own section, which the
  // recursive lock lets the helper enter again
  float slot = 0.f;
  dt_iop_gui_enter_critical_section(&f->self);
  if(dt_iop_area_pick_publish(&f->self, &f->pick, request)) slot = 7.f;
  dt_iop_gui_leave_critical_section(&f->self);
  assert_float_equal(slot, 7.f, 0.f);
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_READY);
  assert_false(_pending(f));

  assert_true(dt_iop_area_pick_take(&f->self, &f->pick));
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_IDLE);
  assert_false(dt_iop_area_pick_take(&f->self, &f->pick));
}

static void test_superseded_result_is_dropped(void **state)
{
  _fixture_t *f = *state;
  dt_iop_area_pick_arm(&f->self, &f->pick);

  unsigned first = 0;
  assert_true(_claim(f, &first));

  // a second drag while the first is being measured
  dt_iop_area_pick_arm(&f->self, &f->pick);
  assert_false(dt_iop_area_pick_publish(&f->self, &f->pick, first));
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_REQUESTED);

  // and it is served by a run of its own
  unsigned second = 0;
  assert_true(_claim(f, &second));
  assert_true(second != first);
  assert_true(dt_iop_area_pick_publish(&f->self, &f->pick, second));

  // a drag after the result is ready and before it was taken drops it
  dt_iop_area_pick_arm(&f->self, &f->pick);
  assert_false(dt_iop_area_pick_take(&f->self, &f->pick));
  assert_true(_pending(f));
}

static void test_cancel_withdraws(void **state)
{
  _fixture_t *f = *state;
  dt_iop_area_pick_arm(&f->self, &f->pick);

  unsigned request = 0;
  assert_true(_claim(f, &request));
  dt_iop_area_pick_cancel(&f->self, &f->pick);
  assert_false(dt_iop_area_pick_publish(&f->self, &f->pick, request));
  assert_int_equal(f->pick.state, DT_IOP_AREA_PICK_IDLE);

  dt_iop_area_pick_arm(&f->self, &f->pick);
  assert_true(_claim(f, &request));
  assert_true(dt_iop_area_pick_publish(&f->self, &f->pick, request));
  dt_iop_area_pick_cancel(&f->self, &f->pick);
  assert_false(dt_iop_area_pick_take(&f->self, &f->pick));
}

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test_setup_teardown(test_zeroed_is_idle, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_only_the_darkroom_preview_waits, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_tile_waits_but_does_not_claim, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_round_trip, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_superseded_result_is_dropped, _setup, _teardown),
    cmocka_unit_test_setup_teardown(test_cancel_withdraws, _setup, _teardown),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
