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

int main(int argc, char *argv[])
{
  const struct CMUnitTest tests[] = {
    cmocka_unit_test(test_gate_without_bias_is_open),
    cmocka_unit_test(test_gate_is_wiener_gain),
  };
  return cmocka_run_group_tests(tests, NULL, NULL);
}
