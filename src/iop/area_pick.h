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

#pragma once

#include "develop/develop.h"
#include "develop/imageop.h"
#include "develop/pixelpipe_hb.h"

// the hand-off of an area picker whose answer is measured by process() on the
// preview pipe, from the pixels under the picked box, rather than taken from
// the mean the color picker samples. the GUI thread arms a pick, the pipe
// claims and measures it on a run that sees the whole frame and publishes the
// result, and the preview-pipe-finished handler takes it back on the GUI
// thread.
//
// the struct lives in the module's gui_data, and a zeroed one is idle, so
// IOP_GUI_ALLOC() leaves it ready. every helper takes self->gui_lock itself.
// the lock is recursive, so a module wraps a call in a critical section of
// its own to move its own data in the same step: what a pick asks for with
// arm() and pending(), the result with publish() and take().

typedef enum dt_iop_area_pick_state_t
{
  DT_IOP_AREA_PICK_IDLE = 0,  // nothing pending
  DT_IOP_AREA_PICK_REQUESTED, // a pick is waiting for a preview run to measure it
  DT_IOP_AREA_PICK_READY      // a result is waiting for the GUI thread to take it
} dt_iop_area_pick_state_t;

typedef struct dt_iop_area_pick_t
{
  dt_iop_area_pick_state_t state;
  // bumped by every arm(), so that a result names the pick it answers: one
  // that took tens of milliseconds to measure must not land on top of a pick
  // made meanwhile
  unsigned request;
} dt_iop_area_pick_t;

// GUI thread, from color_picker_apply(): ask the next preview run to measure.
// this supersedes a pick being measured and drops a result not yet taken
static inline void dt_iop_area_pick_arm(dt_iop_module_t *self,
                                        dt_iop_area_pick_t *const pick)
{
  dt_iop_gui_enter_critical_section(self);
  pick->request++;
  pick->state = DT_IOP_AREA_PICK_REQUESTED;
  dt_iop_gui_leave_critical_section(self);
}

// GUI thread: withdraw whatever is pending or ready. on focus loss the picker
// that asked has been switched off, and a later preview run would otherwise
// measure whatever box the color picker holds by then and push a history item
// with no user action behind it, possibly into another image's history
static inline void dt_iop_area_pick_cancel(dt_iop_module_t *self,
                                           dt_iop_area_pick_t *const pick)
{
  dt_iop_gui_enter_critical_section(self);
  pick->state = DT_IOP_AREA_PICK_IDLE;
  dt_iop_gui_leave_critical_section(self);
}

// pipe thread: whether a pick is waiting for this run, and which pick that is
// (request may be NULL). only the darkroom's preview pipe serves picks. this
// deliberately ignores tiling: a process_cl() that cannot measure returns
// DT_OPENCL_PROCESS_CL whenever this holds, tiled or not, because the device
// having to tile says nothing about whether the host will. the CPU fallback
// then decides through claim() exactly as with OpenCL off
static inline gboolean dt_iop_area_pick_pending(dt_iop_module_t *self,
                                                const dt_dev_pixelpipe_iop_t *const piece,
                                                const dt_iop_area_pick_t *const pick,
                                                unsigned *const request)
{
  if(!self->dev->gui_attached || !dt_pipe_is_preview(piece->pipe))
    return FALSE;

  dt_iop_gui_enter_critical_section(self);
  const gboolean pending = pick->state == DT_IOP_AREA_PICK_REQUESTED;
  if(request) *request = pick->request;
  dt_iop_gui_leave_critical_section(self);
  return pending;
}

// pipe thread, process(): pending() on a run that can serve the pick. a
// measurement needs the whole, contiguous frame, so a tile never claims and
// the pick stays pending for the next untiled preview run. call it before the
// slow part and hand the request it returns to publish()
static inline gboolean dt_iop_area_pick_claim(dt_iop_module_t *self,
                                              const dt_dev_pixelpipe_iop_t *const piece,
                                              const dt_iop_area_pick_t *const pick,
                                              unsigned *const request)
{
  return !piece->pipe->tiling && dt_iop_area_pick_pending(self, piece, pick, request);
}

// pipe thread: mark the measurement of the claimed request ready, unless it is
// for nobody: a newer pick has been armed meanwhile, and stays pending for a
// run of its own, or the pick was canceled. returns whether it was accepted;
// write the result inside the same critical section, and only if it was
static inline gboolean dt_iop_area_pick_publish(dt_iop_module_t *self,
                                                dt_iop_area_pick_t *const pick,
                                                const unsigned request)
{
  dt_iop_gui_enter_critical_section(self);
  const gboolean accepted = pick->state == DT_IOP_AREA_PICK_REQUESTED
                            && pick->request == request;
  if(accepted) pick->state = DT_IOP_AREA_PICK_READY;
  dt_iop_gui_leave_critical_section(self);
  return accepted;
}

// GUI thread, preview-pipe-finished handler: whether a result is ready, which
// returns the pick to idle. copy the result out inside the same critical
// section
static inline gboolean dt_iop_area_pick_take(dt_iop_module_t *self,
                                             dt_iop_area_pick_t *const pick)
{
  dt_iop_gui_enter_critical_section(self);
  const gboolean ready = pick->state == DT_IOP_AREA_PICK_READY;
  if(ready) pick->state = DT_IOP_AREA_PICK_IDLE;
  dt_iop_gui_leave_critical_section(self);
  return ready;
}

// clang-format off
// modelines: These editor modelines have been set for all relevant files by tools/update_modelines.py
// vim: shiftwidth=2 expandtab tabstop=2 cindent
// kate: tab-indents: off; indent-width 2; replace-tabs on; indent-mode cstyle; remove-trailing-spaces modified;
// clang-format on
