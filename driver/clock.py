"""Elapsed game frames counted at the once-per-frame raster interrupt."""

from vagrant_moses.driver import FrameClock

FRAME_PC = 0x9630
raster = FrameClock(FRAME_PC)
frames = raster.frames
run_frames = raster.run_frames
