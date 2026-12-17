/* retro-trainer's clock: the clock the emulated machine reads, set by the frontend.

   libretro hands a core no clock, so the Dreamcast's and Naomi's clocks here read the host's, and
   a run that reads the date plays another game on another day. A frontend calls the exported
   `rt_clock_set` (shell/libretro/libretro.cpp) with the wall clock the machine is to read: seconds
   since 1970-01-01 00:00:00 of its civil time, with no zone, so gmtime() of it is the broken-down
   time the machine sees. It stands until the next call and does not move by itself: the AICA's RTC
   takes it at a reset and counts on by the emulated second (aica_if.cpp), the VMU's clock reads it
   at each request. RT_CLOCK_HOST, the value before any call, gives the host's clock back. The same
   hook as retro-trainer's FBNeo fork (its src/burn/rt_clock.h).

   Read through it: aica::GetRTC_now (the AICA's RTC at a reset, and the system date nvmem.cpp
   writes to flash), the VMU's clock (maple_devs.cpp) and Virtua Fighter 4's card id seed. Not read
   through it: the Naomi printer's file names, a savestate's creation date, Discord, the GUI and
   dcnet, which are the host's own. */
#pragma once

#include <cstdint>
#include <ctime>

#define RT_CLOCK_HOST INT64_MIN

extern int64_t rt_clock_wall;

/* time(nullptr), or the frontend's clock. */
static inline time_t rt_clock_time()
{
	return rt_clock_wall == RT_CLOCK_HOST ? time(nullptr) : (time_t)rt_clock_wall;
}

/* A time rt_clock_time gave, broken down into *out: local time, or the frontend's clock as it
   stands (gmtime, since it has no zone). */
static inline bool rt_clock_localtime(time_t t, struct tm *out)
{
#ifdef _WIN32
	return (rt_clock_wall == RT_CLOCK_HOST ? localtime_s(out, &t) : gmtime_s(out, &t)) == 0;
#else
	return (rt_clock_wall == RT_CLOCK_HOST ? localtime_r(&t, out) : gmtime_r(&t, out)) != nullptr;
#endif
}
