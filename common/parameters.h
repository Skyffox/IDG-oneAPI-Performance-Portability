// Problem size shared by every implementation and by the compare tool.
//
// Two parameter sets are used in the thesis. The small set is the default; build with -DIDG_BIG_PARAM
// (e.g. `make PARAMS=big`) for the big set.
#pragma once

#ifdef IDG_BIG_PARAM
inline constexpr int NR_STATIONS  = 48;
inline constexpr int NR_TIMESLOTS = 4;
#else
inline constexpr int NR_STATIONS  = 10;
inline constexpr int NR_TIMESLOTS = 2;
#endif

inline constexpr int   GRID_SIZE            = 1024;
inline constexpr int   NR_CORRELATIONS      = 4;
inline constexpr int   NR_POLARIZATIONS     = 4;
inline constexpr int   SUBGRID_SIZE         = 32;
inline constexpr float IMAGE_SIZE           = 0.01f;
inline constexpr float W_STEP               = 0.0f;
inline constexpr int   NR_CHANNELS          = 16;   // Number of channels per subgrid.
inline constexpr int   NR_TIMESTEPS_SUBGRID = 128;  // Number of timesteps per subgrid.
inline constexpr int   NR_TIMESTEPS         = NR_TIMESTEPS_SUBGRID * NR_TIMESLOTS;  // Number of timesteps per baseline.
inline constexpr int   NR_BASELINES         = (NR_STATIONS * (NR_STATIONS - 1)) / 2;
inline constexpr int   NR_SUBGRIDS          = NR_BASELINES * NR_TIMESLOTS;
