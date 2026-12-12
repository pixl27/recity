// 6697dff15287e544, compute: volumetric froxel light-march (VOL_TILE_STRIDE = 16u).
#define VOL_TILE_STRIDE 16u
// Named here as well: the build makes the 2,097,152-view variant only for a source that includes it itself.
#include "view_heap_layout.hlsli"
#include "volumetric_froxel_march.hlsli"
