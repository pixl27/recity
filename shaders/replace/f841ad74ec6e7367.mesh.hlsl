// f841ad74ec6e7367, mesh: MS_VS_PedTransformPreSkinD_b1a27fc2_Wrapped (TANGENT0/TANGENT1 variant).
// Shared implementation lives in ped_mesh_common.hlsli.
// NVIDIA only: the user-data rows are read plus the host's zero dword (see ped_mesh_common.hlsli).

// Named here as well: the build makes the 2,097,152-view variant only for a source that includes it itself.
#include "view_heap_layout.hlsli"
#include "ped_mesh_common.hlsli"
