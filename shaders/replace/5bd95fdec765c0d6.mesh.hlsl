// 5bd95fdec765c0d6, mesh: MS_VS_PedTransformPreSkinD_b1a27fc2_Wrapped (TEXCOORD13/TEXCOORD19 + decal UV select variant).
// Shared implementation lives in ped_mesh_common.hlsli.

// NVIDIA only: the user-data rows are read plus the host's zero dword (see ped_mesh_common.hlsli).
#define PED_MESH_VARIANT_5BD9 1
// Named here as well: the build makes the 2,097,152-view variant only for a source that includes it itself.
#include "view_heap_layout.hlsli"
#include "ped_mesh_common.hlsli"
