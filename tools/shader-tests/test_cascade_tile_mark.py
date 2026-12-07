"""Asset-free cascade tile mark regression. Run with DXC on PATH (or set DXC).

The dispatch test additionally needs compushady 0.17.5, Vulkan and a compute
adapter (lavapipe works). Neither test needs the game or its descriptor heap.
"""
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest


SHADERS = Path(__file__).resolve().parents[2] / "shaders" / "replace"
CASCADE = SHADERS / "191ecaed66eea3b1.compute.hlsl"


def compile_shader(source, binary, *flags):
    subprocess.run([os.environ.get("DXC", "dxc"), "-T", "cs_6_6", "-E", "main",
                    "-HV", "2021", "-I", str(SHADERS), *flags, str(source), "-Fo", str(binary)],
                   check=True)


class CascadeTileMark(unittest.TestCase):
    def test_replacement_emits_atomic_or_of_bit_14(self):
        # A dispatch alone can't force a stale read on every implementation.
        with tempfile.TemporaryDirectory() as tmp:
            asm = Path(tmp) / "cascade.ll"
            compile_shader(CASCADE, Path(tmp) / "cascade.dxil", "-O3", "-Fc", str(asm))
            # DXIL AtomicBinOp 78, operation 2 = Or; the final operand is its value.
            atomic_or = r"call i32 @dx\.op\.atomicBinOp\.i32\(i32 78, [^,]+, i32 2, [^\n)]+, i32 16384\)"
            text = asm.read_text()
            self.assertIsNotNone(re.search(atomic_or, text), "missing atomic OR of bit 14")
            votes = re.findall(r"atomicrmw or i32 addrspace\(3\)\* [^,]+, i32 1\b", text)
            self.assertEqual(len(votes), 2, "both groupshared vote sites must mark atomically")

    def test_contending_flags_and_adjacent_words(self):
        import compushady
        from compushady import config
        from compushady.formats import R32_UINT

        config.set_backend("vulkan")  # The fixture below compiles to SPIR-V.
        with tempfile.TemporaryDirectory() as tmp:
            source, binary = Path(tmp) / "fixture.hlsl", Path(tmp) / "fixture.spv"
            # Exercise the production helper, substituting only its heap accessor:
            # a fixed Vulkan descriptor makes it possible to run without game bindings.
            mark = re.search(r"^void mark_tile\([^}]+\}", CASCADE.read_text(), re.M).group()
            source.write_text(f'''[[vk::binding(2048, 0)]] RWBuffer<uint> tiles;
#define NULL_SLOT 0u
#define MAX_INDEX 134217727u
#define heap_rwbuffer(e) tiles
{mark}
[numthreads(32, 1, 1)] void main(uint lane : SV_GroupIndex, uint3 group : SV_GroupID) {{
    if (lane == 0) mark_tile(0u, 1u);
    else InterlockedOr(tiles[1], 1u << (group.x % 12u));
}}
''')
            compile_shader(source, binary, "-spirv", "-fspv-target-env=vulkan1.1")
            upload = compushady.Buffer(12, compushady.HEAP_UPLOAD)
            result = compushady.Buffer(12, compushady.HEAP_READBACK)
            tiles = compushady.Buffer(12, format=R32_UINT)
            first, packed, last = 0xDEADBEEF, 0x7F800000, 0xC0FFEE00
            upload.upload(struct.pack("<3I", first, packed, last))
            upload.copy_to(tiles)
            compushady.Compute(binary.read_bytes(), uav=[tiles]).dispatch(48, 1, 1)
            tiles.copy_to(result)
            self.assertEqual(struct.unpack("<3I", result.readback()),
                             (first, packed | 0x4000 | 0x0FFF, last))


if __name__ == "__main__":
    unittest.main()
