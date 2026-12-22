//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
    /// What the title keeps of an earlier quality level after a change of level.
    pub level_leftovers: &'static [CodePatch],
}

/// Bytes of the title's code to write over others, checked first.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub name: &'static str,
    /// Offset in the image.
    pub rva: usize,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        class_lookup: prompts::CodeOffset(0x58f_2b90),
        // push rsi; push rdi; push rbx; sub rsp, 0x60
        class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    },
    // The title sizes the screen probe buffers, and the filters over them, for the closest probe
    // spacing of any level since the start: 8 pixels at Ultra, 32 below it. After Ultra the lower
    // levels filter 16 times the probes they place. From vodka v0.9.0 (f00685be4).
    level_leftovers: &[CodePatch {
        name: "GI: probe buffers sized for the current level",
        rva: 0x1ee_805e,
        // cmp r15d, esi; cmovae r15d, esi
        expect: &[0x41, 0x39, 0xf7, 0x44, 0x0f, 0x43, 0xfe],
        // mov r15d, esi
        write: &[0x41, 0x89, 0xf7, 0x0f, 0x1f, 0x40, 0x00],
    }],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_match_lengths() {
        for build in KNOWN_BUILDS {
            for patch in build.level_leftovers {
                assert!(!patch.write.is_empty(), "{}", patch.name);
                assert_eq!(patch.expect.len(), patch.write.len(), "{}", patch.name);
            }
        }
    }
}
