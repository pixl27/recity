//! The reference Opus codec (libopus 1.5.2, Xiph.Org, BSD-3-Clause), built from its source folder by `build.rs`,
//! behind two small safe types: the decoder `larp_hle`'s audio decoder uses with `LARP_OPUS=lib` (made for a rate
//! and a channel count, a packet decoded into interleaved 32-bit floats, its state reset), and an encoder, which
//! the tests use to make packets of their own signals.

use std::ffi::{c_int, c_uchar, c_void};

#[allow(non_camel_case_types)]
type opus_int32 = i32;

unsafe extern "C" {
    fn opus_decoder_create(fs: opus_int32, channels: c_int, error: *mut c_int) -> *mut c_void;
    fn opus_decode_float(
        st: *mut c_void,
        data: *const c_uchar,
        len: opus_int32,
        pcm: *mut f32,
        frame_size: c_int,
        decode_fec: c_int,
    ) -> c_int;
    fn opus_decoder_ctl(st: *mut c_void, request: c_int, ...) -> c_int;
    fn opus_decoder_destroy(st: *mut c_void);

    fn opus_encoder_create(fs: opus_int32, channels: c_int, application: c_int, error: *mut c_int) -> *mut c_void;
    fn opus_encode_float(
        st: *mut c_void,
        pcm: *const f32,
        frame_size: c_int,
        data: *mut c_uchar,
        max_data_bytes: opus_int32,
    ) -> opus_int32;
    fn opus_encoder_ctl(st: *mut c_void, request: c_int, ...) -> c_int;
    fn opus_encoder_destroy(st: *mut c_void);
}

/// `OPUS_RESET_STATE`.
const RESET_STATE: c_int = 4028;
/// `OPUS_SET_BITRATE_REQUEST`.
const SET_BITRATE: c_int = 4002;

/// A libopus error code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub i32);

/// One stream's decoder.
pub struct Decoder {
    st: *mut c_void,
    channels: usize,
}

// SAFETY: a libopus decoder has no thread affinity; it is used by one thread at a time (`&mut self`).
unsafe impl Send for Decoder {}

impl Decoder {
    /// A decoder of `channels` (1 or 2) at `rate` (8, 12, 16, 24 or 48 kHz).
    pub fn new(rate: u32, channels: usize) -> Result<Decoder, Error> {
        let mut error = 0;
        // SAFETY: plain arguments and a place for the error.
        let st = unsafe { opus_decoder_create(rate as opus_int32, channels as c_int, &mut error) };
        if st.is_null() || error != 0 {
            if !st.is_null() {
                // SAFETY: the decoder just made.
                unsafe { opus_decoder_destroy(st) };
            }
            return Err(Error(error));
        }
        Ok(Decoder { st, channels })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes `packet` into `pcm` (interleaved, room for `max_frames` frames of every channel): the frames
    /// decoded per channel.
    pub fn decode(&mut self, packet: &[u8], max_frames: usize, pcm: &mut [f32]) -> Result<usize, Error> {
        let frames = max_frames.min(pcm.len() / self.channels.max(1));
        // SAFETY: a live decoder; the packet and the output hold what is passed.
        let n = unsafe {
            opus_decode_float(self.st, packet.as_ptr(), packet.len() as opus_int32, pcm.as_mut_ptr(), frames as c_int, 0)
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }

    /// Back to the state of a decoder just made.
    pub fn reset_state(&mut self) -> Result<(), Error> {
        // SAFETY: a live decoder and a request without arguments.
        let r = unsafe { opus_decoder_ctl(self.st, RESET_STATE) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the decoder this owns.
        unsafe { opus_decoder_destroy(self.st) };
    }
}

/// What an encoder is tuned for (`OPUS_APPLICATION_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Application {
    Voip = 2048,
    Audio = 2049,
    LowDelay = 2051,
}

/// One stream's encoder (for tests: packets of a known signal).
pub struct Encoder {
    st: *mut c_void,
    channels: usize,
}

// SAFETY: as the decoder.
unsafe impl Send for Encoder {}

impl Encoder {
    pub fn new(rate: u32, channels: usize, application: Application) -> Result<Encoder, Error> {
        let mut error = 0;
        // SAFETY: plain arguments and a place for the error.
        let st = unsafe { opus_encoder_create(rate as opus_int32, channels as c_int, application as c_int, &mut error) };
        if st.is_null() || error != 0 {
            if !st.is_null() {
                // SAFETY: the encoder just made.
                unsafe { opus_encoder_destroy(st) };
            }
            return Err(Error(error));
        }
        Ok(Encoder { st, channels })
    }

    /// The bit rate asked for, in bits a second.
    pub fn set_bitrate(&mut self, bits: i32) -> Result<(), Error> {
        // SAFETY: a live encoder and the request's one `opus_int32` argument.
        let r = unsafe { opus_encoder_ctl(self.st, SET_BITRATE, bits as opus_int32) };
        if r < 0 { Err(Error(r)) } else { Ok(()) }
    }

    /// Encodes `frames` frames of `pcm` (interleaved) into `packet`: the packet's length.
    pub fn encode(&mut self, pcm: &[f32], frames: usize, packet: &mut [u8]) -> Result<usize, Error> {
        assert!(pcm.len() >= frames * self.channels, "fewer samples than frames");
        // SAFETY: a live encoder; the input holds `frames` frames and the output its length.
        let n = unsafe {
            opus_encode_float(self.st, pcm.as_ptr(), frames as c_int, packet.as_mut_ptr(), packet.len() as opus_int32)
        };
        if n < 0 { Err(Error(n)) } else { Ok(n as usize) }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the encoder this owns.
        unsafe { opus_encoder_destroy(self.st) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_comes_back() {
        let mut enc = Encoder::new(48_000, 1, Application::Audio).unwrap();
        let mut dec = Decoder::new(48_000, 1).unwrap();
        let mut packet = [0u8; 1500];
        let mut out = vec![0f32; 5760];
        let mut energy = 0f64;
        for f in 0..10 {
            let pcm: Vec<f32> = (0..960)
                .map(|i| ((f * 960 + i) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
                .collect();
            let n = enc.encode(&pcm, 960, &mut packet).unwrap();
            assert_eq!(dec.decode(&packet[..n], 5760, &mut out).unwrap(), 960);
            if f >= 5 {
                energy += out[..960].iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>();
            }
        }
        // A 0.5 sine: 0.125 a sample; within a few dB after the codec settles.
        let mean = energy / (5.0 * 960.0);
        assert!((0.08..0.18).contains(&mean), "mean power {mean}");
        dec.reset_state().unwrap();
    }

    #[test]
    fn a_short_output_is_refused() {
        let mut enc = Encoder::new(48_000, 2, Application::Audio).unwrap();
        let mut dec = Decoder::new(48_000, 2).unwrap();
        let mut packet = [0u8; 1500];
        let n = enc.encode(&vec![0.1f32; 1920], 960, &mut packet).unwrap();
        let mut out = vec![0f32; 2 * 480];
        assert!(dec.decode(&packet[..n], 480, &mut out).is_err());
    }
}
