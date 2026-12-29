# ReCity

ReCity is a fork of [LarpCity (`larp`)](https://github.com/larpcity/larp) that runs your own copy of the
Xbox Series build of GTA VI on Windows. Its focus is **frame generation that feels right on a mid-range PC**:
even frame pacing, lower latency and fewer artifacts, rather than a bigger number on the fps counter. It comes
with a launcher that sets the game up, keeps track of your sessions and screenshots, and updates itself.

**No game files are included or downloaded.** You need your own copy of the game (the folder that contains
`game_scarlett_master.exe`). This project is not affiliated with or endorsed by the game's developer or publisher.

## Built for frame generation

- **ReCity's own frame generator (MVFG)**, 2x to 4x on any DirectX 12 card: its pictures keep 75-99 % of the
  game's detail when driving (XeSS-FG 53-79 %), no flickering shadow under the car, and 1.5 ms of card per game
  picture at 3x (XeSS-FG 2.05 ms). Pictures are shown on the game's own clock.
- **DLSS and XeSS frame generation on RTX 20/30 cards**, 2x to 4x, and FSR frame generation on any card.
  *Auto* picks 4x when the game drops under ~20 fps and 3x above ~24.5; switching between them caused no hitch
  that could be measured.
- **Frame pacing fix.** With VSync off, generated frames used to arrive in bursts. larp now spaces them itself:
  84-87 % of frame gaps land within 3 ms of the ideal.
- **Lower frame-generation latency.** Frame generation could leave a whole frame queued on the GPU. ReCity reads
  the controller later, so the GPU keeps only ~12 ms of work ahead (*Reduced*, the default) or ~8 ms (*Minimal*).
- **Reflex 2 Frame Warp without edge artifacts.** The game renders a margin outside the screen, so turning shows
  real pixels at the edge instead of a smeared strip.
- **Rain fix.** Rain actually falls, and DLSS no longer erases the streaks (preset M).

## What's new in 2026.12.29

The release is now the build played here on 29/12, file for file:

- **Hustler** `hustler_game.dll` de973b82, built from [CoinTosser's `main`](https://git.gtahub.st/pixl27/CoinTosser)
  (c0ec2077): the fixes of 26-28/12 to ReCity's frame generator inside it (ghosting, blur, glass, the shadows round
  the character and of the driven car) and chosen ideas of the Darner and Tequila forks, each behind a `LARP_...`
  switch and credited in its commit. The launcher now gives Hustler larp's frame-generation proxy (`LARP_FG_PROXY`).
- **Two new mods in `mods\`**: [Carnage](https://github.com/pixl27/Carnage) (finishers, dismemberment, blood,
  slow motion; launcher card *Violence*) and [PaxPayne](https://github.com/pixl27/PaxPayne) (shoot dodges, bullet
  time; settings in `PaxPayne.ini`). StreetLaw's help when you are attacked is on, as played here.
- **Ray Reconstruction on** in the release's `launcher.json` (`LARP_RR=1`), as played here.

Not checked on another PC; Carnage and PaxPayne not through whole story missions or long sessions yet.

## What's new in 2026.12.25.2

- **Hustler in the zip, and the default engine.** Its tools are in `hustler\bin` (built from
  [CoinTosser's `main`](https://git.gtahub.st/pixl27/CoinTosser)). At the first Play the launcher prepares it from
  your own copy of the game, once: the game's PC program, then its graphics programs (about 11 minutes on a
  Ryzen 5 5500, progress in the status line). No `PLAY.cmd`, nothing to download: the Microsoft and NVIDIA files
  come from the `larp\` folder. larp stays in *Settings › Engine*.

## What's new in 2026.12.25

Since v2026.12.24 (release [v2026.12.25](https://github.com/pixl27/recity/releases/tag/v2026.12.25)):

- **Hustler as a second engine.** The launcher can start [Hustler](https://git.gtahub.st/pixl27/CoinTosser)
  (CoinTosser's renderer written for the PC) instead of larp, with ReCity's frame generator, Reflex and pacing
  ported into it and its stutter of every session fixed. Same route, no frame generation: about **29.5 game fps
  driving against 22.5** for larp, and the world after 61-83 s instead of 123-160 s. On foot in the street
  33-37 game fps, about 108 pictures a second with frame generation. Hustler is set up with its own `PLAY.cmd`
  in `hustler\` next to the launcher (it makes its programs from your copy, about 20 minutes once).
- **ReCity's own frame generator (MVFG)**, *larp* in the launcher: sharper when driving and the shadow under the
  car no longer flickers (ground blocks in the wrong light 4.9 % → 0.3 %). Its pictures follow the game's own
  clock: 89-93 % of them within 3 ms of the game's step instead of 64-72 %, for 4-6 ms more delay.
- **Faster build** (profile-guided): 24.8 → 26.0 game fps standing and on foot (+4.6 %), driving level.
- **DLSS model** in the launcher: *Sharp* (preset M, the default now), *Fast* (K) or Ray Reconstruction. On one
  standing scene: RR 26.2, M 27.8, K 29.3 game fps. Driving, RR + XeSS-FG 23.3 → M + ReCity's generator 24.3 fps.
- **Motion blur switch**: the game's blur is made for 25 fps and only smears the road with frame generation.
- **120 fps cap and a 3500 MB streaming budget** offered in the launcher.

Not checked yet: a long session with these settings.

## What's new in 2026.12.24

Since v2026.12.18.2 (release [v2026.12.24](https://github.com/pixl27/recity/releases/tag/v2026.12.24)):

- **Long frames while travelling fast are gone** in the flights measured: frames of 60 ms or more went from 12 and
  18 to none in two alternated pairs of runs, and the 99th percentile from 17.9 to 15.8 ms.
- **Shorter freeze when the world appears**: 0.85 s to 0.35 s on average, without the white flash.
- **DLSS Ray Reconstruction** (`LARP_RR=1`, on in the release's `launcher.json`, `nvngx_dlssd.dll` included), with the camera of the right frame.
- **About 350 MB less video memory** for the title's small buffers.
- **Fixes and translator work from vodka 0.7.3 to 0.9.0 and larp-more-better 0.8.0**, adapted to this engine.
- **Launcher**: a *Mods* card with switches for [StreetLaw](https://github.com/pixl27/StreetLaw).

Not checked yet: dense city, driving and night with the changes of 2026-12-24, and reflections by eye. The shader
translator changed, so the first start after an update compiles the shaders again.

## Tested on

Every figure here was measured on one PC. Your results depend on your hardware.

| | |
|---|---|
| CPU | AMD Ryzen 5 5500 |
| GPU | NVIDIA RTX 3060 Ti (8 GB) |
| RAM | 16 GB |
| Display | 1080p, 100 Hz, VSync off |
| Settings | DLSS Quality, XeSS frame generation (Auto), Reflex Boost, streaming memory 3000 MB; the rows of 25/12 with DLSS preset M, ReCity's generator and 3500 MB |

| Measure | Result |
|---|---|
| Game frame rate, walking around the city | roughly 20-25 fps |
| Frames shown with frame generation (3x / 4x) | about 60-85 per second |
| Controller to screen, median, XeSS 3x, walking | ~122 ms *Normal* → ~105 ms *Reduced* → ~97 ms *Minimal* (about 1 ms more per frame) |
| Generated frame gaps within 3 ms of ideal (VSync off) | 84-87 % |
| Camera lag when turning, with Frame Warp | about 47 % less, no measurable fps loss |
| Game frame rate driving, no frame generation | larp ~22.5 fps, Hustler ~29.5 fps |
| Hustler on foot in the street, ReCity's generator | 33-37 game fps, about 108 pictures shown per second |

Frame generation makes the game smooth and responsive for its base frame rate, but that base is still the limit:
with larp the game does not reach a native 30 fps on this hardware; with Hustler it is close to it when driving
and above it on foot.

## Download

Get the latest `ReCity-<version>-windows.zip` from [Releases](https://github.com/pixl27/recity/releases)
(mirror: [git.gtahub.st/pixl27/recity](https://git.gtahub.st/pixl27/recity/releases)). Each release lists the
SHA-256 of its zip and of `larp\ReCityGame.exe`.

## Install

1. Install the [.NET 9 Desktop Runtime (x64)](https://dotnet.microsoft.com/download/dotnet/9.0) if you don't have it.
2. Extract the zip to a folder of your own, not inside the game folder, on a drive with free space: the shader
   cache is written to `cache\` next to the launcher.
3. Run `ReCity.exe`. The first time, it asks for your game folder and remembers it.
4. Press **Play**. The first start compiles shaders and takes a while; later starts reuse `cache\`.

## The launcher

| Page | What it does |
|---|---|
| **Play** | Start the game, see whether everything it needs is in place, your play time and latest screenshots. The banner shows the artwork that ships with your copy of the game and your own screenshots. |
| **Screenshots** | Press **F12** while playing to save a screenshot (the launcher must stay open). Browse, copy, open or delete them. Xbox Game Bar captures of the game show up too. |
| **Sessions** | Every session with its length and the settings it used, totals, and a chart of the last 14 days. |
| **Settings** | Frame rate, frame generation (FSR, DLSS, XeSS), upscaler, resolution, NVIDIA Reflex and Frame Warp, world density, controllers, the NVIDIA shader heap, and your game folder. |
| **Updates** | Checks GitHub for a new release, downloads it, checks its SHA-256 and installs it. Your settings, saves, shader cache, screenshots and session history are kept. |

In game: **F12** screenshot · **F9** performance panel · **F10** larp's settings menu · **F7** first-person view ·
**Alt+Enter** full screen.

## What's in the release

| Path | Contents |
|---|---|
| `ReCity.exe`, `launcher.json` | The launcher and its settings (`Env` holds `LARP_*` switches passed to the game). |
| `larp\` | `ReCityGame.exe` (larp), DLSS and Ray Reconstruction, FSR, the D3D12 runtime, SDL3, replacement shaders. |
| `larp\dlssg_sm86\`, `winmm.dll`, `dlssg_sm86.ini` | DLSS and XeSS frame generation on RTX 20 and 30 cards (third-party). |
| `mods\` | VarIable Weather (third-party) and StreetLaw 0.1.0. Delete a mod's `.dll` to turn it off. |

Folders created next to the launcher: `data\` (saves, `settings.ini`), `cache\`, `logs\`, `screenshots\`.

## Caveats

- The first start compiles shaders and takes a while.
- Tuned and tested on NVIDIA; AMD is untested.
- Frame Warp's margin assumes a 16:9 screen.
- The frame-generation proxy (`dlssg_sm86`) and the weather mod are third-party; StreetLaw is experimental.
- Hustler needs Microsoft's [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe), and its keys are
  its own (`hustler\bin\bindings.ini`, F10 › Controls in the game).

Feedback and logs are welcome, especially from other graphics cards.

## Build from source

```powershell
cargo build --release -p larp                                   # larp.exe, shipped as larp\ReCityGame.exe
dotnet publish tools/launcher -c Release -r win-x64 --self-contained false -p:PublishSingleFile=true
```

The launcher is a WPF app (.NET 9) in [`tools/launcher`](tools/launcher). See
[docs/larpcity-README.md](docs/larpcity-README.md) for larp's own documentation (setup, troubleshooting,
controls, environment variables).

## Credits and license

ReCity is maintained by [pixl27](https://github.com/pixl27). It is a fork of
[LarpCity](https://github.com/larpcity/larp) and carries code adapted from vodka (`skuza-oss/vodka`) and
[larp-more-better](https://git.gtahub.st/larp-more-better/larp-more-better), both GPL-3.0-or-later; the commits that
port their work name the version or the commit it comes from. LarpCity's own documentation, with its license
notice, is in [docs/larpcity-README.md](docs/larpcity-README.md). The Hustler engine the launcher can start is
CoinTosser's (GPL-3.0-or-later); ReCity's changes to it are in [pixl27/CoinTosser](https://git.gtahub.st/pixl27/CoinTosser).
Licensed under GPL-3.0-or-later, see [LICENSE](LICENSE).
