# ReCity

ReCity is a fork of [LarpCity (`larp`)](https://github.com/larpcity/larp) that runs your own copy of the
Xbox Series build of GTA VI on Windows, with a launcher that sets the game up, keeps track of your sessions and
screenshots, and updates itself.

**No game files are included or downloaded.** You need your own copy of the game (the folder that contains
`game_scarlett_master.exe`). This project is not affiliated with or endorsed by the game's developer or publisher.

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
| `larp\` | `ReCityGame.exe` (larp), DLSS, FSR, the D3D12 runtime, SDL3, replacement shaders. |
| `larp\dlssg_sm86\`, `winmm.dll`, `dlssg_sm86.ini` | DLSS and XeSS frame generation on RTX 20 and 30 cards (third-party). |
| `mods\` | VarIable Weather (third-party). Empty the folder to turn it off. |

Folders created next to the launcher: `data\` (saves, `settings.ini`), `cache\`, `logs\`, `screenshots\`.

## Build from source

```powershell
cargo build --release -p larp                                   # larp.exe, shipped as larp\ReCityGame.exe
dotnet publish tools/launcher -c Release -r win-x64 --self-contained false -p:PublishSingleFile=true
```

The launcher is a WPF app (.NET 9) in [`tools/launcher`](tools/launcher). See
[docs/larpcity-README.md](docs/larpcity-README.md) for larp's own documentation (setup, troubleshooting,
controls, environment variables).

## Credits and license

ReCity builds on [LarpCity](https://github.com/larpcity/larp) and everything it credits: CNF's original `larp`,
[VIctory](https://github.com/Marvisak/VIctory), [Darner](https://github.com/tyr0nsur/Darner) and their
contributors. Full credits are in [docs/larpcity-README.md](docs/larpcity-README.md#credits-contributors--license).
Licensed under GPL-3.0-or-later, see [LICENSE](LICENSE).
