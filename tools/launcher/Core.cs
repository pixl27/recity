// What the launcher does, apart from its window: its configuration, larp's settings file, the checks
// before a start, the start itself and the end of a game, and the pads it sees.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

namespace LarpLauncher;

/// <summary>The launcher's own options, in launcher.json beside it.</summary>
public sealed class Config
{
    /// <summary>The folder of larp.exe, with fsr\, nvngx_dlss.dll, SDL3.dll and shader-replace\.</summary>
    /// Without launcher.json every folder is beside the launcher (the release's layout) and the game's folder is
    /// asked for at the first start (MainWindow.AskGameDir).
    public string LarpDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "larp");
    public string GameDir { get; set; } = "";
    public string DataDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "data");
    public string CacheDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "cache");
    public string LogDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "logs");
    /// <summary>
    /// What draws the game: "larp" (every call of the console translated) or "hustler" (CoinTosser's native PC
    /// renderer with ReCity's frame generator, Reflex and pacing in its hustler_game.dll). Both read the same
    /// saves and the same settings.ini.
    /// </summary>
    public string Engine { get; set; } = "larp";
    /// <summary>
    /// Hustler's folder, set up by its own PLAY.cmd: bin\hustler_vi.exe and bin\render.pack are made there from
    /// the player's copy. Windows keeps half of the compiled pipelines by the program's path: moving the folder
    /// compiles them all again.
    /// </summary>
    public string HustlerDir { get; set; } = Path.Combine(AppContext.BaseDirectory, "hustler");
    public string Console { get; set; } = "series-s";
    /// <summary>sdl: every pad SDL3 knows (Xbox, PlayStation, Switch Pro); xinput: Xbox pads only.</summary>
    public string Pads { get; set; } = "sdl";
    public bool PerfPanel { get; set; } = false;
    /// <summary>Close the launcher once the game runs.</summary>
    public bool CloseOnStart { get; set; } = false;
    /// <summary>Borderless over the monitor from the start (larp's display_mode; its own default is a window).</summary>
    public bool Fullscreen { get; set; } = true;
    /// <summary>
    /// The target in MB for the title's budgets of streamed textures and geometry by category (larp's
    /// --stream-budget); 0 leaves larp's own choice, a third of the card's memory on a card under 10 GiB.
    /// Since 09/12 (vodka G4-28, #2411) the target scales the ten category budgets only and the title's
    /// total pool stays its own (3 977 MB). Before, it lowered that pool: measured here on 07/12 and again
    /// on 09/12 (runs v13c1, jb1, v13off2), at 2 418 MB the title's streaming thread asked again without end,
    /// 12-66 million refusals a minute (73 % of a processor on 07/12); with the category target, none
    /// (runs p2off, p2c), the card at 5.9 GB of its 7.2 GB budget.
    /// </summary>
    public int StreamBudgetMb { get; set; } = 0;
    /// <summary>
    /// NVIDIA Reflex 2 Frame Warp (larp's frame_warp): "off", or "4" for the cap measured on 13/12 (FrameWarp.Switches).
    /// </summary>
    public string FrameWarp { get; set; } = "off";
    /// <summary>
    /// Frame generation's card pacing (larp's LARP_FG_CARD_PACE, targets measured on 13-14/12; CardPace.Switches):
    /// "off", "12" (the default: about 15-25 ms less from the pads to the screen at no measured frame time cost
    /// against 12 alone) or "8" (about 30 ms less, but about 1 ms a frame slower than "12"); both with the kick
    /// (LARP_FG_CARD_PACE_KICK=2), "8" also with LARP_SEND_AS_PREPARED=1.
    /// </summary>
    public string CardPace { get; set; } = "12";
    /// <summary>
    /// Larp's own switches (LARP_NAME → value, docs/environment-variables.md) given to the game at each start,
    /// e.g. "LARP_STATE_DEDUP": "0". Written by hand in launcher.json: the launcher clears every LARP_* variable
    /// it inherits, so this is the only way a switch reaches a game started from here. The folders, the log
    /// level, the display mode and the pads stay the launcher's own.
    /// </summary>
    /// A value may be written as text, a number or true/false ("0" and 0 are the same switch).
    public Dictionary<string, JsonElement> Env { get; set; } = new();

    /// <summary>Ask GitHub for the latest release when the window opens (Updater).</summary>
    public bool CheckUpdates { get; set; } = true;

    /// <summary>A switch of <see cref="Env"/> the window shows as on or off: on for `1`, `on`, `true` or `yes`.</summary>
    public bool SwitchOn(string name) =>
        Switches().Any(e => e.Key == name && e.Value.ToLowerInvariant() is "1" or "on" or "true" or "yes");
    /// <summary>A switch's value, empty where <see cref="Env"/> has none.</summary>
    public string Switch(string name) => Switches().FirstOrDefault(e => e.Key == name).Value ?? "";
    public void SetSwitch(string name, string value)
    {
        foreach (var key in Env.Keys.Where(k => k.Trim().ToUpperInvariant() == name).ToList()) Env.Remove(key);
        Env[name] = JsonSerializer.SerializeToElement(value);
        Save();
    }

    /// <summary>The Env entries as the game gets them: names starting with LARP_, in capitals, with a value.</summary>
    public List<KeyValuePair<string, string>> Switches()
    {
        var found = new List<KeyValuePair<string, string>>();
        foreach (var e in Env ?? new())
        {
            var name = e.Key.Trim().ToUpperInvariant();
            var value = e.Value.ValueKind switch
            {
                JsonValueKind.String => e.Value.GetString() ?? "",
                JsonValueKind.Number => e.Value.GetRawText(),
                JsonValueKind.True => "1",
                JsonValueKind.False => "0",
                _ => "",
            };
            if (name.StartsWith("LARP_", StringComparison.Ordinal) && value.Trim().Length > 0)
                found.Add(new(name, value.Trim()));
        }
        return found;
    }

    /// <summary>
    /// Why launcher.json was there and could not be read (a mistake while editing it by hand), else null. The
    /// defaults are then in use, with other folders than the file names: nothing is saved over the file and no
    /// game is started until it is mended, so a typing mistake cannot point the game at another cache.
    /// </summary>
    public static string? Unreadable { get; private set; }

    /// <summary>The game executable: ReCityGame.exe, or larp.exe in a folder built before the rename.</summary>
    public string LarpExe => File.Exists(Path.Combine(LarpDir, Game.ExeName)) || !File.Exists(Path.Combine(LarpDir, "larp.exe"))
        ? Path.Combine(LarpDir, Game.ExeName) : Path.Combine(LarpDir, "larp.exe");
    [JsonIgnore] public string HustlerExe => Path.Combine(HustlerDir, "bin", "hustler_vi.exe");
    [JsonIgnore] public bool HustlerReady => File.Exists(HustlerExe) && File.Exists(Path.Combine(HustlerDir, "bin", "render.pack"))
        && !File.Exists(Path.Combine(HustlerDir, "bin", "setup.txt"));
    [JsonIgnore] public bool Hustler => Engine == "hustler" && HustlerReady;
    public string GameExe => Path.Combine(GameDir, "game_scarlett_master.exe");
    public string SettingsFile => Path.Combine(DataDir, "7952987A", "settings.ini");

    static string FilePath => Path.Combine(AppContext.BaseDirectory, "launcher.json");
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public static Config Load()
    {
        try
        {
            if (File.Exists(FilePath))
                return JsonSerializer.Deserialize<Config>(File.ReadAllText(FilePath)) ?? new Config();
        }
        catch (Exception e)
        {
            Unreadable = e.Message;
            Log.Line($"launcher.json not read ({e.Message}): defaults shown, the file is left as it is and no game is started until it is mended");
        }
        return new Config();
    }

    public void Save()
    {
        if (Unreadable != null) return;
        try { File.WriteAllText(FilePath, JsonSerializer.Serialize(this, Json)); }
        catch (Exception e) { Log.Line($"launcher.json not written: {e.Message}"); }
    }
}

/// <summary>The launcher's log, launcher.log in the log folder.</summary>
public static class Log
{
    public static string Dir = @"E:\larp\runs\jeu";

    public static void Line(string text)
    {
        try
        {
            Directory.CreateDirectory(Dir);
            File.AppendAllText(Path.Combine(Dir, "launcher.log"), $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {text}\n");
        }
        catch { }
    }
}

/// <summary>
/// larp's settings file, kept as its lines: a value set replaces its one `key = value` line (the last one
/// of that key, as larp reads it) and every comment stays; a key not in the file goes after the last entry
/// of [picture], as larp's own menu puts it.
/// </summary>
public sealed class Ini
{
    readonly string path;
    readonly List<string> lines;
    readonly string newline;

    Ini(string path, string text)
    {
        this.path = path;
        newline = text.Contains("\r\n") ? "\r\n" : "\n";
        lines = text.Replace("\r\n", "\n").Split('\n').ToList();
        if (lines.Count > 0 && lines[^1].Length == 0) lines.RemoveAt(lines.Count - 1);
    }

    public static Ini Open(string path) => new(path, File.Exists(path) ? File.ReadAllText(path) : "[picture]\n");

    static (string key, string value)? Entry(string line)
    {
        var t = line.Trim();
        if (t.Length == 0 || t[0] == ';' || t[0] == '#' || t[0] == '[') return null;
        var eq = t.IndexOf('=');
        if (eq < 0) return null;
        var value = t[(eq + 1)..];
        var cut = value.IndexOfAny(new[] { ';', '#' });
        if (cut >= 0) value = value[..cut];
        return (t[..eq].Trim(), value.Trim());
    }

    /// <summary>
    /// The value of the last line of `key` or of one of its `old` names (larp reads a line of an old key as
    /// one of the current key), "default" where there is none.
    /// </summary>
    public string Get(string key, params string[] old)
    {
        for (int i = lines.Count - 1; i >= 0; i--)
            if (Entry(lines[i]) is { } e && (e.key == key || old.Contains(e.key))) return e.value;
        return "default";
    }

    /// <summary>Every line of the old key `old` named `key`, its value and comment kept, as larp saves it.</summary>
    public void Rename(string old, string key)
    {
        for (int i = 0; i < lines.Count; i++)
            if (Entry(lines[i]) is { } e && e.key == old)
            {
                int at = lines[i].IndexOf(old, StringComparison.Ordinal);
                lines[i] = lines[i][..at] + key + lines[i][(at + old.Length)..];
            }
    }

    /// <summary>The last line of `key` set to `value`; with none, a line added at the end of `section`.</summary>
    public void Set(string key, string value, string section = "picture")
    {
        var line = $"{key} = {value}";
        for (int i = lines.Count - 1; i >= 0; i--)
            if (Entry(lines[i]) is { } e && e.key == key) { lines[i] = line; return; }
        var head = $"[{section}]";
        int start = lines.FindIndex(l => l.Trim() == head);
        if (start < 0) { lines.Add(""); lines.Add(head); lines.Add(line); return; }
        int end = lines.FindIndex(start + 1, l => l.TrimStart().StartsWith('['));
        if (end < 0) end = lines.Count;
        int after = start;
        for (int i = end - 1; i > start; i--)
            if (Entry(lines[i]) is not null) { after = i; break; }
        lines.Insert(after + 1, line);
    }

    /// <summary>Takes every line of `key` out. True if there was one.</summary>
    public bool Remove(string key) => lines.RemoveAll(l => Entry(l) is { } e && e.key == key) > 0;

    public void Save()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var text = string.Join(newline, lines) + newline;
        var tmp = path + ".new";
        File.WriteAllText(tmp, text, new UTF8Encoding(false));
        File.Move(tmp, path, true);
    }
}

/// <summary>
/// The file of larp's own menu, menu_style.ini beside the settings file: plain `key = value` lines without
/// sections, the last line of a key counting. `larp run` takes the start options from it (controls,
/// prompts) where no variable names them. A key at its default is taken out, as larp's menu does.
/// </summary>
public sealed class MenuFile
{
    readonly string path;
    readonly List<string> lines;
    readonly string newline;
    bool changed;

    MenuFile(string path, string text)
    {
        this.path = path;
        newline = text.Contains("\r\n") ? "\r\n" : "\n";
        lines = text.Replace("\r\n", "\n").Split('\n').ToList();
        if (lines.Count > 0 && lines[^1].Length == 0) lines.RemoveAt(lines.Count - 1);
    }

    public static string Beside(string settingsFile) => Path.Combine(Path.GetDirectoryName(settingsFile) ?? "", "menu_style.ini");

    public static MenuFile Open(string path) => new(path, File.Exists(path) ? File.ReadAllText(path) : "");

    static (string key, string value)? Entry(string line)
    {
        var eq = line.IndexOf('=');
        if (eq < 0) return null;
        var key = line[..eq].Trim();
        var value = line[(eq + 1)..].Trim();
        return key.Length == 0 || value.Length == 0 ? null : (key, value);
    }

    /// <summary>The value of `key`, or null where the file has none.</summary>
    public string? Get(string key)
    {
        for (int i = lines.Count - 1; i >= 0; i--)
            if (Entry(lines[i]) is { } e && e.key == key) return e.value;
        return null;
    }

    /// <summary>`key = value` as the one line of that key; null takes the key out.</summary>
    public void Set(string key, string? value)
    {
        if (Get(key) == value) return;
        lines.RemoveAll(l => Entry(l) is { } e && e.key == key);
        if (value is not null) lines.Add($"{key} = {value}");
        changed = true;
    }

    /// <summary>Written only when a value changed: a start that changes nothing makes no file.</summary>
    public void Save()
    {
        if (!changed) return;
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var text = lines.Count == 0 ? "" : string.Join(newline, lines) + newline;
        var tmp = path + ".new";
        File.WriteAllText(tmp, text, new UTF8Encoding(false));
        File.Move(tmp, path, true);
        changed = false;
    }
}

/// <summary>
/// The launcher's choices, as larp's settings file names them: read with larp's own defaults (and 1080p for
/// the title's 4K), written back as `key = value` lines. The Play button and `--start` both go through it.
/// </summary>
public sealed class Choices
{
    public string Fps = "default", Fg = "off", Reflex = "on", Res = "1920x1080", Upscaler = "dlss", Mode = "performance";
    public bool Vsync;

    /// <summary>
    /// The other options the launcher shows, by larp's key: kept as the files have them (`default` for a
    /// settings key the file leaves alone, `auto` for a start option of the menu's file) and written only
    /// once changed here. So a start changes none of them, a key the file does not have stays out of it, and
    /// a value larp's own menu set that the launcher does not offer (frame_pacing = 3) is kept.
    /// </summary>
    public static readonly string[] MoreKeys =
    {
        "frame_pacing", "upscaler_sharpening", "texture_detail", "vignette", "first_person", "weather_fix",
        "pedestrian_density", "traffic_density", "object_detail_distance", "motion_blur",
    };
    public static readonly string[] MenuKeys = { "controls", "prompts" };
    /// <summary>
    /// A key's name before larp renamed it (#2309): a file not saved by larp's menu since may still have
    /// `lod_scale = default`, which larp reads as the object detail distance. Read under either name;
    /// renamed in place before a change here is written, so the line larp reads last is the one written.
    /// </summary>
    static readonly Dictionary<string, string> OldKeys = new() { ["object_detail_distance"] = "lod_scale" };
    readonly Dictionary<string, string> more = new();
    readonly HashSet<string> moreChanged = new();
    /// <summary>
    /// The pictures shown to each of the title's (2x to 4x here; a file's 5x or 6x is kept). FSR makes one
    /// whatever this says.
    /// </summary>
    public string Times = "2x";

    public string More(string key) => more.TryGetValue(key, out var v) ? v : MenuKeys.Contains(key) ? "auto" : "default";

    /// <summary>
    /// The choice a density row shows for the file's `value`, in any form larp reads it: a choice's text
    /// (`50%`, any case) or its part as a number (`0.5`, `1`, `1.0`). `offered` are the row's choices below
    /// 100%; 100% is larp's default and shows as `default`. Any other value comes back as it is, lighting
    /// no segment (the file keeps it until a choice is made).
    /// </summary>
    public static string DensityShown(string value, params string[] offered)
    {
        var v = value.Trim();
        if (v.Equals("default", StringComparison.OrdinalIgnoreCase)) return "default";
        bool number = double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out var n);
        foreach (var choice in offered.Append("100%"))
        {
            var part = double.Parse(choice.TrimEnd('%'), CultureInfo.InvariantCulture) / 100;
            if (v.Equals(choice, StringComparison.OrdinalIgnoreCase) || (number && Math.Abs(n - part) < 1e-4))
                return choice == "100%" ? "default" : choice;
        }
        return value;
    }

    public void SetMore(string key, string value)
    {
        more[key] = value;
        moreChanged.Add(key);
    }

    /// <summary>
    /// `larpDir`, the folder of larp.exe, tells DLSS from XeSS: larp's settings name `dlss` for both, the
    /// proxy's own INI there names the engine (DlssFg.Engine).
    /// </summary>
    public static Choices Read(Ini ini, MenuFile menu, string? larpDir = null)
    {
        string V(string key, string fallback) { var v = ini.Get(key); return v == "default" ? fallback : v; }
        var c = Core(ini, V);
        foreach (var key in MoreKeys) c.more[key] = OldKeys.TryGetValue(key, out var old) ? ini.Get(key, old) : ini.Get(key);
        foreach (var key in MenuKeys) c.more[key] = menu.Get(key) ?? "auto";
        var asked = ini.Get("frame_generation");
        if (asked is "3x" or "4x" or "5x" or "6x" or "auto") c.Times = asked;
        if (c.Fg == "dlss" && larpDir is not null && DlssFg.Engine(larpDir) == "xess") c.Fg = "xess";
        return c;
    }

    static Choices Core(Ini ini, Func<string, string, string> V)
    {
        return new Choices
        {
            // 40 and 60 break the picture (blocky shadows, golden hair; run f40 of 06/12): back to 30.
            Fps = ini.Get("frame_rate") is "40" or "60" ? "30" : ini.Get("frame_rate"),
            Fg = V("frame_generation", "off") == "off" ? "off" : V("frame_generator", "fsr") switch { "dlss" => "dlss", "mvfg" => "mvfg", _ => "fsr" },
            Vsync = V("vsync", "off") == "on",
            Reflex = V("reflex", "on"),
            // The title's own output is 4K; every measured run here was at the screen's 1080p.
            Res = V("resolution", "1920x1080"),
            Upscaler = V("upscaler", "dlss"),
            Mode = V("upscaler_mode", "performance"),
        };
    }

    public void Write(string settingsFile, string? larpDir = null)
    {
        var ini = Ini.Open(settingsFile);
        ini.Set("frame_rate", Fps);
        // XeSS-FG makes three pictures at most (the proxy's limit).
        if (Fg == "xess" && Times is "5x" or "6x") Times = "4x";
        ini.Set("frame_generation", Fg == "off" || Upscaler == "off" ? "off" : Times);
        // XeSS is the proxy's engine behind larp's `dlss` generator.
        if (Fg != "off") ini.Set("frame_generator", Fg == "xess" ? "dlss" : Fg);
        if (larpDir is not null && Fg is "dlss" or "xess")
        {
            try { DlssFg.SetEngine(larpDir, Fg); }
            catch (Exception e) { Log.Line($"dlssg_sm86.ini not written: {e.Message}"); }
        }
        ini.Set("vsync", Vsync ? "on" : "off");
        // The full screen switch of earlier builds: larp names it display_mode now, given at the start
        // (Game.Start); the old line is a key larp no longer knows.
        ini.Remove("fullscreen");
        ini.Set("reflex", Reflex);
        ini.Set("resolution", Res);
        ini.Set("upscaler", Upscaler);
        ini.Set("upscaler_mode", Mode);
        foreach (var key in MoreKeys.Where(moreChanged.Contains))
        {
            if (OldKeys.TryGetValue(key, out var old)) ini.Rename(old, key);
            ini.Set(key, more[key]);
        }
        ini.Save();
        var menu = MenuFile.Open(MenuFile.Beside(settingsFile));
        foreach (var key in MenuKeys.Where(moreChanged.Contains)) menu.Set(key, more[key] == "auto" ? null : more[key]);
        menu.Save();
        var others = string.Join(", ", MoreKeys.Concat(MenuKeys).Where(moreChanged.Contains).Select(k => $"{k} {more[k]}"));
        Log.Line($"settings.ini: frame_rate {Fps}, frame generation {Fg}{(Fg is "dlss" or "xess" or "mvfg" ? " " + Times : "")}, vsync {Vsync}, reflex {Reflex}, resolution {Res}, upscaler {Upscaler} {Mode}{(others.Length > 0 ? "; changed here: " + others : "")}");
    }
}

/// <summary>
/// StreetLaw: the police and street behaviour mod of mods/streetlaw, a DLL the game loads from `&lt;root&gt;\mods`,
/// the root being the folder above the game executable's (apps/larp/src/mods.rs). Its file StreetLaw.ini is read
/// when the game starts: `enabled` is the whole mod (at 0 it leaves before it hooks anything, lib.rs start),
/// `protect_player` the cases opened for a ped that attacks the player, `incidents` the street fights it starts
/// itself. A line that is missing counts as the mod's own default: on, but for `protect_player`.
/// </summary>
public static class StreetLaw
{
    public static string Dir(string larpDir) =>
        Path.Combine(Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(larpDir))) ?? larpDir, "mods");
    public static string Dll(string larpDir) => Path.Combine(Dir(larpDir), "StreetLaw.dll");
    public static string IniFile(string larpDir) => Path.Combine(Dir(larpDir), "StreetLaw.ini");
    public static bool Ready(string larpDir) => File.Exists(Dll(larpDir)) && File.Exists(IniFile(larpDir));

    /// <summary>The section of each key the launcher writes, for a file that lost the line.</summary>
    static readonly Dictionary<string, string> Sections = new()
    {
        ["enabled"] = "general", ["protect_player"] = "police", ["incidents"] = "street",
    };

    /// <summary>The switch `key` as the mod reads it (config.rs flag); false without the mod's files.</summary>
    public static bool Flag(string larpDir, string key)
    {
        if (!Ready(larpDir)) return false;
        try
        {
            return Ini.Open(IniFile(larpDir)).Get(key).Trim().ToLowerInvariant() switch
            {
                "0" or "off" or "false" or "no" => false,
                "1" or "on" or "true" or "yes" => true,
                // No line, or one the mod cannot read: its own default (config.rs).
                _ => key != "protect_player",
            };
        }
        catch (Exception e) { Log.Line($"StreetLaw: {IniFile(larpDir)} not read: {e.Message}"); return false; }
    }

    /// <summary>The whole mod on: its files are there and `enabled` is not 0.</summary>
    public static bool On(string larpDir) => Flag(larpDir, "enabled");

    /// <summary>`key = 1` or `0` in the mod's file. False if not written.</summary>
    public static bool Set(string larpDir, string key, bool on)
    {
        if (!Ready(larpDir)) return false;
        try
        {
            var ini = Ini.Open(IniFile(larpDir));
            ini.Set(key, on ? "1" : "0", Sections[key]);
            ini.Save();
            Log.Line($"StreetLaw: {key} = {(on ? 1 : 0)}");
            return true;
        }
        catch (Exception e) { Log.Line($"StreetLaw: {key} not written: {e.Message}"); return false; }
    }
}

/// <summary>
/// Carnage (28/12): the violence mod (https://github.com/pixl27/Carnage), a DLL loaded from `&lt;root&gt;\mods` like
/// StreetLaw. Its file Carnage.ini is read when the game starts; a line that is missing counts as the mod's own default.
/// </summary>
public static class Carnage
{
    public static string Dll(string larpDir) => Path.Combine(StreetLaw.Dir(larpDir), "Carnage.dll");
    public static string IniFile(string larpDir) => Path.Combine(StreetLaw.Dir(larpDir), "Carnage.ini");
    public static bool Ready(string larpDir) => File.Exists(Dll(larpDir)) && File.Exists(IniFile(larpDir));

    /// <summary>The section and the mod's default of each key the launcher writes.</summary>
    static readonly Dictionary<string, (string Section, string Default)> Keys = new()
    {
        ["enabled"] = ("general", "1"), ["gore"] = ("gore", "extreme"), ["finishers"] = ("finishers", "1"), ["when"] = ("finishers", "weak"),
        ["cinematics"] = ("cinema", "always"), ["kill_cam"] = ("cinema", "last"), ["slow_motion"] = ("cinema", "1"),
        ["damage_dealt"] = ("combat", "1.25"), ["damage_taken"] = ("combat", "1.0"),
    };

    public static string Get(string larpDir, string key)
    {
        if (!Ready(larpDir)) return "";
        try
        {
            var v = Ini.Open(IniFile(larpDir)).Get(key).Trim().ToLowerInvariant();
            return v.Length > 0 ? v : Keys[key].Default;
        }
        catch (Exception e) { Log.Line($"Carnage: {IniFile(larpDir)} not read: {e.Message}"); return ""; }
    }

    public static bool Flag(string larpDir, string key) => Get(larpDir, key) is not ("" or "0" or "off" or "false" or "no");
    public static bool On(string larpDir) => Flag(larpDir, "enabled");

    /// <summary>A number of the file as one of the launcher's choices, "" when it is none of them.</summary>
    public static string Number(string larpDir, string key) =>
        double.TryParse(Get(larpDir, key), NumberStyles.Float, CultureInfo.InvariantCulture, out var n)
            ? n.ToString("0.##", CultureInfo.InvariantCulture) : "";

    public static bool Set(string larpDir, string key, string value)
    {
        if (!Ready(larpDir)) return false;
        try
        {
            var ini = Ini.Open(IniFile(larpDir));
            ini.Set(key, value, Keys[key].Section);
            ini.Save();
            Log.Line($"Carnage: {key} = {value}");
            return true;
        }
        catch (Exception e) { Log.Line($"Carnage: {key} not written: {e.Message}"); return false; }
    }
}

/// <summary>
/// NVIDIA Reflex 2 Frame Warp: larp turns each shown picture, the generated ones too, to the camera the right
/// stick asks for at its show (NGX feature 15, nvngx_latewarp.dll beside larp.exe or in its dlss\ folder).
/// "4" is the cap the player chose on 13/12: LARP_FRAME_WARP_MAX_DEG 15, about 4 degrees at most in third
/// person at 22 fps, turned about the lens (LARP_FRAME_WARP_ORBIT=off: no holes around the character).
/// Measured that day on full-stick turns under XeSS 3x (bench E:\larp\jeu-fw, run gO15a): 43 % of the turn's
/// latency removed, a thin strip at the screen's edge repeated while turning fast, no fps change.
/// From 14/12 it comes with LARP_OVERSCAN 144 (larp's output_mode.rs): the title renders 144 px more on each side
/// of a 16:9 output with the DLSS scale lowered to keep the pixels rendered, only the middle is shown, and the
/// turn stays within that margin (about 4 degrees), so the edge shows rendered pixels, not a repeated strip.
/// The middle shown is then rendered at 0.623 of its width and height under DLSS Quality (0.667 without), about
/// 0.54 under Balanced; with the title's own upscaler (no DLSS/FSR answer) the scale is not lowered and 15 % more
/// pixels are rendered. Measured (runs os2, osb1/osp1/osb2/osp2, osl1): no side strip, 47 % of the turn's latency
/// removed, no fps change within about 1 fps (the walk's turns land differently each run); within each pair +3-4 %
/// draws and +1-2 % card time a present, so about 1 % expected. A band stays in the top or bottom corner on the
/// side turned to: 10 to 40 px seen in the turn stills of osp1/osp2, about 35 px by geometry at the 4 degree cap.
/// Since 14/12 13:00 larp fills it with a mirrored margin of 64 rows above and below (none at the sides) under the
/// overscan (run osc1: corners continuous at 3.5-4 degrees; 0.28 ms of card a turned picture instead of 0.16).
/// </summary>
public static class FrameWarp
{
    public const string Dll = "nvngx_latewarp.dll";

    public static bool Ready(string larpDir) =>
        File.Exists(Path.Combine(larpDir, Dll)) || File.Exists(Path.Combine(larpDir, "dlss", Dll));

    /// <summary>The variables a start gives for `choice`: off when it is off or the DLL is missing.</summary>
    public static List<KeyValuePair<string, string>> Switches(string choice, string larpDir)
    {
        var on = choice == "4" && Ready(larpDir);
        if (choice == "4" && !on) Log.Line($"frame warp: {Dll} not found beside {larpDir}, started off");
        var s = new List<KeyValuePair<string, string>> { new("LARP_FRAME_WARP", on ? "on" : "off") };
        if (on)
        {
            s.Add(new("LARP_FRAME_WARP_FG", "all"));
            s.Add(new("LARP_FRAME_WARP_ORBIT", "off"));
            s.Add(new("LARP_FRAME_WARP_MAX_DEG", "15"));
        }
        s.Add(new("LARP_OVERSCAN", on ? "144" : "0"));
        return s;
    }
}

/// <summary>
/// Prepares Hustler the first time it is played, the way its PLAY.cmd does, from the player's own game folder: the
/// Microsoft and NVIDIA files copied from the larp folder (the same files, no download), the game's PC program
/// (hustler.exe pc-program, under a second) and the graphics programs (shadermaker.exe make, about 11 minutes on a
/// Ryzen 5 5500). bin\setup.txt stays while it works, so a half-made render.pack is never taken as ready; a closed
/// launcher goes on from shadermaker's cache the next time.
/// </summary>
public static class HustlerSetup
{
    public static string Bin(Config c) => Path.Combine(c.HustlerDir, "bin");
    public static string Marker(Config c) => Path.Combine(Bin(c), "setup.txt");

    /// <summary>The files of the port that make the rest are there.</summary>
    public static bool CanSetup(Config c) =>
        new[] { "hustler.exe", "shadermaker.exe", "hustler_game.dll" }.All(f => File.Exists(Path.Combine(Bin(c), f)));

    /// <summary>Microsoft's Visual C++ runtime, which Hustler's programs need.</summary>
    public static string? MissingRuntime() =>
        new[] { "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll" }
            .FirstOrDefault(f => !File.Exists(Path.Combine(Environment.SystemDirectory, f)));

    public static async Task Run(Config c, Action<string> status)
    {
        var bin = Bin(c);
        if (MissingRuntime() is string dll)
            throw new InvalidOperationException($"Microsoft's Visual C++ runtime is missing ({dll}): install https://aka.ms/vs/17/release/vc_redist.x64.exe, then press Play again");
        if (!File.Exists(c.GameExe) || !File.Exists(Path.Combine(c.GameDir, "shaders.rpf")))
            throw new InvalidOperationException($"no whole game in {c.GameDir} (game_scarlett_master.exe and shaders.rpf)");
        File.WriteAllText(Marker(c), "Hustler is being prepared; this file goes when it is done.\n");
        Directory.CreateDirectory(c.LogDir);
        var log = Path.Combine(c.LogDir, "hustler-setup.log");
        Log.Line($"hustler setup: {bin} from {c.GameDir}, output in {log}");

        status("Copying the Microsoft and NVIDIA files");
        Copy(Path.Combine(c.LarpDir, "D3D12", "D3D12Core.dll"), Path.Combine(bin, "D3D12", "D3D12Core.dll"), true);
        Copy(Path.Combine(c.LarpDir, "nvngx_dlss.dll"), Path.Combine(bin, "dlss", "nvngx_dlss.dll"), false);
        Copy(Path.Combine(c.LarpDir, "nvngx_dlssd.dll"), Path.Combine(bin, "dlss", "nvngx_dlssd.dll"), false);

        status("Making the game's PC program");
        await Tool(Path.Combine(bin, "hustler.exe"), $"pc-program \"{c.GameExe}\" \"{c.HustlerExe}\" d137", c.HustlerDir, log, _ => { });

        status("Making the graphics programs, once: about 11 minutes");
        var threads = Environment.GetEnvironmentVariable("SHADER_THREADS") is string t && int.TryParse(t, out var n) ? $" --threads {n}" : "";
        await Tool(Path.Combine(bin, "shadermaker.exe"),
            $"make \"{c.GameDir}\" \"{Path.Combine(bin, "render.pack")}\" --cache \"{Path.Combine(c.HustlerDir, "cache")}\"{threads}",
            c.HustlerDir, log, line =>
            {
                // shadermaker's progress: "  992 of 25905 programs (3%), about 6 minutes left".
                if (line.Contains(" programs (") && line.Contains('%'))
                    status($"Making the graphics programs, once: {line.Trim()}");
            });
        File.Delete(Marker(c));
        Log.Line("hustler setup: done");
    }

    static void Copy(string from, string to, bool needed)
    {
        if (File.Exists(to)) return;
        if (!File.Exists(from))
        {
            if (needed) throw new InvalidOperationException($"{from} is missing: unpack the whole download again");
            return;
        }
        Directory.CreateDirectory(Path.GetDirectoryName(to)!);
        File.Copy(from, to);
    }

    static async Task Tool(string exe, string args, string dir, string log, Action<string> line)
    {
        var psi = new ProcessStartInfo(exe, args)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = dir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var key in psi.Environment.Keys.Where(k => k.StartsWith("LARP_", StringComparison.OrdinalIgnoreCase)).ToList())
            psi.Environment.Remove(key);
        using var w = new StreamWriter(log, append: true) { AutoFlush = true };
        var gate = new object();
        void Take(string? s)
        {
            if (s == null) return;
            lock (gate) w.WriteLine(s);
            line(s);
        }
        lock (gate) w.WriteLine($"> {Path.GetFileName(exe)} {args}");
        using var p = Process.Start(psi) ?? throw new InvalidOperationException($"{exe} does not start");
        p.OutputDataReceived += (_, e) => Take(e.Data);
        p.ErrorDataReceived += (_, e) => Take(e.Data);
        p.BeginOutputReadLine();
        p.BeginErrorReadLine();
        await p.WaitForExitAsync();
        p.WaitForExit();
        lock (gate) w.WriteLine($"< exit {p.ExitCode}");
        if (p.ExitCode != 0)
            throw new InvalidOperationException($"{Path.GetFileName(exe)} ended with code {p.ExitCode}: see {log}");
    }
}

/// <summary>
/// Frame generation's card pacing (larp's crates/larp-gpu/src/cardpace.rs): while frames are generated, the
/// game's tick sleeps before reading the pads for as long as keeps about 12 ms ("12", Réduite) or 8 ms ("8",
/// Minimale) of the game's work of a frame still queued on the card when the next frame begins, instead of up to a
/// whole frame. Measured on 14/12 (bench E:\larp\jeu-fw, XeSS 3x, the walk, runs on its route, series 11 against
/// b11_cb and series 10 against a10_c/a10_o): pads read to the game's picture on the screen p50 / p90
/// - 12 ms: 117.8 and 119.2 / 141.0 and 140.2 ms against 139.1 / 153.1; frame time at equal draws -0.27 ms and
///   -1.0 to +1.2 in the bins over 8,500 draws; shown gaps within 3 ms 89.5 and 85.7 % against 88.2 and 82.5;
/// - 8 ms: 107.6, 108.5, 110.8 / 133-135 against 137-141 / 148-153; frame time +0.4 to +0.6 ms on average but
///   +2.2 to +3.8 in the bins over 8,500 draws (every series since 13/12), gaps within 3 ms 2 to 8 points lower.
/// Under the multiplier auto from E:\larp\jeu (series 12), 12 ms: 3x 113.5 and 116.6 / 127.7 and 131.2 against
/// 139.2 and 138.9 / 148.8 and 151.4; frame time +0.54 ms, +1.2 to +1.5 over 8,500 draws; 209 and 579 frames at 4x
/// against none; gaps within 3 ms at 3x 84.9 and 87.8 % against 90.5 and 91.0.
/// Both targets go with LARP_FG_CARD_PACE_KICK=2 (a frame begun over the target makes the next tick sleep half the
/// excess more, once). Series 16 (14/12, one exe, multiplier auto, 3x, 190-235 s): 12 ms 113.2 and 115.8 / 132.4 and
/// 130.4; 12 ms + kick 105.4 and 104.2 / 122.7 and 119.7 at the same frame time (-0.06 ms at equal draws, none over
/// 8,500 draws); 8 ms + kick 99.4 and 95.0 / 111.6 and 111.5, +1.0 ms a frame against 12 + kick (+1.3 to +1.8 over
/// 8,000 draws) and about 13 % of frames at 4x; off 128.4 and 128.7 / 148.7 and 144.2.
/// Minimale also gives LARP_SEND_AS_PREPARED=1. Series 17 (LARP_CARD_CLOCK=1): the card has nothing of ours to run
/// 0.1-0.6 ms a frame at 12 + kick, 0.4-1.1 at 8 + kick, 1.5-2.6 at 4 + kick: at 8 far less than the frame time it
/// costs, so why a low target costs is not established. Series 18 (14/12, 190-235 s, 3x): 8 + kick + send as prepared 101.7 and 100.8 / 112.9 and
/// 112.2 against 8 + kick 103.0 and 102.4 / 117.1 and 117.3 and 12 + kick 107.7 and 107.5 / 119.3 and 122.7; frame
/// time at equal draws (190-295 s) -2.33 ms against 8 + kick, +0.95 against 12 + kick; send as prepared with 12 + kick
/// +1.18 ms (one run on the route), so not for Réduite. Shots at 176 and 205 s clean. Series 19 (14/12, with an
/// adjacent off arm, 190-235 s, 3x): off 121.6 and 123.8 / 139.0 and 136.4; 12 + kick 106.2 and 104.8 / 115.0 and
/// 121.5, -0.11 ms a frame against off; 8 + kick + send as prepared 98.9 and 99.6 / 111.2 and 112.8, +1.58 ms against
/// off and +2.24 against 12 + kick; send as prepared with 12 + kick 110.3 and 109.1 / 125.8 and 123.9. Series 20:
/// 12 + kick 107.2 and 105.3 / 118.1 and 123.4; 8 + kick + send as prepared 98.7 and 95.2 / 111.8 and 113.7, +0.17 ms
/// a frame against 12 + kick; parts 2 against 3: -1.30 (series 19) and +1.38 ms (series 20), so 3 kept.
/// </summary>
public static class CardPace
{
    /// <summary>The variables a start gives for `choice`.</summary>
    public static List<KeyValuePair<string, string>> Switches(string choice) => choice switch
    {
        "12" => new() { new("LARP_FG_CARD_PACE", "12"), new("LARP_FG_CARD_PACE_KICK", "2") },
        // With so short a queue the card waits for larp's preparing of the next submission; sending a large title
        // submission in groups as they are prepared feeds it (series 18: -2.3 ms a frame against 8 ms + kick alone).
        "8" => new() { new("LARP_FG_CARD_PACE", "8"), new("LARP_FG_CARD_PACE_KICK", "2"), new("LARP_SEND_AS_PREPARED", "1") },
        _ => new() { new("LARP_FG_CARD_PACE", "off") },
    };
}

/// <summary>
/// DLSS frame generation on an RTX 30 / 20 card through dlssg_for_sm86 (github.com/sdli1995/dlssg_for_sm86),
/// set beside larp.exe by install-jeu.ps1: its proxy winmm.dll (larp loads a winmm.dll beside it first), its
/// INI and its dlssg_sm86\ folder, plus NVIDIA's nvngx_dlssg.dll, which NGX has to find in larp.exe's folder
/// before it asks for the feature (without it NGX answers FeatureNotFound; the proxy then loads its own copy).
/// Measured on 08/12 (RTX 3060 Ti, driver 616.92): the feature is made and evaluated at each of the title's
/// frames.
/// </summary>
public static class DlssFg
{
    static readonly string[] Files =
    {
        "winmm.dll", "dlssg_sm86.ini", "nvngx_dlssg.dll",
        Path.Combine("dlssg_sm86", "backend", "sm86_backend.dll"),
        Path.Combine("dlssg_sm86", "kernels", "fg_kernels.dll"),
        Path.Combine("dlssg_sm86", "runtime", "nvngx_dlssg.dll"),
    };

    /// <summary>The files missing from the folder of larp.exe, none when all are there.</summary>
    public static List<string> Missing(string larpDir) => Files.Where(f => !File.Exists(Path.Combine(larpDir, f))).ToList();

    public static bool Ready(string larpDir) => Missing(larpDir).Count == 0;

    /// <summary>
    /// The proxy's other engine, Intel XeSS-FG run by its own kernels (no libxess_fg.dll): the same files plus
    /// these. NVIDIA's runtime still makes the feature and larp presents as with DLSS; only what makes the
    /// pictures in between changes. Measured on 12/12 (RTX 3060 Ti): same title fps and display delay as DLSS
    /// at the same multiplier, 0.26 ms (2x) to 0.43 ms (3x) less card time a title frame.
    /// </summary>
    static readonly string XessKernels = Path.Combine("dlssg_sm86", "xefg", "xefg_kernels.dll");

    public static bool XessReady(string larpDir) => Ready(larpDir) && File.Exists(Path.Combine(larpDir, XessKernels));

    public static string IniFile(string larpDir) => Path.Combine(larpDir, "dlssg_sm86.ini");

    /// <summary>The index of the `Engine` line of [FrameGeneration] in `lines` (-1: none) and of the section's header (-1: none).</summary>
    static (int line, int header) EngineLine(string[] lines)
    {
        int header = -1;
        bool inside = false;
        for (int i = 0; i < lines.Length; i++)
        {
            var t = lines[i].Trim();
            if (t.StartsWith('['))
            {
                inside = t.StartsWith("[FrameGeneration]", StringComparison.OrdinalIgnoreCase);
                if (inside) header = i;
                continue;
            }
            if (!inside || t.Length == 0 || t[0] == ';' || t[0] == '#') continue;
            int eq = t.IndexOf('=');
            if (eq > 0 && t[..eq].Trim().Equals("Engine", StringComparison.OrdinalIgnoreCase)) return (i, header);
        }
        return (-1, header);
    }

    /// <summary>The engine the proxy's INI names: `xess`, or `dlss` (its default, also for a file not there).</summary>
    public static string Engine(string larpDir)
    {
        try
        {
            var file = IniFile(larpDir);
            if (!File.Exists(file)) return "dlss";
            var lines = File.ReadAllText(file).Split('\n');
            var (at, _) = EngineLine(lines);
            if (at < 0) return "dlss";
            var value = lines[at][(lines[at].IndexOf('=') + 1)..];
            int cut = value.IndexOfAny(new[] { ';', '#' });
            if (cut >= 0) value = value[..cut];
            return value.Trim().Equals("XeSS", StringComparison.OrdinalIgnoreCase) ? "xess" : "dlss";
        }
        catch (Exception e) { Log.Line($"dlssg_sm86.ini not read: {e.Message}"); return "dlss"; }
    }

    /// <summary>
    /// Names `engine` (`dlss` or `xess`) in the proxy's INI: its one `Engine=` line replaced, every other byte
    /// kept (line endings, comments, a byte order mark). The proxy reads the file when the game starts. True
    /// when the file changed; a file already naming it is not written.
    /// </summary>
    public static bool SetEngine(string larpDir, string engine)
    {
        var file = IniFile(larpDir);
        if (!File.Exists(file) || Engine(larpDir) == engine) return false;
        var bytes = File.ReadAllBytes(file);
        bool mark = bytes.Length >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF;
        var lines = new UTF8Encoding(false).GetString(bytes, mark ? 3 : 0, bytes.Length - (mark ? 3 : 0)).Split('\n');
        var wanted = "Engine=" + (engine == "xess" ? "XeSS" : "DLSS");
        var (at, header) = EngineLine(lines);
        // A line keeps its own carriage return; a line put in takes that of the line it follows.
        static string End(string line) => line.EndsWith('\r') ? "\r" : "";
        var list = lines.ToList();
        if (at >= 0) list[at] = wanted + End(lines[at]);
        else if (header >= 0) list.Insert(header + 1, wanted + End(lines[header]));
        else
        {
            var end = lines.Length > 1 ? End(lines[0]) : "\r";
            if (list.Count > 0 && list[^1].Length == 0) list.RemoveAt(list.Count - 1);
            list.Add("[FrameGeneration]" + end);
            list.Add(wanted + end);
            list.Add("");
        }
        var tmp = file + ".new";
        File.WriteAllText(tmp, string.Join("\n", list), new UTF8Encoding(mark));
        File.Move(tmp, file, true);
        Log.Line($"dlssg_sm86.ini: {wanted}");
        return true;
    }
}

/// <summary>One thing a start needs, and whether it is there; `Miss` says what is wrong when it is not.</summary>
public sealed record Check(string Name, bool Ok, string Detail, bool Needed, string? Miss = null);

/// <summary>
/// NVIDIA's shader heap for larp.exe, a setting of the driver's own profiles (0x001ABC0F): 512 MiB unless
/// set, which the game's pipelines overflow (the device is removed after the loading screen). Read and set
/// through `larp.exe nv-profile`; a change needs an administrator, so Windows asks.
/// </summary>
public static class NvHeap
{
    /// <summary>What the driver holds for larp.exe: `Mb` 0 is its own default (512 MiB).</summary>
    public sealed record State(bool Known, int Mb, string Detail);

    /// <summary>The card and its memory in MiB, as nvidia-smi names them.</summary>
    public sealed record Card(string Name, int MemoryMb)
    {
        /// <summary>larp's own advice: 2048 MiB from 12 GB of card memory, 1024 MiB under.</summary>
        public int Advised => MemoryMb >= 11000 ? 2048 : 1024;
    }

    /// <summary>The last state read, for the checks (no process is started to show them).</summary>
    public static State Last = new(false, 0, "not read yet");

    static (int code, string output) Run(string exe, string arguments, int timeoutMs)
    {
        var psi = new ProcessStartInfo(exe, arguments)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        using var p = Process.Start(psi) ?? throw new InvalidOperationException($"{exe} does not start");
        var err = p.StandardError.ReadToEndAsync();
        var text = p.StandardOutput.ReadToEndAsync();
        if (!p.WaitForExit(timeoutMs))
        {
            try { p.Kill(); } catch { }
            return (-1, "no answer");
        }
        return (p.ExitCode, (text.Result + err.Result).Trim());
    }

    /// <summary>The state, from the line of larp.exe in `larp.exe nv-profile` (no administrator needed).</summary>
    public static State Parse(int code, string output, string exe = "larp.exe")
    {
        foreach (var raw in output.Split('\n'))
        {
            var line = raw.Trim();
            if (!line.StartsWith(exe + ":", StringComparison.OrdinalIgnoreCase)) continue;
            int at = line.IndexOf("shader heap ", StringComparison.Ordinal);
            if (at < 0) continue;
            var rest = line[(at + "shader heap ".Length)..];
            int end = rest.IndexOf(" MiB", StringComparison.Ordinal);
            if (end > 0 && int.TryParse(rest[..end], out var mb)) return new(true, mb, line);
            return new(true, 0, line);
        }
        var why = output.Length == 0 ? $"larp.exe nv-profile ended with {code}" : output.Split('\n')[^1].Trim();
        return new(false, 0, why);
    }

    public static State Read(Config c)
    {
        State s;
        try
        {
            if (!File.Exists(c.LarpExe)) s = new(false, 0, "larp.exe not found");
            else { var (code, output) = Run(c.LarpExe, "nv-profile", 15000); s = Parse(code, output, Path.GetFileName(c.LarpExe)); }
        }
        catch (Exception e) { s = new(false, 0, e.Message); }
        if (!(s.Known == Last.Known && s.Mb == Last.Mb)) Log.Line($"nv-profile: {(s.Known ? (s.Mb == 0 ? "512 MiB (driver default)" : $"{s.Mb} MiB") : "unknown")} - {s.Detail}");
        Last = s;
        return s;
    }

    /// <summary>
    /// Sets the heap to `mb` MiB (1024 or 2048), or takes larp's profile away (0), as an administrator:
    /// Windows asks first. Returns the state read back afterwards, and why when it is not the one asked.
    /// </summary>
    public static (State state, string error) Set(Config c, int mb)
    {
        var arguments = mb == 0 ? "nv-profile --remove" : $"nv-profile --mb {mb}";
        string error = "";
        try
        {
            var psi = new ProcessStartInfo(c.LarpExe, arguments)
            {
                UseShellExecute = true,
                Verb = "runas",
                WindowStyle = ProcessWindowStyle.Hidden,
                WorkingDirectory = c.LarpDir,
            };
            using var p = Process.Start(psi) ?? throw new InvalidOperationException("larp.exe does not start");
            if (!p.WaitForExit(60000)) error = "larp.exe nv-profile does not answer";
            else if (p.ExitCode != 0) error = $"larp.exe nv-profile ended with {p.ExitCode}";
        }
        // 1223: the administrator question was answered no.
        catch (System.ComponentModel.Win32Exception e) when (e.NativeErrorCode == 1223) { error = "Approval declined: nothing changed."; }
        catch (Exception e) { error = e.Message; }
        var state = Read(c);
        Log.Line($"nv-profile: asked {(mb == 0 ? "remove" : mb + " MiB")}, now {state.Mb} MiB{(error.Length > 0 ? "; " + error : "")}");
        if (error.Length == 0 && state.Known && state.Mb != mb) error = "The driver did not take the value.";
        return (state, error);
    }

    /// <summary>The NVIDIA card of the most memory, or null without nvidia-smi (no NVIDIA driver).</summary>
    public static Card? FindCard()
    {
        try
        {
            var smi = Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe");
            if (!File.Exists(smi)) return null;
            var (code, output) = Run(smi, "--query-gpu=name,memory.total --format=csv,noheader,nounits", 10000);
            if (code != 0) return null;
            Card? best = null;
            foreach (var line in output.Split('\n'))
            {
                int cut = line.LastIndexOf(',');
                if (cut > 0 && int.TryParse(line[(cut + 1)..].Trim(), out var mb) && (best is null || mb > best.MemoryMb))
                    best = new(line[..cut].Trim().Replace("NVIDIA ", "").Replace("GeForce ", ""), mb);
            }
            return best;
        }
        catch { return null; }
    }
}

public static class Checks
{
    public static List<Check> Run(Config c)
    {
        var fsr = Path.Combine(c.LarpDir, "fsr", "amd_fidelityfx_loader_dx12.dll");
        var sdl = Path.Combine(c.LarpDir, "SDL3.dll");
        var dlss = Path.Combine(c.LarpDir, "nvngx_dlss.dll");
        var replace = Path.Combine(c.LarpDir, "shader-replace");
        var heap = NvHeap.Last;
        var list = new List<Check>
        {
            new("Game engine", File.Exists(c.LarpExe), c.LarpExe, !c.Hustler),
            new("Hustler", c.HustlerReady, c.HustlerExe, false,
                HustlerSetup.CanSetup(c) ? "prepared at the first Play (about 12 minutes, once)" : $"missing the port's files in {HustlerSetup.Bin(c)}"),
            new("Game", File.Exists(c.GameExe), c.GameExe, true),
            new("Replacement shaders", Directory.Exists(replace), replace, true),
            new("Runtime D3D12", File.Exists(Path.Combine(c.LarpDir, "D3D12", "D3D12Core.dll")), Path.Combine(c.LarpDir, "D3D12"), true),
            new("FSR (frame gen)", File.Exists(fsr), fsr, false),
            new("DLSS", File.Exists(dlss), dlss, false),
            new("DLSS FG (dlssg_sm86)", DlssFg.Ready(c.LarpDir), Path.Combine(c.LarpDir, "dlssg_sm86"), false,
                "missing " + string.Join(", ", DlssFg.Missing(c.LarpDir))),
            new("XeSS FG (dlssg_sm86)", DlssFg.XessReady(c.LarpDir), Path.Combine(c.LarpDir, "dlssg_sm86", "xefg"), false,
                "missing xefg_kernels.dll or the proxy"),
            new("SDL3 (controllers)", File.Exists(sdl), sdl, false),
        };
        // Shown once read, and only where there is an NVIDIA driver to ask.
        if (heap.Known)
            list.Add(new("NVIDIA shader heap", heap.Mb >= 1024, heap.Detail, false,
                "512 MiB, too little (set it in Settings › Graphics card)"));
        return list;
    }
}

/// <summary>Starts larp and finds it, and ends it the way its window expects.</summary>
public static class Game
{
    /// <summary>The play folder, whose larp.exe counts as the game (other larp builds and tools do not).</summary>
    public static string Dir = "";

    /// <summary>The game executable's name since ReCity's rename (it was larp.exe).</summary>
    public const string ExeName = "ReCityGame.exe";

    /// <summary>Hustler's folder, whose hustler_vi.exe counts as the game too.</summary>
    public static string HustlerDir = "";

    public static Process[] Running() =>
        Under(Process.GetProcessesByName("ReCityGame").Concat(Process.GetProcessesByName("larp")), Dir)
            .Concat(Under(Process.GetProcessesByName("hustler_vi"), HustlerDir)).ToArray();

    static IEnumerable<Process> Under(IEnumerable<Process> found, string dir) => found.Where(p =>
    {
        try { return dir.Length == 0 || (p.MainModule?.FileName ?? "").StartsWith(dir, StringComparison.OrdinalIgnoreCase); }
        catch { return false; }
    });

    /// <summary>
    /// Starts larp through cmd, which writes its output to the log files: the game does not depend on the
    /// launcher, which may close while it runs. Returns the log file of the run.
    /// </summary>
    public static string Start(Config c)
    {
        if (Config.Unreadable != null)
            throw new InvalidOperationException($"launcher.json cannot be read ({Config.Unreadable}): fix it, then open the launcher again");
        Directory.CreateDirectory(c.LogDir);
        Directory.CreateDirectory(c.CacheDir);
        Prune(c.LogDir);
        var stamp = DateTime.Now.ToString("yyyy-MM-dd_HH-mm-ss");
        var log = Path.Combine(c.LogDir, $"jeu_{stamp}.log");
        var err = Path.Combine(c.LogDir, $"jeu_{stamp}.err");

        var cmd = Environment.GetEnvironmentVariable("ComSpec") ?? @"C:\Windows\System32\cmd.exe";
        var budget = c.StreamBudgetMb > 0 ? $" --stream-budget {c.StreamBudgetMb}" : "";
        var line = c.Hustler
            ? $"\"\"{c.HustlerExe}\" -skipToIIS 1>\"{log}\" 2>\"{err}\"\""
            : $"\"\"{c.LarpExe}\" run \"{c.GameExe}\" --execute --console {c.Console}{budget} 1>\"{log}\" 2>\"{err}\"\"";
        var psi = new ProcessStartInfo(cmd, "/d /s /c " + line)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = c.Hustler ? c.HustlerDir : c.LarpDir,
        };
        foreach (var key in psi.Environment.Keys.Where(k => k.StartsWith("LARP_", StringComparison.OrdinalIgnoreCase)).ToList())
            psi.Environment.Remove(key);
        // launcher.json's own switches first: what the launcher sets below wins over them.
        var extra = c.Switches();
        foreach (var e in extra) psi.Environment[e.Key] = e.Value;
        psi.Environment["LARP_GAME_DIR"] = c.GameDir;
        psi.Environment["LARP_CACHE_DIR"] = c.CacheDir;
        psi.Environment["LARP_DATA_DIR"] = c.DataDir;
        psi.Environment["LARP_LOG"] = "info";
        // Named at every start, so the switch here decides and not what Alt+Enter left in the menu's file.
        psi.Environment["LARP_DISPLAY_MODE"] = c.Fullscreen ? "borderless" : "windowed";
        if (c.Hustler)
        {
            // Its own caches: the two never read each other's. What larp takes on its command line it takes here.
            psi.Environment["LARP_CACHE_DIR"] = Path.Combine(c.HustlerDir, "cache");
            psi.Environment["LARP_MODS_DIR"] = StreetLaw.Dir(c.LarpDir);
            psi.Environment["LARP_CONSOLE"] = c.Console;
            psi.Environment["LARP_PC_DLSS"] = "1";
            // DLSS and XeSS frame generation: Hustler takes the proxy (winmm.dll, dlssg_sm86\, dlssg_sm86.ini) from
            // larp's folder, as the player's install does, unless launcher.json names another.
            if (!extra.Any(e => e.Key == "LARP_FG_PROXY")) psi.Environment["LARP_FG_PROXY"] = c.LarpDir;
            if (c.StreamBudgetMb > 0) psi.Environment["LARP_STREAM_BUDGET_MB"] = c.StreamBudgetMb.ToString(CultureInfo.InvariantCulture);
            if (c.PerfPanel) psi.Environment["LARP_PERF_OVERLAY"] = "1";
            foreach (var w in CardPace.Switches(c.CardPace)) psi.Environment[w.Key] = w.Value;
            Log.Line($"start: {c.HustlerExe}; stream budget {c.StreamBudgetMb}; perf panel {c.PerfPanel}; full screen {c.Fullscreen}; card pace {c.CardPace}; switches from launcher.json: {(extra.Count == 0 ? "none" : string.Join(", ", extra.Select(e => $"{e.Key}={e.Value}")))}; log {err}");
            using var h = Process.Start(psi) ?? throw new InvalidOperationException("cmd does not start");
            return err;
        }
        // xinput: SDL3 looked for in a folder without it, so larp reads Xbox pads through XInput.
        if (c.Pads == "xinput") psi.Environment["LARP_SDL_PATH"] = Path.Combine(c.LarpDir, "sans-sdl");
        if (c.PerfPanel) psi.Environment["LARP_PERF_OVERLAY"] = "1";
        // Named at every start too: the launcher's choice wins over settings.ini's frame_warp.
        var warp = FrameWarp.Switches(c.FrameWarp, c.LarpDir);
        foreach (var w in warp) psi.Environment[w.Key] = w.Value;
        var pace = CardPace.Switches(c.CardPace);
        foreach (var w in pace) psi.Environment[w.Key] = w.Value;

        Log.Line($"start: {c.LarpExe} run \"{c.GameExe}\" --console {c.Console}{budget}; pads {c.Pads}; perf panel {c.PerfPanel}; full screen {c.Fullscreen}; frame warp {string.Join(" ", warp.Select(w => $"{w.Key}={w.Value}"))}; card pace {string.Join(" ", pace.Select(w => $"{w.Key}={w.Value}"))}; switches from launcher.json: {(extra.Count == 0 ? "none" : string.Join(", ", extra.Select(e => $"{e.Key}={e.Value}")))}; log {err}");
        using var p = Process.Start(psi) ?? throw new InvalidOperationException("cmd does not start");
        return err;
    }

    /// <summary>Keeps the last runs' logs.</summary>
    static void Prune(string dir)
    {
        try
        {
            foreach (var f in new DirectoryInfo(dir).GetFiles("jeu_*.*").OrderByDescending(f => f.LastWriteTimeUtc).Skip(12))
                f.Delete();
        }
        catch { }
    }

    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc f, IntPtr l);
    delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowTextW(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll")] static extern bool PostMessageW(IntPtr h, uint m, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int cmd);
    [DllImport("user32.dll")] static extern bool IsIconic(IntPtr h);

    static List<IntPtr> Windows(int pid)
    {
        var found = new List<IntPtr>();
        EnumWindows((h, _) =>
        {
            GetWindowThreadProcessId(h, out var owner);
            if (owner == pid)
            {
                var s = new StringBuilder(256);
                GetWindowTextW(h, s, 256);
                if (IsWindowVisible(h) && s.Length > 0) found.Add(h);
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    /// <summary>
    /// Asks larp to end as its window procedure expects (WM_SYSCOMMAND SC_CLOSE to the title's window), so
    /// its pipeline cache and creation list are written on the way out. Never killed.
    /// </summary>
    public static int Close()
    {
        int asked = 0;
        foreach (var p in Running())
            foreach (var h in Windows(p.Id))
            {
                PostMessageW(h, 0x0112, (IntPtr)0xF060, IntPtr.Zero);
                asked++;
            }
        Log.Line($"close: SC_CLOSE to {asked} window(s)");
        return asked;
    }

    /// <summary>The first visible top-level window whose title holds `title`, or zero.</summary>
    public static IntPtr FindWindow(string title)
    {
        IntPtr found = IntPtr.Zero;
        EnumWindows((h, _) =>
        {
            var s = new StringBuilder(256);
            GetWindowTextW(h, s, 256);
            if (IsWindowVisible(h) && s.ToString().Contains(title, StringComparison.OrdinalIgnoreCase)) { found = h; return false; }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);

    /// <summary>The game's window, or zero.</summary>
    public static IntPtr MainWindow()
    {
        foreach (var p in Running())
            foreach (var h in Windows(p.Id))
                return h;
        return IntPtr.Zero;
    }

    public static void Show()
    {
        foreach (var p in Running())
            foreach (var h in Windows(p.Id))
            {
                if (IsIconic(h)) ShowWindow(h, 9);
                SetForegroundWindow(h);
                return;
            }
    }
}

/// <summary>
/// The pads the game will see: SDL3's list (Xbox, PlayStation, Switch Pro) on a thread of its own, or
/// XInput's slots. SDL is shut down before the game starts, so the two never hold a pad at once.
/// </summary>
public sealed class Pads : IDisposable
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate byte SetHintFn([MarshalAs(UnmanagedType.LPUTF8Str)] string n, [MarshalAs(UnmanagedType.LPUTF8Str)] string v);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate byte InitFn(uint flags);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate void VoidFn();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate IntPtr GetGamepadsFn(out int count);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate IntPtr NameForIdFn(uint id);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate void FreeFn(IntPtr p);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate IntPtr ErrorFn();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)] delegate int VersionFn();

    [StructLayout(LayoutKind.Sequential)]
    struct XState { public uint Packet; public ushort Buttons; public byte LT, RT; public short LX, LY, RX, RY; }
    [DllImport("xinput1_4.dll")] static extern uint XInputGetState(uint slot, out XState state);

    [StructLayout(LayoutKind.Sequential)]
    struct Msg { public IntPtr Hwnd; public uint Message; public IntPtr W, L; public uint Time; public int X, Y; }
    [DllImport("user32.dll")] static extern bool PeekMessageW(out Msg m, IntPtr h, uint min, uint max, uint remove);
    [DllImport("user32.dll")] static extern bool TranslateMessage(ref Msg m);
    [DllImport("user32.dll")] static extern IntPtr DispatchMessageW(ref Msg m);

    readonly string mode;
    readonly string sdlPath;
    readonly Thread thread;
    volatile bool stop;
    readonly object gate = new();
    List<string> names = new();
    string note = "";

    /// <summary>The pads seen, and a note (the source, or why it has none).</summary>
    public (List<string> names, string note) Now { get { lock (gate) return (names.ToList(), note); } }

    public Pads(string mode, string larpDir)
    {
        this.mode = mode;
        sdlPath = Path.Combine(larpDir, "SDL3.dll");
        thread = new Thread(Run) { IsBackground = true, Name = "pads" };
        thread.Start();
    }

    void Publish(List<string> n, string why) { lock (gate) { names = n; note = why; } }

    void Run()
    {
        if (mode == "sdl" && File.Exists(sdlPath) && RunSdl()) return;
        if (mode == "sdl" && !File.Exists(sdlPath)) Publish(new(), "SDL3.dll not found: Xbox controllers only");
        while (!stop)
        {
            var found = new List<string>();
            for (uint i = 0; i < 4; i++)
                if (XInputGetState(i, out _) == 0) found.Add($"Manette Xbox (XInput {i + 1})");
            Publish(found, "XInput");
            for (int i = 0; i < 10 && !stop; i++) Thread.Sleep(100);
        }
    }

    T Fn<T>(IntPtr lib, string name) where T : Delegate =>
        Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(lib, name));

    bool RunSdl()
    {
        IntPtr lib;
        try { lib = NativeLibrary.Load(sdlPath); }
        catch (Exception e) { Publish(new(), $"SDL3 does not load ({e.Message})"); return false; }
        try
        {
            var setHint = Fn<SetHintFn>(lib, "SDL_SetHint");
            var init = Fn<InitFn>(lib, "SDL_Init");
            var quit = Fn<VoidFn>(lib, "SDL_Quit");
            var update = Fn<VoidFn>(lib, "SDL_UpdateGamepads");
            var list = Fn<GetGamepadsFn>(lib, "SDL_GetGamepads");
            var name = Fn<NameForIdFn>(lib, "SDL_GetGamepadNameForID");
            var free = Fn<FreeFn>(lib, "SDL_free");
            var error = Fn<ErrorFn>(lib, "SDL_GetError");
            var version = Fn<VersionFn>(lib, "SDL_GetVersion")();
            setHint("SDL_TIMER_RESOLUTION", "0");
            setHint("SDL_NO_SIGNAL_HANDLERS", "1");
            setHint("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1");
            if (init(0x2000) == 0)
            {
                Publish(new(), $"SDL3 does not start ({Marshal.PtrToStringUTF8(error())})");
                return false;
            }
            var src = $"SDL {version / 1000000}.{version / 1000 % 1000}.{version % 1000}";
            var next = DateTime.MinValue;
            while (!stop)
            {
                while (PeekMessageW(out var m, IntPtr.Zero, 0, 0, 1)) { TranslateMessage(ref m); DispatchMessageW(ref m); }
                update();
                if (DateTime.UtcNow >= next)
                {
                    next = DateTime.UtcNow.AddMilliseconds(500);
                    var found = new List<string>();
                    var ids = list(out var count);
                    if (ids != IntPtr.Zero)
                    {
                        for (int i = 0; i < count; i++)
                        {
                            var id = (uint)Marshal.ReadInt32(ids, i * 4);
                            found.Add(Marshal.PtrToStringUTF8(name(id)) ?? "Manette");
                        }
                        free(ids);
                    }
                    Publish(found, src);
                }
                Thread.Sleep(30);
            }
            quit();
            return true;
        }
        catch (Exception e)
        {
            Publish(new(), $"SDL3 : {e.Message}");
            return false;
        }
    }

    /// <summary>Stops the thread and SDL with it, before the game takes the pads.</summary>
    public void Dispose()
    {
        stop = true;
        thread.Join(3000);
    }
}
