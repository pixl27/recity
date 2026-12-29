using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Animation;
using System.Windows.Media.Imaging;
using System.Windows.Threading;

namespace LarpLauncher;

public partial class MainWindow : Window
{
    readonly Config config = Config.Load();
    Ini ini;
    Pads? pads;
    readonly DispatcherTimer tick = new() { Interval = TimeSpan.FromMilliseconds(500) };
    DateTime? runningSince;
    bool starting;
    /// <summary>What Hustler's first preparing is doing, while it runs.</summary>
    string? preparing;
    string lastLog = "";

    // The choices, as larp's settings file names them.
    Choices c = new();
    readonly List<RadioButton> fgButtons = new();
    readonly List<RadioButton> timesButtons = new();
    readonly List<RadioButton> pacingButtons = new();
    // What sets each row back to its value, after the files were read again; no choice is made meanwhile.
    readonly List<Action> syncs = new();
    bool syncing;
    // The settings files' time when last read or written here: changed since, they are read again.
    DateTime stamp;
    // Whether dlssg_for_sm86 is beside larp.exe (DlssFg), and its XeSS kernels, read once when the window opens.
    bool dlssFg, xessFg;
    // NVIDIA's shader heap: its choices, the card, and whether a change is being made.
    readonly List<RadioButton> heapButtons = new();
    NvHeap.Card? card;
    bool heapBusy, heapShown;
    // The game folder's row, written again when the folder changes.
    TextBlock? gameDirText;

    sealed record CheckRow(string Text, Brush Dot, string Detail);

    public MainWindow()
    {
        InitializeComponent();
        Updater.Clean();
        AskGameDir();
        Log.Dir = config.LogDir;
        Game.Dir = config.LarpDir;
        Game.HustlerDir = config.HustlerDir;
        ini = Ini.Open(config.SettingsFile);
        // The full screen switch was a settings.ini line of earlier builds: its choice is kept.
        if (ini.Get("fullscreen") is "on" or "off") { config.Fullscreen = ini.Get("fullscreen") == "on"; config.Save(); }
        Read();
        dlssFg = DlssFg.Ready(config.LarpDir);
        xessFg = DlssFg.XessReady(config.LarpDir);
        VersionText.Text = "Launcher v" + Updater.Show(Updater.Current);
        Build();
        BuildSectionLinks();
        BuildKeys();
        Loaded += (_, _) =>
        {
            Refresh();
            ReadHeap();
            LoadBanner();
            ShowHome();
            _ = Updater.DropOldName();
            if (config.CheckUpdates) CheckUpdate(quiet: true);
            else UpdTitle.Text = "Automatic update checks are off";
            var src = HwndSource.FromHwnd(new WindowInteropHelper(this).Handle);
            src?.AddHook(Hook);
        };
        SizeChanged += (_, _) => ClipBanner();
        Banner.SizeChanged += (_, _) => ClipBanner();
        StateChanged += (_, _) => MaxIcon.Text = WindowState == WindowState.Maximized ? "\uE923" : "\uE922";
        // Changed outside (larp's own menu, the notepad of the settings.ini button): shown as the files stand.
        Activated += (_, _) => { if (Stamp() != stamp && Game.Running().Length == 0) Reload(); };
        tick.Tick += (_, _) => Refresh();
        tick.Start();
        Closed += (_, _) => { pads?.Dispose(); Hotkey(false); config.Save(); };
    }

    /// <summary>
    /// The game's folder (the one with game_scarlett_master.exe) asked for while it is not found, until the player
    /// gives it or gives up; kept in launcher.json. The player's own copy of the game is never moved or changed.
    /// </summary>
    void AskGameDir(bool always = false)
    {
        if (Config.Unreadable != null) return;
        while (always || !File.Exists(config.GameExe))
        {
            always = false;
            var pick = new Microsoft.Win32.OpenFolderDialog
            {
                Title = "Choose the game folder (the one with game_scarlett_master.exe)",
            };
            if (Directory.Exists(config.GameDir)) pick.InitialDirectory = config.GameDir;
            if (pick.ShowDialog() != true) return;
            var dir = pick.FolderName;
            if (File.Exists(Path.Combine(dir, "game_scarlett_master.exe")))
            {
                config.GameDir = dir;
                config.Save();
                return;
            }
            MessageBox.Show($"game_scarlett_master.exe is not in {dir}.", "Game folder", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    void Read()
    {
        c = Choices.Read(ini, MenuFile.Open(MenuFile.Beside(config.SettingsFile)), config.LarpDir);
        stamp = Stamp();
    }

    void Write()
    {
        c.Write(config.SettingsFile, config.LarpDir);
        stamp = Stamp();
    }

    /// <summary>A choice made in the window: kept at once, so it holds without a start.</summary>
    void Keep()
    {
        try { Write(); }
        catch (Exception e) { Log.Line($"settings not written: {e.Message}"); }
    }

    DateTime Stamp()
    {
        DateTime At(string file) { try { return File.Exists(file) ? File.GetLastWriteTimeUtc(file) : DateTime.MinValue; } catch { return DateTime.MinValue; } }
        var a = At(config.SettingsFile);
        var b = At(MenuFile.Beside(config.SettingsFile));
        // The proxy's INI names the engine of DLSS / XeSS.
        var e = At(DlssFg.IniFile(config.LarpDir));
        // The StreetLaw mod's file (its notes say to change it by hand).
        var s = At(StreetLaw.IniFile(config.LarpDir));
        if (b > a) a = b;
        if (s > a) a = s;
        var g = At(Carnage.IniFile(config.LarpDir));
        if (g > a) a = g;
        return e > a ? e : a;
    }

    /// <summary>The files read again and every row set to what they say.</summary>
    void Reload()
    {
        try
        {
            ini = Ini.Open(config.SettingsFile);
            Read();
        }
        catch (Exception e) { Log.Line($"settings not read again: {e.Message}"); return; }
        syncing = true;
        try { foreach (var s in syncs) s(); }
        finally { syncing = false; }
        FgEnabled();
        Summary();
    }

    // ---- building the rows ----

    static TextBlock Label(string title, string hint)
    {
        var t = new TextBlock { TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 20, 0) };
        t.Inlines.Add(new System.Windows.Documents.Run(title) { FontSize = 14, FontWeight = FontWeights.SemiBold });
        if (hint.Length > 0)
        {
            t.Inlines.Add(new System.Windows.Documents.LineBreak());
            t.Inlines.Add(new System.Windows.Documents.Run(hint) { FontSize = 12.5, Foreground = (Brush)Application.Current.Resources["Muted"] });
        }
        return t;
    }

    static void Row(Grid g, string title, string hint, UIElement control)
    {
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        g.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        g.Children.Add(Label(title, hint));
        Grid.SetColumn(control, 1);
        if (control is FrameworkElement f) f.VerticalAlignment = VerticalAlignment.Center;
        g.Children.Add(control);
    }

    static int groups;

    /// <summary>A segmented row: (value, text, enabled, tooltip) choices, one chosen.</summary>
    StackPanel Seg(Func<string> current, Action<string> chosen, List<RadioButton>? keep, params (string value, string text, bool on, string tip)[] choices)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal };
        var group = "g" + groups++;
        var mine = new List<RadioButton>();
        var now = current();
        foreach (var c in choices)
        {
            var b = new RadioButton { Content = c.text, GroupName = group, Style = (Style)Application.Current.Resources["Seg"], IsEnabled = c.on, Tag = c.value };
            if (c.tip.Length > 0) { b.ToolTip = c.tip; ToolTipService.SetShowOnDisabled(b, true); }
            b.IsChecked = c.value == now;
            var v = c.value;
            b.Checked += (_, _) => { if (syncing) return; chosen(v); Summary(); };
            panel.Children.Add(b);
            keep?.Add(b);
            mine.Add(b);
        }
        syncs.Add(() => { var v = current(); foreach (var b in mine) b.IsChecked = (string)b.Tag == v; });
        return panel;
    }

    CheckBox Switch(Func<bool> current, Action<bool> changed)
    {
        var s = new CheckBox { IsChecked = current(), Style = (Style)Application.Current.Resources["Switch"] };
        s.Checked += (_, _) => { if (syncing) return; changed(true); Summary(); };
        s.Unchecked += (_, _) => { if (syncing) return; changed(false); Summary(); };
        syncs.Add(() => s.IsChecked = current());
        return s;
    }

    /// <summary>A row of the settings file the launcher only passes on (Choices.More): one of its values chosen.</summary>
    StackPanel More(string key, List<RadioButton>? keep, params (string value, string text, bool on, string tip)[] choices) =>
        Seg(() => c.More(key), v => { c.SetMore(key, v); Keep(); }, keep, choices);

    /// <summary>The same for a switch: `on` where the file says `shown`, and `set(on)` the value written.</summary>
    CheckBox MoreSwitch(string key, Func<string, bool> shown, Func<bool, string> set) =>
        Switch(() => shown(c.More(key)), v => { c.SetMore(key, set(v)); Keep(); });

    /// <summary>
    /// A density of larp's (a part of the title's own number): the file's value lights its segment in any form
    /// larp reads (`50%`, `0.5`; 100% or 1 is its default, "Game"). With `noneTip`, 0 % is offered too.
    /// </summary>
    StackPanel Density(string key, string? noneTip)
    {
        var offered = noneTip is null ? new[] { "75%", "50%", "25%" } : new[] { "75%", "50%", "25%", "0%" };
        var choices = new List<(string, string, bool, string)> { ("default", "Game", true, "The game's own amount: larp leaves its code alone") };
        foreach (var o in offered) choices.Add((o, o, true, o == "0%" ? noneTip! : ""));
        return Seg(() => Choices.DensityShown(c.More(key), offered), v => { c.SetMore(key, v); Keep(); }, null, choices.ToArray());
    }

    void Build()
    {
        // Game
        var dirPanel = new StackPanel { Orientation = Orientation.Horizontal };
        gameDirText = new TextBlock { Text = config.GameDir, FontSize = 12.5, Foreground = (Brush)Application.Current.Resources["Muted"], VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 12, 0), MaxWidth = 360, TextTrimming = TextTrimming.CharacterEllipsis };
        var change = new Button { Content = "Change…", Style = (Style)Application.Current.Resources["Ghost"] };
        change.Click += (_, _) =>
        {
            AskGameDir(always: true);
            gameDirText.Text = config.GameDir;
            gameDirText.ToolTip = config.GameDir;
            LoadBanner();
            Refresh();
        };
        gameDirText.ToolTip = config.GameDir;
        dirPanel.Children.Add(gameDirText);
        dirPanel.Children.Add(change);
        Row(RowGameDir, "Game folder", "Your own copy of the game: the folder with game_scarlett_master.exe. It is only read, never changed.", dirPanel);
        Row(RowFirstPerson, "First-person view", "From the character's eyes, on foot and driving. F7 toggles it in game.",
            MoreSwitch("first_person", v => v == "on", on => on ? "on" : "default"));
        Row(RowWeather, "Weather fix (experimental)", "Unfreezes the game's weather; it then changes slowly on its own. Takes effect at the next start.",
            MoreSwitch("weather_fix", v => v == "on", on => on ? "on" : "default"));

        // Mods. StreetLaw: the mod's own switch, and under it the two of its parts a player may want off. They
        // show what its file says and are greyed while the mod is off or its files are not in the mods folder.
        var law = StreetLaw.Ready(config.LarpDir);
        var lawParts = new List<CheckBox>();
        void LawParts() { foreach (var p in lawParts) p.IsEnabled = StreetLaw.On(config.LarpDir); }
        CheckBox LawSwitch(string key, bool part)
        {
            var s = Switch(() => StreetLaw.Flag(config.LarpDir, key), on =>
            {
                StreetLaw.Set(config.LarpDir, key, on);
                syncing = true;
                try { foreach (var sync in syncs) sync(); }
                finally { syncing = false; }
            });
            if (part) lawParts.Add(s);
            else s.IsEnabled = law;
            if (!law)
            {
                s.ToolTip = $"Needs StreetLaw.dll and StreetLaw.ini in {StreetLaw.Dir(config.LarpDir)}";
                ToolTipService.SetShowOnDisabled(s, true);
            }
            return s;
        }
        Row(RowStreetLaw, "StreetLaw: police and street behaviour (experimental)", "Officers deal with a ped who attacks another: they run in, order it to give up, cuff it, call for units when none is near, and draw their weapons on a shooter. Seen working at one place of the game so far. Takes effect at the next start.",
            LawSwitch("enabled", false));
        Row(RowStreetLawPlayer, "StreetLaw: help when you are attacked", "A ped who attacks you becomes a suspect too, unless you hit first or are wanted. The help is often too late, and one death of the player in the tests is not explained with this on.",
            LawSwitch("protect_player", true));
        Row(RowStreetLawFights, "StreetLaw: street fights", "Now and then a gang member near you picks a fight with a passer-by, so the police have something to do (two in about 40 minutes in the tests, with a player standing still). Off, the mod only reacts to the fights the game starts by itself, which are rare.",
            LawSwitch("incidents", true));
        LawParts();
        syncs.Add(LawParts);

        // Carnage: the mod's switch, and its settings under it, greyed while it is off or not installed.
        var gore = Carnage.Ready(config.LarpDir);
        var goreParts = new List<UIElement>();
        void GoreParts() { foreach (var p in goreParts) p.IsEnabled = Carnage.On(config.LarpDir); }
        void SetGore(string key, string value)
        {
            Carnage.Set(config.LarpDir, key, value);
            syncing = true;
            try { foreach (var sync in syncs) sync(); }
            finally { syncing = false; }
        }
        StackPanel GoreSeg(string key, bool number, params (string value, string text, bool on, string tip)[] choices)
        {
            var seg = Seg(() => number ? Carnage.Number(config.LarpDir, key) : Carnage.Get(config.LarpDir, key), v => SetGore(key, v), null, choices);
            goreParts.Add(seg);
            return seg;
        }
        var goreSwitch = Switch(() => Carnage.On(config.LarpDir), on => SetGore("enabled", on ? "1" : "0"));
        goreSwitch.IsEnabled = gore;
        if (!gore)
        {
            goreSwitch.ToolTip = $"Needs Carnage.dll and Carnage.ini in {StreetLaw.Dir(config.LarpDir)}";
            ToolTipService.SetShowOnDisabled(goreSwitch, true);
        }
        Row(RowCarnage, "Carnage", "Dismemberment, blood, finishers and cinematic cameras. During story missions only the blood and the torn limbs stay. Takes effect at the next start.", goreSwitch);
        Row(RowCarnageGore, "Dismemberment", "What weapons tear off. Realistic: big calibres and explosions. Extreme: heads and limbs go even with a pistol.",
            GoreSeg("gore", false, ("off", "Off", true, ""), ("realistic", "Realistic", true, ""), ("strong", "Strong", true, ""), ("extreme", "Extreme", true, "")));
        Row(RowCarnageFinish, "Finishers", "T or X key, or the pad's X button, in front of an enemy who is hurt, down or taken from behind; with a firearm, up to 9 m. Anyone: also someone in full health.",
            GoreSeg("when", false, ("weak", "Weakened", true, ""), ("any", "Anyone", true, "")));
        Row(RowCarnageCamera, "Finisher camera", "Close-ups, cuts and slow motion during a finisher.",
            GoreSeg("cinematics", false, ("always", "Always", true, ""), ("sometimes", "Sometimes", true, "One time in two"), ("last", "Last", true, "The last enemy only"), ("off", "Off", true, "")));
        Row(RowCarnageKill, "Kill camera", "The view goes for a moment to the one you just shot.",
            GoreSeg("kill_cam", false, ("always", "Always", true, ""), ("sometimes", "Sometimes", true, "One in four, and the last"), ("last", "Last", true, "The last enemy only"), ("off", "Off", true, "")));
        Row(RowCarnageDealt, "Damage dealt", "A bullet in the head always kills.",
            GoreSeg("damage_dealt", true, ("1", "Game", true, ""), ("1.25", "+25 %", true, ""), ("1.5", "+50 %", true, ""), ("2", "x2", true, "")));
        Row(RowCarnageTaken, "Damage taken", "From the enemies who fight you.",
            GoreSeg("damage_taken", true, ("0.5", "Half", true, ""), ("1", "Game", true, ""), ("1.5", "+50 %", true, ""), ("2", "x2", true, "")));
        GoreParts();
        syncs.Add(GoreParts);

        // Performance
        Row(RowEngine, "Engine", "What draws the game. Hustler, written for the PC, is faster: 29.5 game fps driving against 22.5 for larp, and the world in about 70 s instead of 140 (same route, RTX 3060 Ti, 25/12). larp stays as the other choice. Takes effect at the next start.",
            Seg(() => config.Engine, v => { config.Engine = v; config.Save(); Refresh(); }, null,
                ("larp", "larp", true, "Every graphics call of the console translated for the PC"),
                ("hustler", "Hustler", config.HustlerReady || HustlerSetup.CanSetup(config), config.HustlerReady
                    ? "CoinTosser's renderer written for the PC, with ReCity's frame generator, Reflex and pacing"
                    : HustlerSetup.CanSetup(config)
                        ? "CoinTosser's renderer written for the PC. The first Play prepares it from your game folder: about 12 minutes, once"
                        : $"Needs Hustler's files in {HustlerSetup.Bin(config)} (hustler.exe, shadermaker.exe, hustler_game.dll)")));
        Row(RowFps, "Frame rate limit", "What the game aims for. 120 lets it run as fast as the PC allows; 40 and 60 break the picture.",
            Seg(() => c.Fps, v => { c.Fps = v; Keep(); }, null, ("30", "30", true, ""),
                ("40", "40", false, "Disabled: the game drops to about 23 fps and draws blocky shadows"),
                ("60", "60", false, "Disabled: same mode as 40"),
                ("120", "120", true, "No real cap: above 30 when the scene is light"),
                ("default", "Game", true, "The game's own value")));
        Row(RowFg, "Frame generation", "Pictures made between two of the game's. larp: ReCity's own generator, sharpest when driving, no flickering shadow under the car, and the cheapest for the card. DLSS and XeSS give the same frame rate and delay. Takes effect at the next start.",
            Seg(() => c.Fg, v => { c.Fg = v; FgEnabled(); Keep(); }, fgButtons,
                ("off", "Off", true, ""),
                ("fsr", "FSR", true, "AMD FSR frame generation: one generated picture per game picture, works on any card"),
                ("dlss", "DLSS", dlssFg, dlssFg ? "DLSS Frame Generation, also on RTX 20 and 30 cards through dlssg_sm86"
                    : "Needs dlssg_sm86 beside larp.exe; missing " + string.Join(", ", DlssFg.Missing(config.LarpDir))),
                ("xess", "XeSS", xessFg, xessFg ? "Intel XeSS frame generation through the same proxy (dlssg_sm86): softer edges in fast turns"
                    : "Needs dlssg_sm86 and its xefg folder beside larp.exe"),
                ("mvfg", "larp", true, "ReCity's generator (MVFG). Measured driving: its pictures keep 75-99 % of the game's detail (XeSS 53-79 %), no flicker under the car, 1.5 ms of card per game picture at 3x instead of 2.05")));
        // A file's 5x or 6x (DLSS only) is larp's menu's: shown here only when the file has it.
        var times = new List<(string, string, bool, string)>
        {
            ("2x", "2x", true, "One generated picture per game picture"),
            ("3x", "3x", true, "Two generated pictures: smoother, a few ms more delay"),
            ("4x", "4x", true, "Three generated pictures: smoothest, about 10 ms more delay than 2x"),
            ("auto", "Auto", true, "Picked while you play. ReCity's generator: 4x under 23.5 game fps, 3x above 26; DLSS and XeSS: 4x under 20, 3x above 24.5. With Hustler, by the screen: on 100 Hz, 4x up to 25, 3x up to 40, 2x above"),
        };
        if (c.Times is "5x" or "6x") times.Add((c.Times, c.Times, true, "Set in the file: DLSS only"));
        Row(RowTimes, "Frame generation multiplier", "For larp, DLSS and XeSS; FSR always makes one. Higher looks smoother and adds a little controller delay.",
            Seg(() => c.Times, v => { c.Times = v; Keep(); }, timesButtons, times.ToArray()));
        // The held choices (1 to 4) are larp's menu's: shown here only when the file has one.
        var held = c.More("frame_pacing") is "1" or "2" or "3" or "4" ? c.More("frame_pacing") : "";
        var pacing = new List<(string, string, bool, string)>
        {
            ("off", "Off", true, "larp spaces the pictures itself"),
            ("auto", "Auto", true, "Without VSync, same as Off. With VSync, the screen holds each generated picture without slowing the game"),
        };
        if (held.Length > 0)
            pacing.Add((held, $"Hold {held}", true, $"Set in the F10 menu: each picture held {held} refresh(es), the game waits for the screen"));
        // A file without the key is larp's default, off.
        Row(RowPacing, "Generated frame pacing", "Without VSync, Off and Auto do the same: larp spaces the pictures itself. Auto only matters with VSync.",
            Seg(() => c.More("frame_pacing") == "default" ? "off" : c.More("frame_pacing"), v => { c.SetMore("frame_pacing", v); Keep(); }, pacingButtons, pacing.ToArray()));
        Row(RowVsync, "VSync", "No tearing, but on a screen whose rate is not a multiple of 30 the game can drop below 30. Off, the picture can tear.",
            Switch(() => c.Vsync, v => { c.Vsync = v; Keep(); }));
        Row(RowReflex, "NVIDIA Reflex", "Lower controller latency. Boost keeps the card at full clock.",
            Seg(() => c.Reflex, v => { c.Reflex = v; Keep(); }, null, ("off", "Off", true, ""), ("on", "On", true, ""), ("boost", "Boost", true, "")));
        Row(RowCardPace, "Frame generation latency", "With frame generation the game can leave a whole picture waiting on the card. larp reads the controller later so the card keeps only about 12 ms (Reduced) or 8 ms (Minimal) of work ahead. Takes effect at the next start.",
            Seg(() => config.CardPace, v => { config.CardPace = v; config.Save(); }, null,
                ("off", "Normal", true, "The game sends its work as soon as it can: up to a whole picture waits on the card"),
                ("12", "Reduced", true, "About 15 to 25 ms less delay, same frame time"),
                ("8", "Minimal", true, "About 22 to 25 ms less delay, but up to 1 ms more per frame")));
        var warp = FrameWarp.Ready(config.LarpDir);
        Row(RowFrameWarp, "NVIDIA Reflex 2 Frame Warp", "Every picture shown, generated ones too, is turned at the last moment toward where the right stick points. The game draws a margin outside the screen so turning shows real pixels at the edge. Takes effect at the next start.",
            Seg(() => config.FrameWarp, v => { config.FrameWarp = v; config.Save(); }, null,
                ("off", "Off", true, ""),
                ("4", "4°", warp, warp
                    ? "Up to about 4° of turn per picture. 16:9 screens only for the margin."
                    : "Needs nvngx_latewarp.dll beside larp.exe")));

        // Display
        Row(RowFullscreen, "Full screen", "Borderless over the whole screen from the start. Alt+Enter toggles it in game.",
            Switch(() => config.Fullscreen, v => { config.Fullscreen = v; config.Save(); }));
        Row(RowRes, "Resolution", "Output size; takes effect at the next start.",
            Seg(() => c.Res, v => { c.Res = v; Keep(); }, null, ("1280x720", "720p", true, ""), ("1920x1080", "1080p", true, ""), ("2560x1440", "1440p", true, ""), ("default", "Game", true, "The game's own value (4K)")));
        Row(RowUpscaler, "Upscaler", "DLSS or FSR replaces the game's upscaler. Frame generation needs one of them.",
            Seg(() => c.Upscaler, v => { c.Upscaler = v; FgEnabled(); Keep(); }, null, ("dlss", "DLSS", true, ""), ("fsr", "FSR", true, ""), ("off", "Game", true, "The game's own upscaler (2/3 size)")));
        Row(RowMode, "Upscaler quality", "Render size: Performance is half of each side.",
            Seg(() => c.Mode, v => { c.Mode = v; Keep(); }, null, ("quality", "Quality", true, ""), ("balanced", "Balanced", true, ""), ("performance", "Performance", true, ""), ("ultra performance", "Ultra perf.", true, "")));
        // Three models of one library: K and M upscale (LARP_DLSS_PRESET), Ray Reconstruction cleans the light too (LARP_RR).
        Row(RowRr, "DLSS model", "Sharp: the most detail, clean behind a moving car. Ray Reconstruction also cleans reflections but costs 2 ms more of card per game picture and softens the picture. Takes effect at the next start.",
            Seg(() => config.SwitchOn("LARP_RR") ? "rr" : config.Switch("LARP_DLSS_PRESET").ToUpperInvariant() is "M" or "13" ? "m" : "k",
                v => { config.SetSwitch("LARP_RR", v == "rr" ? "1" : "0"); config.SetSwitch("LARP_DLSS_PRESET", v == "k" ? "K" : "M"); }, null,
                ("k", "Fast", true, "Preset K: 1.15 ms of card a picture, 29.3 game fps on the scene measured; grain on the road behind the car, mostly at night"),
                ("m", "Sharp", true, "Preset M: 3.1 ms of card, 27.8 game fps on the same scene; the most detail, no grain behind the car"),
                ("rr", "Ray Reconstruction", true, "5.1 ms of card, 26.2 game fps on the same scene; cleanest light and reflections, a little less detail")));
        Row(RowBlur, "Motion blur", "The game's own. It is made for 25 game pictures a second: with frame generation it smears the road and the walls without smoothing anything. Takes effect at the next start.",
            MoreSwitch("motion_blur", v => v != "off", on => on ? "default" : "off"));
        Row(RowSharp, "Upscaler sharpening", "Sharpening of the upscaled picture: FSR's own, or NVIDIA Image Scaling with DLSS.",
            More("upscaler_sharpening", null, ("default", "Auto", true, "larp's value"), ("off", "Off", true, ""), ("0.3", "0.3", true, ""), ("0.5", "0.5", true, ""), ("0.8", "0.8", true, "")));
        Row(RowTextures, "Texture detail", "One step down removes about three quarters of the memory of near textures: for a card whose memory fills up (VRAM line of the F9 panel).",
            Seg(() => c.More("texture_detail") == "default" ? "full" : c.More("texture_detail"), v => { c.SetMore("texture_detail", v); Keep(); }, null,
                ("full", "Full", true, "The textures the game asks for"), ("1 level down", "−1 step", true, ""), ("2 levels down", "−2 steps", true, "")));
        Row(RowVignette, "Vignette", "The darkened corners of the picture, also when aiming or at speed.",
            MoreSwitch("vignette", v => v != "off", on => on ? "default" : "off"));

        // World: less of it shown, for shorter frames. "Game" is larp's default, the title's own number.
        Row(RowPedestrians, "Pedestrian density", "Fewer people in the streets, for shorter frames. At 25 % a scene may miss someone it needs. Takes effect at the next start.",
            Density("pedestrian_density", null));
        Row(RowTraffic, "Traffic density", "Fewer vehicles, driving and parked, for shorter frames. Takes effect at the next start.",
            Density("traffic_density", "No vehicles at all: untested, a scene may miss a car"));
        Row(RowObjects, "Object detail distance", "Lower switches objects to simpler models closer to you, for shorter frames. Takes effect at the next start.",
            More("object_detail_distance", null, ("default", "Game", true, "The game's own value"), ("0.75", "0.75", true, ""), ("0.5", "0.5", true, ""),
                ("0.25", "0.25", true, "Shortest: objects change model close to you")));

        // Graphics card
        Row(RowHeap, "NVIDIA shader heap", "The driver keeps pipeline code in 512 MiB by default; the game needs more, or the card stalls after loading. Windows asks for administrator approval.",
            Seg(() => NvHeap.Last.Known ? NvHeap.Last.Mb.ToString() : "", v => SetHeap(int.Parse(v)), heapButtons,
                ("0", "Driver", false, "The driver's default: 512 MiB"),
                ("1024", "1024 MiB", false, "For cards with 8 to 10 GB"),
                ("2048", "2048 MiB", false, "For cards with 12 GB or more")));
        Row(RowStream, "Streaming memory", "How much of the loaded textures and models the game keeps, per category. Lower: details blur sooner; higher: more card memory. Takes effect at the next start.",
            Seg(() => config.StreamBudgetMb.ToString(), v => { config.StreamBudgetMb = int.Parse(v); config.Save(); }, null,
                ("0", "Auto", true, "larp's choice: categories at a third of the card's memory"),
                ("3000", "3000 MB", true, "More detail kept, more card memory"),
                ("3500", "3500 MB", true, "17 % more textures kept than at 3000; an 8 GB card stayed within its budget in a short test"),
                ("4000", "Game", true, "The game's own categories (3977 MB in all): for cards with 10 GB or more")));

        // Controller
        Row(RowControls, "Controls", "Auto: keyboard and mouse until a controller is used. Controller: the mouse is not captured. Takes effect at the next start.",
            More("controls", null, ("auto", "Auto", true, ""), ("pad", "Controller", true, ""), ("mnk", "Keyboard & mouse", true, "")));
        Row(RowPrompts, "Button prompts", "The button icons shown in game, chosen at start.",
            More("prompts", null, ("auto", "Auto", true, "PlayStation when a DualSense or DualShock 4 is connected, Xbox otherwise, keys without a controller"),
                ("xbox", "Xbox", true, ""), ("playstation", "PlayStation", true, ""), ("keys", "Keys", true, "")));
        Row(RowPads, "Controllers read", "All goes through SDL3: Xbox, PlayStation and Switch Pro.",
            Seg(() => config.Pads, v => { config.Pads = v; config.Save(); RestartPads(); }, null,
                ("sdl", "All", true, "SDL3: Xbox, DualShock 4, DualSense, Switch Pro, USB or Bluetooth"),
                ("xinput", "Xbox only", true, "XInput: Xbox controllers and virtual ones (DS4Windows, BetterJoy…)")));

        // Launcher
        Row(RowPerf, "Performance panel at start", "The same as F9: frames per second, frame time, memory.",
            Switch(() => config.PerfPanel, v => { config.PerfPanel = v; config.Save(); }));
        Row(RowClose, "Close the launcher when the game starts", "The game does not need the launcher, but F12 screenshots and session times do.",
            Switch(() => config.CloseOnStart, v => { config.CloseOnStart = v; config.Save(); }));
        Row(RowUpdates, "Check for updates at start", "Asks GitHub for the latest release. Nothing is installed without your click.",
            Switch(() => config.CheckUpdates, v => { config.CheckUpdates = v; config.Save(); }));

        FgEnabled();
        Summary();
        RestartPads();
    }

    void BuildSectionLinks()
    {
        foreach (FrameworkElement card in Cards.Children)
        {
            var name = card.Tag as string ?? "";
            var b = new Button { Content = name, Style = (Style)Application.Current.Resources["Link"], Foreground = (Brush)Application.Current.Resources["Muted"], Margin = new Thickness(0, 0, 0, 12), FontSize = 13.5 };
            b.MouseEnter += (_, _) => b.Foreground = (Brush)Application.Current.Resources["Text"];
            b.MouseLeave += (_, _) => b.Foreground = (Brush)Application.Current.Resources["Muted"];
            b.Click += (_, _) =>
            {
                var at = card.TransformToAncestor(Cards).Transform(new Point(0, 0)).Y;
                SettingsScroll.ScrollToVerticalOffset(at);
            };
            SectionLinks.Children.Add(b);
        }
    }

    void BuildKeys()
    {
        var keys = new (string key, string what)[]
        {
            ("F12", "Screenshot (saved by the launcher, which must stay open)"),
            ("F9", "Performance panel"),
            ("F10", "larp's settings menu"),
            ("F7", "First-person view"),
            ("Alt+Enter", "Full screen / window"),
        };
        KeysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
        KeysGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        for (int i = 0; i < keys.Length; i++)
        {
            KeysGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            var k = new Border
            {
                Background = (Brush)Application.Current.Resources["Surface2"],
                BorderBrush = (Brush)Application.Current.Resources["Stroke"],
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(5),
                Padding = new Thickness(8, 2, 8, 2),
                Margin = new Thickness(0, 4, 0, 4),
                HorizontalAlignment = HorizontalAlignment.Left,
                Child = new TextBlock { Text = keys[i].key, FontSize = 12, FontWeight = FontWeights.SemiBold },
            };
            var t = new TextBlock { Text = keys[i].what, FontSize = 13, Foreground = (Brush)Application.Current.Resources["Muted"], VerticalAlignment = VerticalAlignment.Center };
            Grid.SetRow(k, i);
            Grid.SetRow(t, i);
            Grid.SetColumn(t, 1);
            KeysGrid.Children.Add(k);
            KeysGrid.Children.Add(t);
        }
    }

    void FgEnabled()
    {
        foreach (var b in fgButtons)
            if ((string)b.Tag == "fsr") b.IsEnabled = c.Upscaler != "off";
            else if ((string)b.Tag == "dlss") b.IsEnabled = c.Upscaler != "off" && dlssFg;
            else if ((string)b.Tag == "xess") b.IsEnabled = c.Upscaler != "off" && xessFg;
            else if ((string)b.Tag == "mvfg") b.IsEnabled = c.Upscaler != "off";
        if ((c.Upscaler == "off" && c.Fg != "off") || (c.Fg == "dlss" && !dlssFg) || (c.Fg == "xess" && !xessFg))
            fgButtons.First(b => (string)b.Tag == "off").IsChecked = true;
        // The multiplier is DLSS's and XeSS's; its value stays as it is for the others.
        foreach (var b in timesButtons) b.IsEnabled = c.Fg is "dlss" or "xess" or "mvfg" && c.Upscaler != "off";
        // The pacing of generated pictures means nothing without them; its value stays as it is.
        foreach (var b in pacingButtons) b.IsEnabled = c.Fg != "off" && c.Upscaler != "off";
    }

    /// <summary>The setup the game will start with, in one line.</summary>
    string SetupText()
    {
        var parts = new List<string>
        {
            c.Fps == "default" ? "Game FPS" : $"{c.Fps} FPS",
            c.Upscaler == "off" ? "No FG" : c.Fg switch { "fsr" => "FSR FG 2x", "dlss" => $"DLSS FG {Times()}", "xess" => $"XeSS FG {Times()}", "mvfg" => $"larp FG {Times()}", _ => "No FG" },
            c.Upscaler == "off" ? "Game upscaler" : $"{c.Upscaler.ToUpperInvariant()} {ModeName()}",
            c.Res == "default" ? "Game resolution" : c.Res.Replace("x", "×"),
        };
        if (config.FrameWarp == "4") parts.Add("Frame Warp");
        if (!config.Fullscreen) parts.Add("Windowed");
        return string.Join(" · ", parts);

        string Times() => c.Times == "auto" ? "Auto" : c.Times;
        string ModeName() => c.Mode switch { "quality" => "Quality", "balanced" => "Balanced", "performance" => "Performance", "ultra performance" => "Ultra perf.", _ => c.Mode };
    }

    void Summary()
    {
        SetupLine.Text = SetupText();
    }

    // ---- NVIDIA's shader heap ----

    /// <summary>Reads the driver's setting and the card off the window's thread, then shows them.</summary>
    async void ReadHeap()
    {
        var (state, found) = await Task.Run(() => (NvHeap.Read(config), NvHeap.FindCard()));
        card = found;
        ShowHeap(state, "");
    }

    /// <summary>The row as the driver stands: its value chosen, and a line saying what it means here.</summary>
    void ShowHeap(NvHeap.State state, string error)
    {
        heapShown = false;
        foreach (var b in heapButtons)
        {
            b.IsEnabled = state.Known && !heapBusy;
            b.IsChecked = state.Known && (string)b.Tag == state.Mb.ToString();
        }
        heapShown = true;
        string advice = card is null ? "" : $" Advised for your {card.Name} ({card.MemoryMb / 1024.0:0.#} GB): {card.Advised} MiB.";
        string color;
        if (error.Length > 0) { HeapNote.Text = error; color = "Bad"; }
        else if (!state.Known) { HeapNote.Text = $"The NVIDIA driver does not answer ({state.Detail}): nothing to set on an AMD or Intel card."; color = "Faint"; }
        else if (state.Mb == 0) { HeapNote.Text = "512 MiB, the driver's default: too little for the game." + advice; color = "Warn"; }
        else if (card is not null && state.Mb != card.Advised) { HeapNote.Text = $"{state.Mb} MiB set." + advice + " Takes effect at the next start."; color = "Warn"; }
        else { HeapNote.Text = $"{state.Mb} MiB set for {Path.GetFileName(config.LarpExe)}" + (card is null ? "." : $", the advised value for your {card.Name}.") + " Takes effect at the next start."; color = "Good"; }
        HeapDot.Fill = (Brush)Application.Current.Resources[color];
        Summary();
    }

    /// <summary>A choice of the row: asked of the driver as an administrator, then read back.</summary>
    async void SetHeap(int mb)
    {
        // Not a click: the row being set to what was read.
        if (!heapShown || heapBusy) return;
        if (mb == NvHeap.Last.Mb) return;
        heapBusy = true;
        foreach (var b in heapButtons) b.IsEnabled = false;
        HeapNote.Text = "Windows is asking for administrator approval…";
        HeapDot.Fill = (Brush)Application.Current.Resources["Warn"];
        var (state, error) = await Task.Run(() => NvHeap.Set(config, mb));
        heapBusy = false;
        ShowHeap(state, error);
    }

    // ---- pads ----

    void RestartPads()
    {
        pads?.Dispose();
        pads = Game.Running().Length == 0 ? new Pads(config.Pads, config.LarpDir) : null;
    }

    void ShowPads()
    {
        if (pads is null)
        {
            PadsNote.Text = "The game holds the controllers while it runs.";
            PadsList.ItemsSource = null;
            PadsEmpty.Visibility = Visibility.Collapsed;
            return;
        }
        var (names, note) = pads.Now;
        PadsNote.Text = note.Length > 0 ? $"Seen by {note}" : "Searching…";
        if (!(PadsList.ItemsSource is List<string> old && old.SequenceEqual(names))) PadsList.ItemsSource = names;
        PadsEmpty.Visibility = names.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    // ---- state ----

    void Refresh()
    {
        var checks = Checks.Run(config);
        ChecksList.ItemsSource = checks.Select(c => new CheckRow(
            c.Name + (c.Ok ? "" : ": " + (c.Miss ?? (c.Needed ? "missing" : "not found"))),
            (Brush)Application.Current.Resources[c.Ok ? "Good" : c.Needed ? "Bad" : "Warn"],
            c.Detail)).ToList();
        bool ready = checks.All(c => c.Ok || !c.Needed);
        bool running = Game.Running().Length > 0;
        var missing = checks.Where(c => c.Needed && !c.Ok).Select(c => c.Name).ToList();
        var optional = checks.Count(c => !c.Needed && !c.Ok);
        if (missing.Count > 0)
        {
            SetupTitle.Text = "Missing files";
            SetupDot.Fill = (Brush)Application.Current.Resources["Bad"];
            SetupLine.Text = string.Join(", ", missing);
            SetupLink.Content = "See checks";
        }
        else
        {
            SetupTitle.Text = optional > 0 ? $"Ready · {optional} optional missing" : "All set";
            SetupDot.Fill = (Brush)Application.Current.Resources[optional > 0 ? "Warn" : "Good"];
            Summary();
            SetupLink.Content = "Settings";
        }

        if (running)
        {
            runningSince ??= DateTime.Now;
            starting = false;
            if (pads is not null) { pads.Dispose(); pads = null; }
            Hotkey(true);
            var t = DateTime.Now - runningSince.Value;
            SetStatus("Playing", $"{(int)t.TotalHours}:{t.Minutes:00}:{t.Seconds:00} · F12 takes a screenshot", "Warn");
            PlayText.Text = "Running";
            PlayIcon.Text = "\uE769";
            PlayButton.IsEnabled = false;
            RunningButtons.Visibility = Visibility.Visible;
        }
        else
        {
            Hotkey(false);
            if (runningSince is not null)
            {
                runningSince = null;
                Log.Line("the game ended");
                // larp's own menu may have changed the files while it ran.
                Reload();
                SetStatus("Session ended", "Your play time is in Sessions.", "Good");
                RestartPads();
                ShowHome();
            }
            else if (preparing is not null)
            {
                SetStatus("Preparing Hustler", preparing, "Warn");
            }
            else if (starting)
            {
                SetStatus("Starting…", "The game opens its window in a few seconds.", "Warn");
            }
            else if (!ready)
            {
                SetStatus("Can't start yet", "Missing: " + string.Join(", ", missing), "Bad");
            }
            else if (StatusText.Text is "Playing" or "Can't start yet" or "Ready")
            {
                SetStatus("Ready", LastPlayed(), "Good");
            }
            PlayText.Text = preparing is not null ? "Preparing…" : starting ? "Starting…" : "Play";
            PlayIcon.Text = "\uF5B0";
            PlayButton.IsEnabled = ready && !starting;
            RunningButtons.Visibility = Visibility.Collapsed;
        }
        SideState.Text = running ? "Playing" : ready ? "Ready" : "Files missing";
        SideDot.Fill = (Brush)Application.Current.Resources[running ? "Warn" : ready ? "Good" : "Bad"];
        ShowPads();
    }

    string lastPlayed = "";
    string LastPlayed() => lastPlayed;

    void SetStatus(string text, string sub, string color)
    {
        StatusText.Text = text;
        SubStatus.Text = sub;
        StatusDot.Fill = (Brush)Application.Current.Resources[color];
    }

    // ---- pages ----

    void OnNav(object sender, RoutedEventArgs e)
    {
        if (Pages is null) return;
        var tag = (string)((FrameworkElement)sender).Tag;
        FrameworkElement page = tag switch
        {
            "shots" => PageShots,
            "sessions" => PageSessions,
            "settings" => PageSettings,
            "updates" => PageUpdates,
            _ => PageHome,
        };
        foreach (FrameworkElement p in Pages.Children) p.Visibility = p == page ? Visibility.Visible : Visibility.Collapsed;
        page.Opacity = 0;
        page.BeginAnimation(OpacityProperty, new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(160)));
        if (tag == "shots") ShowShots();
        if (tag == "sessions") ShowSessions();
        if (tag == "home") ShowHome();
    }

    void Go(RadioButton nav) => nav.IsChecked = true;
    void OnGoSessions(object sender, RoutedEventArgs e) => Go(NavSessions);
    void OnGoShots(object sender, RoutedEventArgs e) => Go(NavShots);
    void OnGoSettings(object sender, RoutedEventArgs e) => Go(NavSettings);

    // ---- home ----

    readonly List<(BitmapSource pic, string label)> bannerPics = new();
    int bannerAt;
    bool bannerOnA;
    readonly DispatcherTimer bannerTick = new() { Interval = TimeSpan.FromSeconds(9) };

    void ClipBanner() => BannerClip.Rect = new Rect(0, 0, Banner.ActualWidth, Banner.ActualHeight);

    /// <summary>The banner's pictures: the game's own splash art, then the player's latest screenshots.</summary>
    async void LoadBanner()
    {
        var shots = Shots.List().Take(6).Select(f => f.FullName).ToList();
        var cfg = config;
        var pics = await Task.Run(() =>
        {
            var list = new List<(BitmapSource, string)>();
            var art = Art.Splash(cfg);
            if (art is not null) list.Add((art, ""));
            foreach (var s in shots)
            {
                var b = Shots.Load(s, 1920);
                if (b is not null) list.Add((b, "Screenshot · " + L.When(File.GetLastWriteTime(s))));
            }
            return list;
        });
        bannerPics.Clear();
        bannerPics.AddRange(pics);
        bannerAt = 0;
        BannerEmpty.Visibility = bannerPics.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        if (bannerPics.Count == 0) { ArtA.Opacity = ArtB.Opacity = 0; return; }
        ShowBanner(bannerPics[0]);
        bannerTick.Stop();
        bannerTick.Tick -= NextBanner;
        bannerTick.Tick += NextBanner;
        if (bannerPics.Count > 1) bannerTick.Start();
    }

    void NextBanner(object? s, EventArgs e)
    {
        if (bannerPics.Count < 2 || !IsActive && WindowState == WindowState.Minimized) return;
        bannerAt = (bannerAt + 1) % bannerPics.Count;
        ShowBanner(bannerPics[bannerAt]);
    }

    void ShowBanner((BitmapSource pic, string label) p)
    {
        var (show, hide) = bannerOnA ? (ArtB, ArtA) : (ArtA, ArtB);
        bannerOnA = !bannerOnA;
        show.Source = p.pic;
        var d = TimeSpan.FromMilliseconds(700);
        show.BeginAnimation(OpacityProperty, new DoubleAnimation(1, d));
        hide.BeginAnimation(OpacityProperty, new DoubleAnimation(0, d));
        ArtLabel.Visibility = p.label.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        ArtLabelText.Text = p.label;
    }

    List<Session> sessions = new();

    void ShowHome()
    {
        sessions = Sessions.Scan(config.LogDir);
        var total = TimeSpan.FromTicks(sessions.Sum(s => s.Length.Ticks));
        HomeTotal.Text = L.Duration(total);
        if (sessions.Count > 0)
        {
            var last = sessions[0];
            HomeLast.Text = $"{sessions.Count} session{(sessions.Count == 1 ? "" : "s")} · last {L.Ago(last.Start)}";
            lastPlayed = $"Last played {L.Ago(last.Start)} for {L.Duration(last.Length)}";
        }
        else
        {
            HomeLast.Text = "No session yet";
            lastPlayed = "Press Play to start the game.";
        }
        if (StatusText.Text == "Ready") SubStatus.Text = lastPlayed;

        HomeShots.Children.Clear();
        var shots = Shots.List().Take(3).ToList();
        HomeShotsEmpty.Visibility = shots.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        foreach (var f in shots) HomeShots.Children.Add(Thumb(f, shots.Select(x => x.FullName).ToList(), 0, 6));
    }

    /// <summary>A screenshot tile; its picture is decoded off the window's thread.</summary>
    Button Thumb(FileInfo f, List<string> all, double width, double gap)
    {
        var img = new Image { Stretch = Stretch.UniformToFill };
        var holder = new Border
        {
            CornerRadius = new CornerRadius(8),
            Background = (Brush)Application.Current.Resources["Surface2"],
            ClipToBounds = true,
            Child = img,
        };
        holder.SizeChanged += (_, _) => holder.Clip = new RectangleGeometry(new Rect(0, 0, holder.ActualWidth, holder.ActualHeight), 8, 8);
        var b = new Button { Style = (Style)Application.Current.Resources["Tile"], Content = holder, Margin = new Thickness(0, 0, gap, gap), ToolTip = L.When(f.LastWriteTime) };
        if (width > 0) { holder.Width = width; holder.Height = width * 9 / 16; }
        var path = f.FullName;
        b.Click += (_, _) => OpenViewer(all, all.IndexOf(path));
        _ = Task.Run(() => Shots.Load(path, 480)).ContinueWith(t => { if (t.Result is not null) img.Source = t.Result; }, TaskScheduler.FromCurrentSynchronizationContext());
        return b;
    }

    // ---- screenshots ----

    List<string> shotPaths = new();

    void ShowShots()
    {
        var files = Shots.List();
        shotPaths = files.Select(f => f.FullName).ToList();
        ShotsCount.Text = files.Count == 0 ? "" : $"{files.Count} picture{(files.Count == 1 ? "" : "s")} · F12 in game takes one";
        ShotsEmpty.Visibility = files.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        var items = new List<UIElement>();
        foreach (var f in files)
        {
            var tile = new StackPanel { Margin = new Thickness(0, 0, 0, 6) };
            tile.Children.Add(Thumb(f, shotPaths, 300, 14));
            tile.Children.Add(new TextBlock { Text = L.When(f.LastWriteTime), Style = (Style)Application.Current.Resources["Caption"], Margin = new Thickness(2, -6, 0, 12) });
            items.Add(tile);
        }
        ShotsGrid.ItemsSource = items;
    }

    void OnOpenShots(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(Shots.Dir);
        Process.Start(new ProcessStartInfo("explorer.exe", $"\"{Shots.Dir}\"") { UseShellExecute = true });
    }

    List<string> viewerList = new();
    int viewerAt;

    void OpenViewer(List<string> list, int at)
    {
        if (list.Count == 0) return;
        viewerList = list;
        viewerAt = Math.Clamp(at, 0, list.Count - 1);
        Viewer.Visibility = Visibility.Visible;
        Viewer.BeginAnimation(OpacityProperty, new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(140)));
        ShowViewer();
        Focus();
    }

    void ShowViewer()
    {
        var p = viewerList[viewerAt];
        ViewerImage.Source = Shots.Load(p, 0);
        ViewerTitle.Text = Path.GetFileName(p);
        ViewerSub.Text = File.Exists(p) ? $"{L.When(File.GetLastWriteTime(p))} · {viewerAt + 1} of {viewerList.Count}" : "";
    }

    void OnViewerPrev(object? sender, RoutedEventArgs? e) { if (viewerList.Count > 1) { viewerAt = (viewerAt - 1 + viewerList.Count) % viewerList.Count; ShowViewer(); } }
    void OnViewerNext(object? sender, RoutedEventArgs? e) { if (viewerList.Count > 1) { viewerAt = (viewerAt + 1) % viewerList.Count; ShowViewer(); } }
    void OnViewerClose(object? sender, RoutedEventArgs? e) { Viewer.Visibility = Visibility.Collapsed; ViewerImage.Source = null; }

    void OnViewerCopy(object sender, RoutedEventArgs e)
    {
        if (ViewerImage.Source is BitmapSource b) { Clipboard.SetImage(b); ShowToast("Copied to the clipboard"); }
    }

    void OnViewerReveal(object sender, RoutedEventArgs e)
    {
        var p = viewerList[viewerAt];
        Process.Start(new ProcessStartInfo("explorer.exe", $"/select,\"{p}\"") { UseShellExecute = true });
    }

    void OnViewerDelete(object sender, RoutedEventArgs e)
    {
        var p = viewerList[viewerAt];
        if (MessageBox.Show(this, $"Delete {Path.GetFileName(p)}?", "Delete screenshot", MessageBoxButton.OKCancel, MessageBoxImage.Question) != MessageBoxResult.OK) return;
        try
        {
            ViewerImage.Source = null;
            File.Delete(p);
            Log.Line($"screenshot deleted: {p}");
        }
        catch (Exception ex) { ShowToast("Not deleted: " + ex.Message); return; }
        viewerList.RemoveAt(viewerAt);
        ShowShots();
        ShowHome();
        LoadBanner();
        if (viewerList.Count == 0) { OnViewerClose(null, null); return; }
        viewerAt = Math.Min(viewerAt, viewerList.Count - 1);
        ShowViewer();
    }

    void OnKey(object sender, KeyEventArgs e)
    {
        if (Viewer.Visibility != Visibility.Visible) return;
        if (e.Key == Key.Escape) OnViewerClose(null, null);
        else if (e.Key == Key.Left) OnViewerPrev(null, null);
        else if (e.Key == Key.Right) OnViewerNext(null, null);
        else if (e.Key == Key.Delete) OnViewerDelete(this, new RoutedEventArgs());
        else return;
        e.Handled = true;
    }

    void ShowToast(string text)
    {
        ToastText.Text = text;
        var a = new DoubleAnimationUsingKeyFrames();
        a.KeyFrames.Add(new LinearDoubleKeyFrame(1, KeyTime.FromTimeSpan(TimeSpan.FromMilliseconds(150))));
        a.KeyFrames.Add(new LinearDoubleKeyFrame(1, KeyTime.FromTimeSpan(TimeSpan.FromMilliseconds(2200))));
        a.KeyFrames.Add(new LinearDoubleKeyFrame(0, KeyTime.FromTimeSpan(TimeSpan.FromMilliseconds(2500))));
        Toast.BeginAnimation(OpacityProperty, a);
    }

    // ---- F12 screenshots ----

    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool RegisterHotKey(IntPtr h, int id, uint mods, uint vk);
    [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool UnregisterHotKey(IntPtr h, int id);
    bool hotkeyOn;
    const int HotkeyId = 0x5243;

    /// <summary>F12 belongs to the launcher while the game runs, and to nobody else's otherwise.</summary>
    void Hotkey(bool on)
    {
        if (on == hotkeyOn) return;
        var h = new WindowInteropHelper(this).Handle;
        if (h == IntPtr.Zero) return;
        if (on)
        {
            // MOD_NOREPEAT, VK_F12.
            hotkeyOn = RegisterHotKey(h, HotkeyId, 0x4000, 0x7B);
            if (!hotkeyOn) Log.Line("F12 not registered: another program holds it");
        }
        else
        {
            UnregisterHotKey(h, HotkeyId);
            hotkeyOn = false;
        }
    }

    IntPtr Hook(IntPtr hwnd, int msg, IntPtr w, IntPtr l, ref bool handled)
    {
        // WM_HOTKEY
        if (msg == 0x0312 && w.ToInt32() == HotkeyId)
        {
            handled = true;
            TakeScreenshot();
        }
        return IntPtr.Zero;
    }

    void TakeScreenshot()
    {
        var win = Game.MainWindow();
        if (win == IntPtr.Zero) return;
        try
        {
            var path = Shots.Capture(win);
            if (path is null) { Log.Line("screenshot: nothing captured"); return; }
            System.Media.SystemSounds.Asterisk.Play();
            ShowToast("Screenshot saved");
            LoadBanner();
        }
        catch (Exception e) { Log.Line($"screenshot failed: {e.Message}"); }
    }

    // ---- sessions ----

    void ShowSessions()
    {
        sessions = Sessions.Scan(config.LogDir);
        var total = TimeSpan.FromTicks(sessions.Sum(s => s.Length.Ticks));
        StatTotal.Text = L.Duration(total);
        StatCount.Text = sessions.Count.ToString();
        StatLongest.Text = sessions.Count == 0 ? "—" : L.Duration(sessions.Max(s => s.Length));
        var weekAgo = DateTime.Now.Date.AddDays(-6);
        StatWeek.Text = L.Duration(TimeSpan.FromTicks(sessions.Where(s => s.Start >= weekAgo).Sum(s => s.Length.Ticks)));

        // The last 14 days, one bar each.
        Chart.Children.Clear(); Chart.ColumnDefinitions.Clear();
        ChartDays.Children.Clear(); ChartDays.ColumnDefinitions.Clear();
        var days = Enumerable.Range(0, 14).Select(i => DateTime.Now.Date.AddDays(i - 13)).ToList();
        var per = days.Select(d => TimeSpan.FromTicks(sessions.Where(s => s.Start.Date == d).Sum(s => s.Length.Ticks))).ToList();
        double max = Math.Max(per.Max(t => t.TotalMinutes), 60);
        for (int i = 0; i < days.Count; i++)
        {
            Chart.ColumnDefinitions.Add(new ColumnDefinition());
            ChartDays.ColumnDefinitions.Add(new ColumnDefinition());
            var mins = per[i].TotalMinutes;
            var h = mins <= 0 ? 2 : Math.Max(4, 130 * mins / max);
            var bar = new Border
            {
                Height = h,
                Margin = new Thickness(5, 0, 5, 0),
                CornerRadius = new CornerRadius(3, 3, 0, 0),
                VerticalAlignment = VerticalAlignment.Bottom,
                Background = (Brush)Application.Current.Resources[mins > 0 ? "Accent" : "Surface2"],
                ToolTip = $"{L.Day(days[i])} {days[i].Day}: {(mins > 0 ? L.Duration(per[i]) : "no play")}",
            };
            var scale = new ScaleTransform(1, 0);
            bar.RenderTransformOrigin = new Point(0.5, 1);
            bar.RenderTransform = scale;
            scale.BeginAnimation(ScaleTransform.ScaleYProperty, new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(320)) { BeginTime = TimeSpan.FromMilliseconds(18 * i), EasingFunction = new CubicEase { EasingMode = EasingMode.EaseOut } });
            Grid.SetColumn(bar, i);
            Chart.Children.Add(bar);
            if (mins > 0)
            {
                var v = new TextBlock { Text = L.Duration(per[i]), FontSize = 11, Foreground = (Brush)Application.Current.Resources["Muted"], HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Bottom, Margin = new Thickness(0, 0, 0, h + 4) };
                Grid.SetColumn(v, i);
                Chart.Children.Add(v);
            }
            var label = new TextBlock
            {
                Text = i == 13 ? "Today" : $"{L.Day(days[i])} {days[i].Day}",
                FontSize = 11,
                Foreground = (Brush)Application.Current.Resources[i == 13 ? "Text" : "Faint"],
                HorizontalAlignment = HorizontalAlignment.Center,
            };
            Grid.SetColumn(label, i);
            ChartDays.Children.Add(label);
        }

        // The list.
        SessionList.Children.Clear();
        SessionsEmpty.Visibility = sessions.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        foreach (var s in sessions.Take(60))
        {
            var row = new Grid { Margin = new Thickness(0, 0, 0, 0) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(190) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var when = new TextBlock { Text = L.When(s.Start), FontSize = 13, VerticalAlignment = VerticalAlignment.Center };
            var len = new TextBlock { Text = L.Duration(s.Length), FontSize = 13, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center };
            var setup = new TextBlock { Text = s.Setup.Length > 0 ? s.Setup : $"until {s.End:HH:mm}", FontSize = 12.5, Foreground = (Brush)Application.Current.Resources["Muted"], VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis };
            Grid.SetColumn(len, 1);
            Grid.SetColumn(setup, 2);
            row.Children.Add(when);
            row.Children.Add(len);
            row.Children.Add(setup);
            if (File.Exists(s.Log))
            {
                var log = new Button { Content = "Log", Style = (Style)Application.Current.Resources["Link"], Margin = new Thickness(16, 0, 0, 0) };
                var file = s.Log;
                log.Click += (_, _) => Process.Start(new ProcessStartInfo("notepad.exe", $"\"{file}\"") { UseShellExecute = true });
                Grid.SetColumn(log, 3);
                row.Children.Add(log);
            }
            SessionList.Children.Add(new Border
            {
                BorderBrush = (Brush)Application.Current.Resources["Stroke"],
                BorderThickness = new Thickness(0, 0, 0, 1),
                Padding = new Thickness(0, 11, 0, 11),
                Child = row,
            });
        }
    }

    // ---- updates ----

    Updater.Release? latest;
    CancellationTokenSource? download;

    async void CheckUpdate(bool quiet)
    {
        UpdTitle.Text = "Checking for updates…";
        UpdLine.Text = $"Installed: v{Updater.Show(Updater.Current)}";
        UpdCheck.IsEnabled = false;
        var (r, error) = await Updater.Latest();
        UpdCheck.IsEnabled = true;
        latest = r;
        if (r is null)
        {
            UpdTitle.Text = "Couldn't check for updates";
            UpdLine.Text = $"{error} Installed: v{Updater.Show(Updater.Current)}";
            return;
        }
        UpdNotesCard.Visibility = Visibility.Visible;
        UpdNotesTitle.Text = $"{r.Title} · {L.Date(r.Published)}";
        UpdNotes.Text = Plain(r.Notes);
        if (r.Version > Updater.Current)
        {
            UpdTitle.Text = $"Version {Updater.Show(r.Version)} is available";
            UpdLine.Text = $"Installed: v{Updater.Show(Updater.Current)} · download {r.ZipSize / 1048576.0:0} MB. Your settings, saves, shader cache and screenshots are kept.";
            UpdInstall.Visibility = Visibility.Visible;
            UpdateBadge.Visibility = Visibility.Visible;
            if (quiet) ShowToast($"Update {Updater.Show(r.Version)} available: see Updates");
        }
        else
        {
            UpdTitle.Text = "You're up to date";
            UpdLine.Text = $"Installed: v{Updater.Show(Updater.Current)}, the latest release.";
            UpdInstall.Visibility = Visibility.Collapsed;
            UpdateBadge.Visibility = Visibility.Collapsed;
        }
    }

    /// <summary>Release notes without their Markdown marks.</summary>
    static string Plain(string md)
    {
        var lines = md.Replace("\r", "").Split('\n').Select(l =>
        {
            var t = l.TrimStart('#', ' ');
            if (l.TrimStart().StartsWith("- ")) t = "•  " + l.TrimStart()[2..];
            return t.Replace("**", "").Replace("`", "");
        });
        return string.Join("\n", lines).Trim();
    }

    void OnCheckUpdate(object sender, RoutedEventArgs e) => CheckUpdate(quiet: false);

    async void OnInstallUpdate(object sender, RoutedEventArgs e)
    {
        if (latest is null) return;
        if (Game.Running().Length > 0) { UpdLine.Text = "Quit the game first: its files are in use."; return; }
        UpdInstall.IsEnabled = false;
        UpdCheck.IsEnabled = false;
        UpdProgress.Visibility = Visibility.Visible;
        UpdProgress.Value = 0;
        download = new CancellationTokenSource();
        try
        {
            var progress = new Progress<double>(p =>
            {
                UpdProgress.Value = p;
                UpdLine.Text = $"Downloading… {p * 100:0} %";
            });
            var zip = await Updater.Download(latest, progress, download.Token);
            UpdLine.Text = "Installing…";
            pads?.Dispose();
            pads = null;
            var n = await Task.Run(() => Updater.Install(zip));
            UpdLine.Text = $"{n} files updated. Restarting the launcher…";
            config.Save();
            await Task.Delay(800);
            Updater.Restart();
            Close();
        }
        catch (Exception ex)
        {
            Log.Line($"update failed: {ex}");
            UpdLine.Text = "Update failed: " + ex.Message;
            UpdInstall.IsEnabled = true;
            UpdCheck.IsEnabled = true;
            UpdProgress.Visibility = Visibility.Collapsed;
            RestartPads();
        }
    }

    static void Open(string url) => Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
    void OnOpenRelease(object sender, RoutedEventArgs e) => Open(latest?.Page ?? Updater.ReleasesPage);
    void OnOpenReleases(object sender, RoutedEventArgs e) => Open(Updater.ReleasesPage);
    void OnOpenSource(object sender, RoutedEventArgs e) => Open(Updater.SourcePage);

    // ---- actions ----

    async void OnPlay(object sender, RoutedEventArgs e)
    {
        if (Game.Running().Length > 0) return;
        try
        {
            starting = true;
            Refresh();
            Write();
            if (config.Engine == "hustler" && !config.HustlerReady && HustlerSetup.CanSetup(config))
            {
                // The first time, out of the player's own game: then the game starts as any other time.
                preparing = "Getting ready…";
                Refresh();
                try
                {
                    await HustlerSetup.Run(config, s => Dispatcher.Invoke(() => { preparing = s; SetStatus("Preparing Hustler", s, "Warn"); }));
                }
                finally { preparing = null; }
                Refresh();
            }
            pads?.Dispose();
            pads = null;
            lastLog = Game.Start(config);
            Sessions.Started(lastLog, SetupText());
            if (config.CloseOnStart)
            {
                await Task.Delay(1500);
                Close();
                return;
            }
            // larp opens its window after a few seconds; the launcher steps aside.
            for (int i = 0; i < 40 && Game.Running().Length == 0; i++) await Task.Delay(250);
            if (Game.Running().Length == 0)
            {
                starting = false;
                SetStatus("larp did not start", "Open the log in Settings › Launcher.", "Bad");
                RestartPads();
                return;
            }
            WindowState = WindowState.Minimized;
        }
        catch (Exception ex)
        {
            starting = false;
            Log.Line($"start failed: {ex}");
            SetStatus("Start failed", ex.Message, "Bad");
            RestartPads();
        }
    }

    void OnShowGame(object sender, RoutedEventArgs e) => Game.Show();

    void OnCloseGame(object sender, RoutedEventArgs e)
    {
        if (Game.Close() > 0) SetStatus("Closing the game…", "The shader cache is written on the way out.", "Warn");
    }

    void OnOpenLogs(object sender, RoutedEventArgs e)
    {
        Directory.CreateDirectory(config.LogDir);
        Process.Start(new ProcessStartInfo("explorer.exe", $"\"{config.LogDir}\"") { UseShellExecute = true });
    }

    void OnOpenSettings(object sender, RoutedEventArgs e)
    {
        if (File.Exists(config.SettingsFile))
            Process.Start(new ProcessStartInfo("notepad.exe", $"\"{config.SettingsFile}\"") { UseShellExecute = true });
        else ShowToast("settings.ini is written at the first start");
    }

    void OnOpenFolder(object sender, RoutedEventArgs e) =>
        Process.Start(new ProcessStartInfo("explorer.exe", $"\"{AppContext.BaseDirectory.TrimEnd('\\')}\"") { UseShellExecute = true });

    void OnMinimize(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    void OnMaximize(object sender, RoutedEventArgs e) => WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    void OnQuit(object sender, RoutedEventArgs e) => Close();
}
