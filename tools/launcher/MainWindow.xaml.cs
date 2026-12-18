using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Animation;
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
    const string XessFgTip = "Intel XeSS-FG par le même proxy (dlssg_for_sm86). Mesuré le 12/12 : mêmes fps et même délai que DLSS, 0,3 à 0,4 ms de carte en moins par image du jeu ; aux virages un halo doux au lieu des bords en escalier de DLSS";
    const string AutoTimesTip = "larp choisit pendant la partie : 4x quand le jeu passe sous 21 images par seconde, 3x au-dessus de 23. Mesuré ici (XeSS, 13/12) : changement sans à-coup (écart le plus long 23 à 32 ms, comme en 3x), 81 à 85 images affichées par seconde en 4x au lieu de 60 à 20 fps du jeu, mêmes fps du jeu qu'en 3x";
    const string DlssFgTip ="DLSS Frame Generation sur la RTX 3060 Ti par dlssg_for_sm86 (proxy winmm.dll à côté de larp.exe)";
    // NVIDIA's shader heap: its choices, the card, and whether a change is being made.
    readonly List<RadioButton> heapButtons = new();
    NvHeap.Card? card;
    bool heapBusy, heapShown;

    sealed record CheckRow(string Text, Brush Dot, string Detail);

    public MainWindow()
    {
        InitializeComponent();
        AskGameDir();
        Log.Dir = config.LogDir;
        Game.Dir = config.LarpDir;
        ini = Ini.Open(config.SettingsFile);
        // The full screen switch was a settings.ini line of earlier builds: its choice is kept.
        if (ini.Get("fullscreen") is "on" or "off") { config.Fullscreen = ini.Get("fullscreen") == "on"; config.Save(); }
        Read();
        dlssFg = DlssFg.Ready(config.LarpDir);
        xessFg = DlssFg.XessReady(config.LarpDir);
        Build();
        Loaded += (_, _) => { Animate(); Refresh(); ReadHeap(); };
        // Changed outside (larp's own menu, the notepad of the settings.ini button): shown as the files stand.
        Activated += (_, _) => { if (Stamp() != stamp && Game.Running().Length == 0) Reload(); };
        tick.Tick += (_, _) => Refresh();
        tick.Start();
        Closed += (_, _) => { pads?.Dispose(); config.Save(); };
    }

    /// <summary>
    /// The game's folder (the one with game_scarlett_master.exe) asked for while it is not found, until the player
    /// gives it or gives up; kept in launcher.json. The player's own copy of the game is never moved or changed.
    /// </summary>
    void AskGameDir()
    {
        if (Config.Unreadable != null) return;
        while (!File.Exists(config.GameExe))
        {
            var pick = new Microsoft.Win32.OpenFolderDialog
            {
                Title = "Choisis le dossier du jeu (celui qui contient game_scarlett_master.exe)",
            };
            if (pick.ShowDialog() != true) return;
            var dir = pick.FolderName;
            if (File.Exists(Path.Combine(dir, "game_scarlett_master.exe")))
            {
                config.GameDir = dir;
                config.Save();
                return;
            }
            MessageBox.Show($"game_scarlett_master.exe n'est pas dans {dir}.", "Dossier du jeu",
                MessageBoxButton.OK, MessageBoxImage.Warning);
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
        if (b > a) a = b;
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
        var t = new TextBlock { TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0, 0, 16, 0) };
        t.Inlines.Add(new System.Windows.Documents.Run(title) { FontSize = 14, FontWeight = FontWeights.SemiBold });
        if (hint.Length > 0)
        {
            t.Inlines.Add(new System.Windows.Documents.LineBreak());
            t.Inlines.Add(new System.Windows.Documents.Run(hint) { FontSize = 12, Foreground = (Brush)Application.Current.Resources["Muted"] });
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
    /// larp reads (`50%`, `0.5`; 100% or 1 is its default, "Jeu"). With `noneTip`, 0 % is offered too.
    /// </summary>
    StackPanel Density(string key, string? noneTip)
    {
        var offered = noneTip is null ? new[] { "75%", "50%", "25%" } : new[] { "75%", "50%", "25%", "0%" };
        var choices = new List<(string, string, bool, string)> { ("default", "Jeu", true, "Le nombre du jeu : larp ne touche pas à son code") };
        foreach (var o in offered) choices.Add((o, o.Replace("%", " %"), true, o == "0%" ? noneTip! : ""));
        return Seg(() => Choices.DensityShown(c.More(key), offered), v => { c.SetMore(key, v); Keep(); }, null, choices.ToArray());
    }

    void Build()
    {
        Row(RowFps, "Limite d'images", "Ce que le jeu vise. 30 se tient ici (mesuré). À 40, le jeu tombe à 23 fps et casse le rendu.",
            Seg(() => c.Fps, v => { c.Fps = v; Keep(); }, null, ("30", "30", true, ""),
                ("40", "40", false, "Mesuré le 06/12 : 23 fps au lieu de 30, ombres en blocs et cheveux de Lucia dorés"),
                ("60", "60", false, "Même mode que 40 : désactivé"),
                ("default", "Jeu", true, "La valeur du jeu")));
        Row(RowFg, "Génération d'images", "Des images créées entre deux du jeu. DLSS et XeSS : mêmes fps et même délai, XeSS coûte un peu moins à la carte (mesuré ici). Compte au prochain lancement.",
            Seg(() => c.Fg, v => { c.Fg = v; FgEnabled(); Keep(); }, fgButtons,
                ("off", "Off", true, ""),
                ("fsr", "FSR", true, "AMD FSR frame generation, une image entre deux : marche sur la RTX 3060 Ti (mesuré : 60 images/s pour 30 du jeu)"),
                ("dlss", "DLSS", dlssFg, dlssFg ? DlssFgTip
                    : "DLSS Frame Generation sur RTX 30 : il faut dlssg_for_sm86 à côté de larp.exe (install-jeu.ps1 le pose) ; manque "
                      + string.Join(", ", DlssFg.Missing(config.LarpDir))),
                ("xess", "XeSS", xessFg, xessFg ? XessFgTip
                    : "Intel XeSS-FG : il faut dlssg_for_sm86 et son dossier dlssg_sm86\\xefg à côté de larp.exe")));
        // A file's 5x or 6x (DLSS only) is larp's menu's: shown here only when the file has it.
        var times = new List<(string, string, bool, string)>
        {
            ("2x", "2x", true, "Une image créée par image du jeu. Mesuré ici en marchant : 55 images affichées par seconde, l'image du jeu montrée 17 ms après qu'elle est prête"),
            ("3x", "3x", true, "Deux images créées : 81 affichées par seconde, pour environ 6 ms de délai et 1 ms par image du jeu en plus"),
            ("4x", "4x", true, "Trois images créées : 105 par seconde, plus que les 100 Hz de ton écran ; 10 ms de délai de plus qu'en 2x"),
            ("auto", "Auto", true, AutoTimesTip),
        };
        if (c.Times is "5x" or "6x") times.Add((c.Times, c.Times, true, "Choisi dans le fichier : DLSS seulement"));
        Row(RowTimes, "Images affichées par image du jeu", "Pour DLSS et XeSS ; FSR en crée toujours une. Plus haut : plus fluide à l'œil, un peu plus de délai à la manette.",
            Seg(() => c.Times, v => { c.Times = v; Keep(); }, timesButtons, times.ToArray()));
        // The held choices (1 to 4) are larp's menu's: shown here only when the file has one.
        var held = c.More("frame_pacing") is "1" or "2" or "3" or "4" ? c.More("frame_pacing") : "";
        var pacing = new List<(string, string, bool, string)>
        {
            ("off", "Off", true, "larp espace lui-même les images. VSync coupée (ton cas) : 82 à 84 % des écarts à 3 ms près de l'idéal, mesuré en XeSS 3x le 13/12. Avec VSync : des écarts de 10, 20 ou 30 ms."),
            ("auto", "Auto", true, "VSync coupée (ton cas) : comme Off, larp espace lui-même les images (corrigé le 13/12 : avant, l'écran les tenait et elles arrivaient par rafales de 10 ms en 3x et 4x). Avec VSync : l'écran tient chaque image générée, sans freiner le jeu."),
        };
        if (held.Length > 0)
            pacing.Add((held, $"Tenu {held}", true, $"Choisi dans le menu F10 : chaque image tenue {held} rafraîchissement(s), le jeu attend l'écran (25 fps au plus à 100 Hz en 2x avec 2)"));
        // A file without the key is larp's default, off.
        Row(RowPacing, "Cadence des images générées", "VSync coupée, Off et Auto font la même chose : larp espace lui-même les images (82 à 84 % des écarts à 3 ms près de l'idéal). Auto ne change quelque chose qu'avec VSync.",
            Seg(() => c.More("frame_pacing") == "default" ? "off" : c.More("frame_pacing"), v => { c.SetMore("frame_pacing", v); Keep(); }, pacingButtons, pacing.ToArray()));
        Row(RowVsync, "VSync", "Ton écran est en 100 Hz : avec VSync, 30 fps deviennent 25 (mesuré). Coupé, l'image peut déchirer.",
            Switch(() => c.Vsync, v => { c.Vsync = v; Keep(); }));
        Row(RowReflex, "NVIDIA Reflex", "Moins de latence à la manette. Boost garde la carte à fond.",
            Seg(() => c.Reflex, v => { c.Reflex = v; Keep(); }, null, ("off", "Off", true, ""), ("on", "On", true, ""), ("boost", "Boost", true, "")));
        Row(RowCardPace, "Latence de la génération d'images", "Avec la génération d'images, le jeu peut laisser une image entière en attente sur la carte. larp retarde la lecture de la manette pour que la carte garde au moins environ 12 ms (Réduite) ou 8 ms (Minimale) de travail d'avance au lieu d'une image entière, et rattrape d'un coup une file qui s'allonge. Mesuré ici en XeSS, multiplicateur auto, en marchant, de la manette à l'écran (médiane des images en 3x) : 122 à 129 ms en Normale, 104 à 108 en Réduite, 95 à 102 en Minimale. Compte au prochain lancement.",
            Seg(() => config.CardPace, v => { config.CardPace = v; config.Save(); }, null,
                ("off", "Normale", true, "Le jeu envoie son travail dès qu'il peut : jusqu'à une image entière attend la carte"),
                ("12", "Réduite", true, "15 à 25 ms de moins, et autant sur les pires 10 % des images. À scène égale, même temps par image qu'en Normale (à 0,5 ms près en moyenne) ; images générées jusqu'à 5 points moins régulières (mesuré le 14/12)"),
                ("8", "Minimale", true, "22 à 25 ms de moins (5 à 9 de moins que Réduite, 3 à 10 sur les pires 10 %) ; larp envoie aussi ses gros lots en morceaux, ce qui réduit le coût de cette cible. Mais 0 à 2 ms de plus par image que Réduite selon les mesures (environ 1 ms, 0,5 fps), environ 14 % des images en 4x et des images générées 2 à 4 points moins régulières (mesuré le 14/12)")));
        var warp = FrameWarp.Ready(config.LarpDir);
        Row(RowFrameWarp, "NVIDIA Reflex 2 (Frame Warp)", "Chaque image affichée, les générées aussi, tourne au dernier moment vers où pointe le stick droit. Le jeu calcule 144 px de plus de chaque côté, hors de l'écran : en tournant, ce sont eux qui apparaissent au bord, au lieu d'une bande répétée. Pour garder le même nombre de pixels rendus en tout, l'échelle du DLSS baisse un peu (en Qualité : 0,62 au lieu de 0,67, au-dessus d'Équilibré). Mesuré ici avec la génération d'images, stick à fond : 47 % du retard de la caméra en virage enlevé, pas de perte de fps mesurable à ±1 fps près, coût attendu de l'ordre de 1 % (14/12). Compte au prochain lancement.",
            Seg(() => config.FrameWarp, v => { config.FrameWarp = v; config.Save(); }, null,
                ("off", "Off", true, ""),
                ("4", "4°", warp, warp
                    ? "Jusqu'à environ 4° de rotation par image, autour de l'objectif : pas de trous autour du personnage, pas de bande sur les côtés. Les coins haut et bas du côté où l'on tourne sont remplis par un reflet de 64 px de l'image (0,28 ms de carte par image tournée au lieu de 0,16) ; reste quelques pixels pointillés tout au bord près d'un objet proche. Écran 16:9 seulement pour la marge."
                    : "Il faut nvngx_latewarp.dll à côté de larp.exe")));

        Row(RowFullscreen, "Plein écran", "La fenêtre couvre l'écran, sans bord, dès le démarrage. Alt+Entrée bascule en jeu.",
            Switch(() => config.Fullscreen, v => { config.Fullscreen = v; config.Save(); }));
        Row(RowHeap, "Tas de shaders NVIDIA", "Le pilote garde le code des pipelines dans 512 Mio par défaut : le jeu en demande plus, et la carte décroche après le chargement. Windows demande l'accord d'un administrateur.",
            Seg(() => NvHeap.Last.Known ? NvHeap.Last.Mb.ToString() : "", v => SetHeap(int.Parse(v)), heapButtons,
                ("0", "Pilote", false, "Le défaut du pilote : 512 Mio"),
                ("1024", "1024 Mio", false, "Pour les cartes de 8 à 10 Go"),
                ("2048", "2048 Mio", false, "Pour les cartes de 12 Go et plus")));
        Row(RowStream, "Mémoire de streaming", "Ce que le jeu garde de textures et de modèles chargés, catégorie par catégorie ; son total reste le sien. Plus bas, des détails plus tôt flous ; plus haut, plus de mémoire de carte. Compte au prochain lancement.",
            Seg(() => config.StreamBudgetMb.ToString(), v => { config.StreamBudgetMb = int.Parse(v); config.Save(); }, null,
                ("0", "Auto", true, "Le choix de larp : catégories à un tiers de la mémoire de la carte (2 418 Mo sur 8 Go), sans refus en boucle"),
                ("3000", "3 000 Mo", true, "Catégories à 3 000 Mo : plus de détails gardés, plus de mémoire de carte"),
                ("4000", "Jeu", true, "Les catégories du jeu (3 977 Mo en tout) : pour une carte de 10 Go ou plus")));
        Row(RowRes, "Résolution", "Taille de sortie ; prise en compte au prochain démarrage.",
            Seg(() => c.Res, v => { c.Res = v; Keep(); }, null, ("1280x720", "720p", true, ""), ("1920x1080", "1080p", true, "Celle de ton écran"), ("2560x1440", "1440p", true, ""), ("default", "Jeu", true, "La valeur du jeu (4K)")));
        Row(RowUpscaler, "Upscaler", "DLSS ou FSR remplace l'upscaler du jeu. La génération d'images en a besoin.",
            Seg(() => c.Upscaler, v => { c.Upscaler = v; FgEnabled(); Keep(); }, null, ("dlss", "DLSS", true, ""), ("fsr", "FSR", true, ""), ("off", "Jeu", true, "L'upscaler du jeu (2/3 de la taille)")));
        Row(RowMode, "Qualité de l'upscaler", "Taille de rendu : Performance = la moitié de chaque côté.",
            Seg(() => c.Mode, v => { c.Mode = v; Keep(); }, null, ("quality", "Qualité", true, ""), ("balanced", "Équilibré", true, ""), ("performance", "Performance", true, ""), ("ultra performance", "Ultra perf", true, "")));
        Row(RowSharp, "Netteté de l'upscaler", "Accentuation de l'image agrandie : celle de FSR, ou NVIDIA Image Scaling avec DLSS.",
            More("upscaler_sharpening", null, ("default", "Auto", true, "La valeur de larp"), ("off", "Off", true, ""), ("0.3", "0,3", true, ""), ("0.5", "0,5", true, ""), ("0.8", "0,8", true, "")));
        Row(RowTextures, "Détail des textures", "Un cran plus bas enlève environ les trois quarts de la mémoire des textures proches : pour une carte dont la mémoire sature (ligne VRAM du panneau F9).",
            Seg(() => c.More("texture_detail") == "default" ? "full" : c.More("texture_detail"), v => { c.SetMore("texture_detail", v); Keep(); }, null,
                ("full", "Complet", true, "Les textures que le jeu demande"), ("1 level down", "−1 cran", true, ""), ("2 levels down", "−2 crans", true, "")));
        Row(RowVignette, "Vignette", "Les coins assombris de l'image, aussi en visant ou à grande vitesse.",
            MoreSwitch("vignette", v => v != "off", on => on ? "default" : "off"));

        // The world: less of it shown, for shorter frames. "Jeu" is larp's default, the title's own number,
        // for which larp changes none of the title's code; a file's 100% is the same.
        Row(RowPedestrians, "Densité des piétons", "Moins de passants dans les rues : le jeu montre moins de monde, pour des images plus courtes. 25 % au moins : une scène peut compter sur un passant. Gain non mesuré ici. Compte au prochain lancement.",
            Density("pedestrian_density", null));
        Row(RowTraffic, "Densité de la circulation", "Moins de véhicules, en route et garés : le jeu montre moins de monde, pour des images plus courtes. Gain non mesuré ici. Compte au prochain lancement.",
            Density("traffic_density", "Plus aucun véhicule : pas essayé en jeu, une scène peut manquer d'une voiture"));
        Row(RowObjects, "Distance des objets", "Plus bas, les objets passent plus près à un modèle moins détaillé : le jeu montre moins de détails au loin, pour des images plus courtes. Gain non mesuré ici. Compte au prochain lancement.",
            More("object_detail_distance", null, ("default", "Jeu", true, "La valeur du jeu"), ("0.75", "0,75", true, ""), ("0.5", "0,5", true, ""),
                ("0.25", "0,25", true, "Le plus court : des objets changent de modèle tout près")));

        Row(RowFirstPerson, "Vue à la première personne", "La vue depuis les yeux du personnage, à pied et au volant. F7 la bascule aussi en jeu.",
            MoreSwitch("first_person", v => v == "on", on => on ? "on" : "default"));
        Row(RowWeather, "Correctif météo (expérimental)", "Débloque la météo figée du jeu ; elle change ensuite lentement, à son rythme. Compte au prochain lancement.",
            MoreSwitch("weather_fix", v => v == "on", on => on ? "on" : "default"));

        Row(RowControls, "Commandes", "Auto : clavier et souris jusqu'à ce qu'une manette serve. Manette : la souris n'est plus capturée. Compte au prochain lancement.",
            More("controls", null, ("auto", "Auto", true, ""), ("pad", "Manette", true, ""), ("mnk", "Clavier-souris", true, "")));
        Row(RowPrompts, "Icônes des boutons", "Les symboles affichés en jeu, choisis au lancement.",
            More("prompts", null, ("auto", "Auto", true, "PlayStation si une DualSense ou une DualShock 4 est branchée, Xbox sinon, touches sans manette"),
                ("xbox", "Xbox", true, ""), ("playstation", "PlayStation", true, ""), ("keys", "Touches", true, "")));

        Row(RowPads, "Manettes lues", "Toutes passe par SDL3 : Xbox, PlayStation et Switch Pro.",
            Seg(() => config.Pads, v => { config.Pads = v; config.Save(); RestartPads(); }, null,
                ("sdl", "Toutes", true, "SDL3 : Xbox, DualShock 4, DualSense, Switch Pro, en USB ou Bluetooth"),
                ("xinput", "Xbox seulement", true, "XInput : manettes Xbox et manettes virtuelles (DS4Windows, BetterJoy…)")));

        Row(RowPerf, "Panneau de performances au démarrage", "Le même que F9 : images par seconde, temps d'image, mémoire.",
            Switch(() => config.PerfPanel, v => { config.PerfPanel = v; config.Save(); }));
        Row(RowClose, "Fermer le lanceur quand le jeu démarre", "Le jeu ne dépend pas du lanceur.",
            Switch(() => config.CloseOnStart, v => { config.CloseOnStart = v; config.Save(); }));

        FgEnabled();
        Summary();
        RestartPads();
    }

    void FgEnabled()
    {
        foreach (var b in fgButtons)
            if ((string)b.Tag == "fsr") b.IsEnabled = c.Upscaler != "off";
            else if ((string)b.Tag == "dlss") b.IsEnabled = c.Upscaler != "off" && dlssFg;
            else if ((string)b.Tag == "xess") b.IsEnabled = c.Upscaler != "off" && xessFg;
        if ((c.Upscaler == "off" && c.Fg != "off") || (c.Fg == "dlss" && !dlssFg) || (c.Fg == "xess" && !xessFg))
            fgButtons.First(b => (string)b.Tag == "off").IsChecked = true;
        // The multiplier is DLSS's and XeSS's; its value stays as it is for the others.
        foreach (var b in timesButtons) b.IsEnabled = c.Fg is "dlss" or "xess" && c.Upscaler != "off";
        // The pacing of generated pictures means nothing without them; its value stays as it is.
        foreach (var b in pacingButtons) b.IsEnabled = c.Fg != "off" && c.Upscaler != "off";
    }

    void Summary()
    {
        Chips.Children.Clear();
        void Chip(string text)
        {
            Chips.Children.Add(new Border
            {
                CornerRadius = new CornerRadius(8),
                Background = new SolidColorBrush(Color.FromArgb(0x22, 0xFF, 0xFF, 0xFF)),
                BorderBrush = new SolidColorBrush(Color.FromArgb(0x30, 0xFF, 0xFF, 0xFF)),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(10, 4, 10, 4),
                Margin = new Thickness(0, 0, 6, 6),
                Child = new TextBlock { Text = text, FontSize = 12 },
            });
        }
        Chip(c.Fps == "default" ? "FPS du jeu" : $"{c.Fps} FPS");
        Chip(c.Upscaler == "off" ? "Sans FG" : c.Fg switch { "fsr" => "FSR FG 2x", "dlss" => $"DLSS FG {(c.Times == "auto" ? "Auto" : c.Times)}", "xess" => $"XeSS FG {(c.Times == "auto" ? "Auto" : c.Times)}", _ => "Sans FG" });
        if (c.Upscaler != "off" && c.Fg != "off" && c.More("frame_pacing") is not ("off" or "default"))
            Chip(c.More("frame_pacing") == "auto" ? "Cadence auto" : $"Tenu {c.More("frame_pacing")}");
        if (c.Upscaler != "off" && c.Fg != "off" && config.CardPace is "12" or "8") Chip(config.CardPace == "8" ? "Latence FG minimale" : "Latence FG réduite");
        if (config.FrameWarp == "4") Chip("Reflex 2 · 4°");
        Chip(c.Vsync ? "VSync" : "Sans VSync");
        Chip(config.Fullscreen ? "Plein écran" : "Fenêtré");
        if (NvHeap.Last.Known) Chip($"Tas {(NvHeap.Last.Mb == 0 ? 512 : NvHeap.Last.Mb)} Mio");
        if (config.StreamBudgetMb > 0) Chip($"Streaming {config.StreamBudgetMb} Mo");
        Chip(GameLanguage());
        Chip((c.Res == "default" ? "Résolution du jeu" : c.Res.Replace("x", "×")) + (c.Upscaler == "off" ? "" : $" · {c.Upscaler.ToUpperInvariant()}"));
    }

    /// <summary>The title takes the language of Windows (its crash report here: "System Language: French").</summary>
    static string GameLanguage()
    {
        // Asked of Windows itself: the launcher is built without culture data, so .NET's own culture
        // is the invariant one whatever the system's language.
        return (GetUserDefaultUILanguage() & 0x3FF) switch
        {
            0x0C => "VF",
            0x09 => "Anglais",
            0x0A => "Espagnol",
            0x07 => "Allemand",
            0x10 => "Italien",
            0x16 => "Portugais",
            _ => "Langue de Windows",
        };
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern ushort GetUserDefaultUILanguage();

    // ---- NVIDIA's shader heap ----

    /// <summary>Reads the driver's setting and the card off the window's thread, then shows them.</summary>
    async void ReadHeap()
    {
        var (state, found) = await System.Threading.Tasks.Task.Run(() => (NvHeap.Read(config), NvHeap.FindCard()));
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
        string advice = card is null ? "" : $" Conseillé pour ta {card.Name} ({card.MemoryMb / 1024.0:0.#} Go) : {card.Advised} Mio.";
        string color;
        if (error.Length > 0) { HeapNote.Text = error; color = "Bad"; }
        else if (!state.Known) { HeapNote.Text = $"Le pilote NVIDIA ne répond pas ({state.Detail}) : rien à régler sur une carte AMD ou Intel."; color = "Faint"; }
        else if (state.Mb == 0) { HeapNote.Text = "512 Mio, le défaut du pilote : trop peu pour le jeu." + advice; color = "Warn"; }
        else if (card is not null && state.Mb != card.Advised) { HeapNote.Text = $"{state.Mb} Mio en place." + advice + " Compte au prochain lancement du jeu."; color = "Warn"; }
        else { HeapNote.Text = $"{state.Mb} Mio en place pour larp.exe" + (card is null ? "." : $", la valeur conseillée pour ta {card.Name}.") + " Compte au prochain lancement du jeu."; color = "Good"; }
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
        HeapNote.Text = "Windows demande l'accord d'un administrateur…";
        HeapDot.Fill = (Brush)Application.Current.Resources["Warn"];
        var (state, error) = await System.Threading.Tasks.Task.Run(() => NvHeap.Set(config, mb));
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
            PadsNote.Text = "Le jeu tient les manettes pendant qu'il tourne.";
            PadsList.ItemsSource = null;
            PadsEmpty.Visibility = Visibility.Collapsed;
            return;
        }
        var (names, note) = pads.Now;
        PadsNote.Text = note.Length > 0 ? $"Vu par {note}" : "Recherche…";
        if (!(PadsList.ItemsSource is List<string> old && old.SequenceEqual(names))) PadsList.ItemsSource = names;
        PadsEmpty.Visibility = names.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
    }

    // ---- state ----

    void Refresh()
    {
        var checks = Checks.Run(config);
        ChecksList.ItemsSource = checks.Select(c => new CheckRow(
            c.Name + (c.Ok ? "" : " : " + (c.Miss ?? (c.Needed ? "manquant" : "absent"))),
            (Brush)Application.Current.Resources[c.Ok ? "Good" : c.Needed ? "Bad" : "Warn"],
            c.Detail)).ToList();
        bool ready = checks.All(c => c.Ok || !c.Needed);
        bool running = Game.Running().Length > 0;

        if (running)
        {
            runningSince ??= DateTime.Now;
            starting = false;
            if (pads is not null) { pads.Dispose(); pads = null; }
            var t = DateTime.Now - runningSince.Value;
            SetStatus($"En jeu depuis {(int)t.TotalMinutes:00}:{t.Seconds:00}", "Warn", pulse: true);
            PlayText.Text = "EN JEU";
            PlayButton.IsEnabled = false;
            RunningButtons.Visibility = Visibility.Visible;
        }
        else
        {
            if (runningSince is not null)
            {
                runningSince = null;
                Log.Line("the game ended");
                // larp's own menu may have changed the files while it ran.
                Reload();
                SetStatus("Partie terminée. Le journal est dans Journaux.", "Good", pulse: false);
                RestartPads();
            }
            else if (starting)
            {
                SetStatus("Démarrage…", "Warn", pulse: true);
            }
            else if (!ready)
            {
                SetStatus("Il manque de quoi lancer : voir la liste en bas.", "Bad", pulse: false);
            }
            else if (StatusText.Text.StartsWith("En jeu") || StatusText.Text.StartsWith("Il manque"))
            {
                SetStatus("Prêt", "Good", pulse: false);
            }
            PlayText.Text = starting ? "DÉMARRAGE…" : "JOUER";
            PlayButton.IsEnabled = ready && !starting;
            RunningButtons.Visibility = Visibility.Collapsed;
        }
        ShowPads();
    }

    bool pulsing;

    void SetStatus(string text, string color, bool pulse)
    {
        StatusText.Text = text;
        StatusDot.Fill = (Brush)Application.Current.Resources[color];
        if (pulse == pulsing) return;
        pulsing = pulse;
        if (pulse)
        {
            var a = new DoubleAnimation(1, 1.8, TimeSpan.FromSeconds(0.8)) { AutoReverse = true, RepeatBehavior = RepeatBehavior.Forever, EasingFunction = new SineEase() };
            DotScale.BeginAnimation(ScaleTransform.ScaleXProperty, a);
            DotScale.BeginAnimation(ScaleTransform.ScaleYProperty, a);
        }
        else
        {
            DotScale.BeginAnimation(ScaleTransform.ScaleXProperty, null);
            DotScale.BeginAnimation(ScaleTransform.ScaleYProperty, null);
        }
    }

    // ---- actions ----

    async void OnPlay(object sender, RoutedEventArgs e)
    {
        if (Game.Running().Length > 0) return;
        try
        {
            starting = true;
            Refresh();
            Write();
            pads?.Dispose();
            pads = null;
            lastLog = Game.Start(config);
            if (config.CloseOnStart)
            {
                await System.Threading.Tasks.Task.Delay(1500);
                Close();
                return;
            }
            // larp opens its window after a few seconds; the launcher steps aside.
            for (int i = 0; i < 40 && Game.Running().Length == 0; i++) await System.Threading.Tasks.Task.Delay(250);
            if (Game.Running().Length == 0)
            {
                starting = false;
                SetStatus("larp ne s'est pas lancé : ouvre le journal (Journaux).", "Bad", pulse: false);
                RestartPads();
                return;
            }
            WindowState = WindowState.Minimized;
        }
        catch (Exception ex)
        {
            starting = false;
            Log.Line($"start failed: {ex}");
            SetStatus($"Échec du lancement : {ex.Message}", "Bad", pulse: false);
            RestartPads();
        }
    }

    void OnShowGame(object sender, RoutedEventArgs e) => Game.Show();

    void OnCloseGame(object sender, RoutedEventArgs e)
    {
        if (Game.Close() > 0) SetStatus("Fermeture du jeu (le cache est écrit en sortant)…", "Warn", pulse: true);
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
    }

    void OnMinimize(object sender, RoutedEventArgs e) => WindowState = WindowState.Minimized;
    void OnQuit(object sender, RoutedEventArgs e) => Close();

    // ---- motion ----

    void Animate()
    {
        void Drift(TranslateTransform t, double x, double y, double seconds)
        {
            var ease = new SineEase { EasingMode = EasingMode.EaseInOut };
            t.BeginAnimation(TranslateTransform.XProperty, new DoubleAnimation(0, x, TimeSpan.FromSeconds(seconds)) { AutoReverse = true, RepeatBehavior = RepeatBehavior.Forever, EasingFunction = ease });
            t.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(0, y, TimeSpan.FromSeconds(seconds * 1.3)) { AutoReverse = true, RepeatBehavior = RepeatBehavior.Forever, EasingFunction = ease });
        }
        Drift(Orb1Move, 60, 40, 9);
        Drift(Orb2Move, -50, 70, 11);

        // The cards come in one after the other.
        int i = 0;
        foreach (FrameworkElement card in Cards.Children)
        {
            var move = new TranslateTransform(0, 18);
            card.RenderTransform = move;
            card.Opacity = 0;
            var delay = TimeSpan.FromMilliseconds(80 + 70 * i++);
            var ease = new CubicEase { EasingMode = EasingMode.EaseOut };
            card.BeginAnimation(OpacityProperty, new DoubleAnimation(0, 1, TimeSpan.FromMilliseconds(380)) { BeginTime = delay });
            move.BeginAnimation(TranslateTransform.YProperty, new DoubleAnimation(18, 0, TimeSpan.FromMilliseconds(460)) { BeginTime = delay, EasingFunction = ease });
        }
    }
}
