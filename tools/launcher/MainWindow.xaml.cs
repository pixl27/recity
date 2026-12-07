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

    sealed record CheckRow(string Text, Brush Dot, string Detail);

    public MainWindow()
    {
        InitializeComponent();
        Log.Dir = config.LogDir;
        Game.Dir = config.LarpDir;
        ini = Ini.Open(config.SettingsFile);
        Read();
        Build();
        Loaded += (_, _) => { Animate(); Refresh(); };
        tick.Tick += (_, _) => Refresh();
        tick.Start();
        Closed += (_, _) => { pads?.Dispose(); config.Save(); };
    }

    void Read() => c = Choices.Read(ini);

    void Write() => c.Write(config.SettingsFile);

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
    StackPanel Seg(string current, Action<string> chosen, List<RadioButton>? keep, params (string value, string text, bool on, string tip)[] choices)
    {
        var panel = new StackPanel { Orientation = Orientation.Horizontal };
        var group = "g" + groups++;
        foreach (var c in choices)
        {
            var b = new RadioButton { Content = c.text, GroupName = group, Style = (Style)Application.Current.Resources["Seg"], IsEnabled = c.on, Tag = c.value };
            if (c.tip.Length > 0) { b.ToolTip = c.tip; ToolTipService.SetShowOnDisabled(b, true); }
            b.IsChecked = c.value == current;
            var v = c.value;
            b.Checked += (_, _) => { chosen(v); Summary(); };
            panel.Children.Add(b);
            keep?.Add(b);
        }
        return panel;
    }

    CheckBox Switch(bool on, Action<bool> changed)
    {
        var s = new CheckBox { IsChecked = on, Style = (Style)Application.Current.Resources["Switch"] };
        s.Checked += (_, _) => { changed(true); Summary(); };
        s.Unchecked += (_, _) => { changed(false); Summary(); };
        return s;
    }

    void Build()
    {
        Row(RowFps, "Limite d'images", "Ce que le jeu vise. 30 se tient ici (mesuré). À 40, le jeu tombe à 23 fps et casse le rendu.",
            Seg(c.Fps, v => c.Fps = v, null, ("30", "30", true, ""),
                ("40", "40", false, "Mesuré le 06/12 : 23 fps au lieu de 30, ombres en blocs et cheveux de Lucia dorés"),
                ("60", "60", false, "Même mode que 40 : désactivé"),
                ("default", "Jeu", true, "La valeur du jeu")));
        Row(RowFg, "Génération d'images", "Une image créée entre deux du jeu : 30 → 60 affichées.",
            Seg(c.Fg, v => c.Fg = v, fgButtons,
                ("off", "Off", true, ""),
                ("fsr", "FSR 2x", true, "AMD FSR frame generation : marche sur la RTX 3060 Ti (mesuré : 60 images/s pour 30 du jeu)"),
                ("dlss", "DLSS", false, "DLSS Frame Generation : refusée par la RTX 3060 Ti (le pilote répond 0xBAD0000B ; il faut une RTX 40 ou plus)")));
        Row(RowVsync, "VSync", "Ton écran est en 100 Hz : avec VSync, 30 fps deviennent 25 (mesuré). Coupé, l'image peut déchirer.",
            Switch(c.Vsync, v => c.Vsync = v));
        Row(RowReflex, "NVIDIA Reflex", "Moins de latence à la manette. Boost garde la carte à fond.",
            Seg(c.Reflex, v => c.Reflex = v, null, ("off", "Off", true, ""), ("on", "On", true, ""), ("boost", "Boost", true, "")));

        Row(RowFullscreen, "Plein écran", "La fenêtre couvre l'écran, sans bord, dès le démarrage. Alt+Entrée bascule en jeu.",
            Switch(c.Fullscreen, v => c.Fullscreen = v));
        Row(RowRes, "Résolution", "Taille de sortie ; prise en compte au prochain démarrage.",
            Seg(c.Res, v => c.Res = v, null, ("1280x720", "720p", true, ""), ("1920x1080", "1080p", true, "Celle de ton écran"), ("2560x1440", "1440p", true, ""), ("default", "Jeu", true, "La valeur du jeu (4K)")));
        Row(RowUpscaler, "Upscaler", "DLSS ou FSR remplace l'upscaler du jeu. La génération d'images en a besoin.",
            Seg(c.Upscaler, v => { c.Upscaler = v; FgEnabled(); }, null, ("dlss", "DLSS", true, ""), ("fsr", "FSR", true, ""), ("off", "Jeu", true, "L'upscaler du jeu (2/3 de la taille)")));
        Row(RowMode, "Qualité de l'upscaler", "Taille de rendu : Performance = la moitié de chaque côté.",
            Seg(c.Mode, v => c.Mode = v, null, ("quality", "Qualité", true, ""), ("balanced", "Équilibré", true, ""), ("performance", "Performance", true, ""), ("ultra performance", "Ultra perf", true, "")));

        Row(RowPads, "Manettes lues", "Toutes passe par SDL3 : Xbox, PlayStation et Switch Pro.",
            Seg(config.Pads, v => { config.Pads = v; config.Save(); RestartPads(); }, null,
                ("sdl", "Toutes", true, "SDL3 : Xbox, DualShock 4, DualSense, Switch Pro, en USB ou Bluetooth"),
                ("xinput", "Xbox seulement", true, "XInput : manettes Xbox et manettes virtuelles (DS4Windows, BetterJoy…)")));

        Row(RowPerf, "Panneau de performances au démarrage", "Le même que F9 : images par seconde, temps d'image, mémoire.",
            Switch(config.PerfPanel, v => { config.PerfPanel = v; config.Save(); }));
        Row(RowClose, "Fermer le lanceur quand le jeu démarre", "Le jeu ne dépend pas du lanceur.",
            Switch(config.CloseOnStart, v => { config.CloseOnStart = v; config.Save(); }));

        FgEnabled();
        Summary();
        RestartPads();
    }

    void FgEnabled()
    {
        foreach (var b in fgButtons)
            if ((string)b.Tag == "fsr") b.IsEnabled = c.Upscaler != "off";
        if (c.Upscaler == "off" && c.Fg != "off")
            fgButtons.First(b => (string)b.Tag == "off").IsChecked = true;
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
        Chip(c.Fg == "fsr" && c.Upscaler != "off" ? "FSR FG 2x" : "Sans FG");
        Chip(c.Vsync ? "VSync" : "Sans VSync");
        Chip(c.Fullscreen ? "Plein écran" : "Fenêtré");
        Chip(GameLanguage());
        Chip((c.Res == "default" ? "Résolution du jeu" : c.Res.Replace("x", "×")) + (c.Upscaler == "off" ? "" : $" · {c.Upscaler.ToUpperInvariant()}"));
    }

    /// <summary>The title takes the language of Windows (its crash report here: "System Language: French").</summary>
    static string GameLanguage()
    {
        var ui = System.Globalization.CultureInfo.CurrentUICulture;
        return ui.TwoLetterISOLanguageName == "fr" ? "VF" : ui.Parent.NativeName;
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
            c.Name + (c.Ok ? "" : c.Needed ? " : manquant" : " : absent"),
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
