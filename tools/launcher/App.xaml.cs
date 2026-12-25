using System;
using System.Linq;
using System.Windows;

namespace LarpLauncher;

public partial class App : Application
{
    /// <summary>
    /// `ReCity.exe --start` starts the game with the settings file as it is, without the window, and
    /// returns (the game does not depend on the launcher). Exit code 1 when something a start needs is missing.
    /// </summary>
    protected override void OnStartup(StartupEventArgs e)
    {
        if (e.Args.Length == 0 && Updater.Redirect()) { Shutdown(0); return; }
        if (e.Args.Any(a => a == "--start"))
        {
            var config = Config.Load();
            Log.Dir = config.LogDir;
            Game.Dir = config.LarpDir;
            Game.HustlerDir = config.HustlerDir;
            var missing = Checks.Run(config).Where(c => c.Needed && !c.Ok).ToList();
            if (missing.Count > 0)
            {
                Log.Line("--start: missing " + string.Join(", ", missing.Select(c => c.Detail)));
                Shutdown(1);
                return;
            }
            if (Game.Running().Length > 0)
            {
                Log.Line("--start: larp already runs");
                Shutdown(2);
                return;
            }
            try
            {
                Choices.Read(Ini.Open(config.SettingsFile), MenuFile.Open(MenuFile.Beside(config.SettingsFile)), config.LarpDir).Write(config.SettingsFile, config.LarpDir);
                Game.Start(config);
                Shutdown(0);
            }
            catch (Exception ex) { Log.Line($"--start failed: {ex}"); Shutdown(3); }
            return;
        }
        // `--capture <title>`: the screenshot code run on the first window whose title holds <title> (a check
        // of Shots.Capture without the game). Exit code 0 and the picture's path in launcher.log, else 1.
        int at = Array.IndexOf(e.Args, "--capture");
        if (at >= 0 && at + 1 < e.Args.Length)
        {
            var config = Config.Load();
            Log.Dir = config.LogDir;
            var h = Game.FindWindow(e.Args[at + 1]);
            var path = h == IntPtr.Zero ? null : Shots.Capture(h);
            Log.Line($"--capture {e.Args[at + 1]}: {path ?? "nothing"}");
            Shutdown(path is null ? 1 : 0);
            return;
        }
        base.OnStartup(e);
        new MainWindow().Show();
    }
}
