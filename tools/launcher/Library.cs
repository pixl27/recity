using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace LarpLauncher;

/// <summary>One play session: when larp was started and when its log was last written.</summary>
public sealed class Session
{
    public DateTime Start { get; set; }
    public DateTime End { get; set; }
    /// <summary>What the launcher started the game with, e.g. "30 FPS · XeSS FG 3x · DLSS".</summary>
    public string Setup { get; set; } = "";
    /// <summary>The run's error log (larp's output), while it is still kept.</summary>
    public string Log { get; set; } = "";
    public TimeSpan Length => End > Start ? End - Start : TimeSpan.Zero;
}

/// <summary>
/// The play history, in sessions.json beside the launcher. Each start the launcher makes writes a pair of
/// logs named after its time (jeu_yyyy-MM-dd_HH-mm-ss.log/.err); a session's end is the last write of its
/// logs, so a session is known even when the launcher was closed while the game ran.
/// </summary>
public static class Sessions
{
    static string FilePath => Path.Combine(AppContext.BaseDirectory, "sessions.json");
    static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public static List<Session> Load()
    {
        try
        {
            if (File.Exists(FilePath))
                return JsonSerializer.Deserialize<List<Session>>(File.ReadAllText(FilePath)) ?? new();
        }
        catch (Exception e) { LarpLauncher.Log.Line($"sessions.json not read: {e.Message}"); }
        return new();
    }

    static void Save(List<Session> all)
    {
        try { File.WriteAllText(FilePath, JsonSerializer.Serialize(all, Json)); }
        catch (Exception e) { LarpLauncher.Log.Line($"sessions.json not written: {e.Message}"); }
    }

    /// <summary>The start recorded with the settings it used, before larp writes anything.</summary>
    public static void Started(string errLog, string setup)
    {
        var start = StampOf(errLog) ?? DateTime.Now;
        var all = Load();
        if (all.All(s => s.Start != start)) all.Add(new Session { Start = start, End = start, Setup = setup, Log = errLog });
        Save(all);
    }

    /// <summary>
    /// The history brought up to date from the log folder (sessions started before this launcher, ends of
    /// sessions it did not see end), newest first. Sessions shorter than a minute are left out: a start
    /// that failed.
    /// </summary>
    public static List<Session> Scan(string logDir)
    {
        var all = Load();
        bool changed = false;
        try
        {
            if (Directory.Exists(logDir))
                foreach (var f in new DirectoryInfo(logDir).GetFiles("jeu_*.log"))
                {
                    var start = StampOf(f.Name);
                    if (start is null) continue;
                    var err = Path.ChangeExtension(f.FullName, ".err");
                    var end = f.LastWriteTime;
                    if (File.Exists(err)) { var e = File.GetLastWriteTime(err); if (e > end) end = e; }
                    var s = all.FirstOrDefault(x => x.Start == start.Value);
                    if (s is null)
                    {
                        all.Add(new Session { Start = start.Value, End = end, Log = File.Exists(err) ? err : f.FullName });
                        changed = true;
                    }
                    else if (end > s.End)
                    {
                        s.End = end;
                        changed = true;
                    }
                }
        }
        catch (Exception e) { LarpLauncher.Log.Line($"sessions not scanned: {e.Message}"); }
        if (changed) Save(all);
        return all.Where(s => s.Length.TotalMinutes >= 1).OrderByDescending(s => s.Start).ToList();
    }

    static DateTime? StampOf(string path)
    {
        var name = Path.GetFileNameWithoutExtension(path);
        if (!name.StartsWith("jeu_", StringComparison.Ordinal)) return null;
        return DateTime.TryParseExact(name[4..], "yyyy-MM-dd_HH-mm-ss", CultureInfo.InvariantCulture, DateTimeStyles.None, out var d) ? d : null;
    }
}

/// <summary>The player's screenshots: the launcher's own captures, and Game Bar captures of the game's window.</summary>
public static class Shots
{
    public static string Dir => Path.Combine(AppContext.BaseDirectory, "screenshots");

    /// <summary>Xbox Game Bar's folder (Win+Alt+PrtScn), where captures are named after the window.</summary>
    static string GameBarDir => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Videos", "Captures");

    public static List<FileInfo> List()
    {
        var found = new List<FileInfo>();
        try
        {
            if (Directory.Exists(Dir))
                found.AddRange(new DirectoryInfo(Dir).EnumerateFiles().Where(IsPicture));
            if (Directory.Exists(GameBarDir))
                found.AddRange(new DirectoryInfo(GameBarDir).EnumerateFiles().Where(f => IsPicture(f) &&
                    (f.Name.Contains("larp", StringComparison.OrdinalIgnoreCase) || f.Name.Contains("Grand Theft", StringComparison.OrdinalIgnoreCase))));
        }
        catch (Exception e) { Log.Line($"screenshots not listed: {e.Message}"); }
        return found.OrderByDescending(f => f.LastWriteTimeUtc).ToList();
    }

    static bool IsPicture(FileInfo f) => f.Extension.ToLowerInvariant() is ".png" or ".jpg" or ".jpeg";

    /// <summary>A picture read off the disk at a given width, not held open (the file can be deleted while shown).</summary>
    public static BitmapImage? Load(string path, int width)
    {
        try
        {
            var b = new BitmapImage();
            b.BeginInit();
            b.UriSource = new Uri(path);
            b.CacheOption = BitmapCacheOption.OnLoad;
            b.CreateOptions = BitmapCreateOptions.IgnoreColorProfile;
            if (width > 0) b.DecodePixelWidth = width;
            b.EndInit();
            b.Freeze();
            return b;
        }
        catch { return null; }
    }

    [StructLayout(LayoutKind.Sequential)] struct RECT { public int Left, Top, Right, Bottom; }
    [StructLayout(LayoutKind.Sequential)] struct POINT { public int X, Y; }
    [DllImport("user32.dll")] static extern bool GetClientRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] static extern bool ClientToScreen(IntPtr h, ref POINT p);
    [DllImport("user32.dll")] static extern IntPtr GetDC(IntPtr h);
    [DllImport("user32.dll")] static extern int ReleaseDC(IntPtr h, IntPtr dc);
    [DllImport("user32.dll")] static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("gdi32.dll")] static extern IntPtr CreateCompatibleDC(IntPtr dc);
    [DllImport("gdi32.dll")] static extern IntPtr CreateCompatibleBitmap(IntPtr dc, int w, int h);
    [DllImport("gdi32.dll")] static extern IntPtr SelectObject(IntPtr dc, IntPtr o);
    [DllImport("gdi32.dll")] static extern bool BitBlt(IntPtr dst, int x, int y, int w, int h, IntPtr src, int sx, int sy, uint rop);
    [DllImport("gdi32.dll")] static extern bool DeleteDC(IntPtr dc);
    [DllImport("gdi32.dll")] static extern bool DeleteObject(IntPtr o);

    /// <summary>
    /// The client area of `window` as it is on the screen, saved as a PNG in the screenshots folder.
    /// Copied from the screen first (what the player sees, the game's borderless window included); a black
    /// copy (a window the screen copy cannot read) is taken again through the window itself.
    /// </summary>
    public static string? Capture(IntPtr window)
    {
        if (!GetClientRect(window, out var r)) return null;
        int w = r.Right - r.Left, h = r.Bottom - r.Top;
        if (w < 16 || h < 16) return null;
        var at = new POINT();
        ClientToScreen(window, ref at);

        BitmapSource? Grab(bool throughWindow)
        {
            IntPtr screen = GetDC(IntPtr.Zero), mem = CreateCompatibleDC(screen), bmp = CreateCompatibleBitmap(screen, w, h);
            var old = SelectObject(mem, bmp);
            try
            {
                // PW_CLIENTONLY | PW_RENDERFULLCONTENT; SRCCOPY | CAPTUREBLT.
                bool ok = throughWindow ? PrintWindow(window, mem, 0x1 | 0x2) : BitBlt(mem, 0, 0, w, h, screen, at.X, at.Y, 0x00CC0020 | 0x40000000);
                if (!ok) return null;
                SelectObject(mem, old);
                var src = Imaging.CreateBitmapSourceFromHBitmap(bmp, IntPtr.Zero, Int32Rect.Empty, BitmapSizeOptions.FromEmptyOptions());
                src.Freeze();
                return src;
            }
            finally
            {
                SelectObject(mem, old);
                DeleteObject(bmp);
                DeleteDC(mem);
                ReleaseDC(IntPtr.Zero, screen);
            }
        }

        var shot = Grab(false);
        if (shot is null || IsBlack(shot)) shot = Grab(true) ?? shot;
        if (shot is null) return null;

        Directory.CreateDirectory(Dir);
        var path = Path.Combine(Dir, $"ReCity_{DateTime.Now:yyyy-MM-dd_HH-mm-ss-fff}.png");
        var enc = new PngBitmapEncoder();
        enc.Frames.Add(BitmapFrame.Create(shot));
        using (var f = File.Create(path)) enc.Save(f);
        Log.Line($"screenshot: {path} ({w}x{h})");
        return path;
    }

    /// <summary>Whether a sample of the picture's pixels is all black.</summary>
    static bool IsBlack(BitmapSource s)
    {
        var conv = new FormatConvertedBitmap(s, PixelFormats.Bgra32, null, 0);
        int stride = conv.PixelWidth * 4;
        var row = new byte[stride];
        for (int i = 1; i < 8; i++)
        {
            conv.CopyPixels(new Int32Rect(0, conv.PixelHeight * i / 8, conv.PixelWidth, 1), row, stride, 0);
            for (int x = 0; x < row.Length; x += 4)
                if (row[x] > 8 || row[x + 1] > 8 || row[x + 2] > 8) return false;
        }
        return true;
    }
}

/// <summary>Pictures that ship with the player's own copy of the game, read from its folder, never copied.</summary>
public static class Art
{
    /// <summary>The package's splash picture (1920x1080), or null.</summary>
    public static BitmapImage? Splash(Config c)
    {
        var p = Path.Combine(c.GameDir, "xbs_splash.png");
        return c.GameDir.Length > 0 && File.Exists(p) ? Shots.Load(p, 1920) : null;
    }
}
