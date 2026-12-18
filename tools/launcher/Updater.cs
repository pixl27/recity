using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace LarpLauncher;

/// <summary>
/// Updates from the project's GitHub releases: the latest release's Windows zip is downloaded, checked
/// against the SHA-256 its notes give, and unpacked over the launcher's folder. The player's own files stay:
/// launcher.json, sessions.json, every .ini already there, and the data, cache, logs and screenshots folders.
/// </summary>
public static class Updater
{
    public const string Repo = "pixl27/recity";
    public static string ReleasesPage => $"https://github.com/{Repo}/releases";
    public static string SourcePage => $"https://github.com/{Repo}";

    public sealed record Release(Version Version, string Tag, string Title, string Notes, DateTime Published, string ZipUrl, string ZipName, long ZipSize, string? Sha256, string Page);

    public static Version Current
    {
        get
        {
            var v = Assembly.GetEntryAssembly()?.GetName().Version ?? new Version(0, 0);
            return v;
        }
    }

    /// <summary>"2026.12.18.2" without trailing zero parts.</summary>
    public static string Show(Version v)
    {
        var parts = new List<int> { v.Major, v.Minor };
        if (v.Build > 0 || v.Revision > 0) parts.Add(Math.Max(v.Build, 0));
        if (v.Revision > 0) parts.Add(v.Revision);
        return string.Join(".", parts);
    }

    static HttpClient Client()
    {
        var h = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        h.DefaultRequestHeaders.UserAgent.ParseAdd("ReCity-Launcher");
        return h;
    }

    static Version? Parse(string tag)
    {
        var m = Regex.Match(tag, @"\d+(\.\d+){1,3}");
        return m.Success && Version.TryParse(m.Value, out var v) ? v : null;
    }

    /// <summary>The latest published release, or null with the reason.</summary>
    public static async Task<(Release? release, string error)> Latest()
    {
        try
        {
            using var h = Client();
            h.Timeout = TimeSpan.FromSeconds(15);
            var json = await h.GetStringAsync($"https://api.github.com/repos/{Repo}/releases/latest");
            using var doc = JsonDocument.Parse(json);
            var r = doc.RootElement;
            var tag = r.GetProperty("tag_name").GetString() ?? "";
            var version = Parse(tag);
            if (version is null) return (null, $"Release tag {tag} has no version number.");
            var notes = r.TryGetProperty("body", out var b) ? b.GetString() ?? "" : "";
            string zipUrl = "", zipName = "";
            long size = 0;
            foreach (var a in r.GetProperty("assets").EnumerateArray())
            {
                var name = a.GetProperty("name").GetString() ?? "";
                if (name.EndsWith("-windows.zip", StringComparison.OrdinalIgnoreCase))
                {
                    zipName = name;
                    zipUrl = a.GetProperty("browser_download_url").GetString() ?? "";
                    size = a.GetProperty("size").GetInt64();
                }
            }
            if (zipUrl.Length == 0) return (null, $"Release {tag} has no Windows zip.");
            // The notes list "`<zip name>` ... `<sha-256>`" on one line.
            string? sha = null;
            foreach (var line in notes.Split('\n'))
                if (line.Contains(zipName, StringComparison.OrdinalIgnoreCase))
                {
                    var m = Regex.Match(line, @"\b[0-9a-fA-F]{64}\b");
                    if (m.Success) { sha = m.Value.ToLowerInvariant(); break; }
                }
            var published = r.TryGetProperty("published_at", out var p) && p.TryGetDateTime(out var d) ? d.ToLocalTime() : DateTime.Now;
            var title = r.TryGetProperty("name", out var n) ? n.GetString() ?? tag : tag;
            var page = r.TryGetProperty("html_url", out var u) ? u.GetString() ?? ReleasesPage : ReleasesPage;
            return (new Release(version, tag, title, notes, published, zipUrl, zipName, size, sha, page), "");
        }
        catch (Exception e)
        {
            Log.Line($"update check failed: {e.Message}");
            return (null, "Could not reach GitHub.");
        }
    }

    static string Folder => AppContext.BaseDirectory;

    /// <summary>The launcher's file name; it was LarpLauncher.exe before ReCity's rename.</summary>
    public const string Exe = "ReCity.exe";

    /// <summary>
    /// Started under its old name (a LarpLauncher.exe that an older updater restarts) with ReCity.exe beside
    /// it: ReCity.exe is started instead. Returns whether this process should end.
    /// </summary>
    public static bool Redirect()
    {
        var self = Path.GetFileName(Environment.ProcessPath ?? "");
        var main = Path.Combine(Folder, Exe);
        if (self.Equals(Exe, StringComparison.OrdinalIgnoreCase) || !File.Exists(main)) return false;
        Process.Start(new ProcessStartInfo(main) { UseShellExecute = true, WorkingDirectory = Folder });
        return true;
    }

    /// <summary>The launcher under its old name, removed once it has ended (ReCity.exe started from it).</summary>
    public static async Task DropOldName()
    {
        var self = Path.GetFileName(Environment.ProcessPath ?? "");
        if (!self.Equals(Exe, StringComparison.OrdinalIgnoreCase)) return;
        foreach (var name in new[] { "LarpLauncher.exe", "LarpLauncher.pdb" })
        {
            var p = Path.Combine(Folder, name);
            for (int i = 0; i < 20 && File.Exists(p); i++)
            {
                try { File.Delete(p); Log.Line($"update: {name} removed (renamed {Exe})"); }
                catch { await Task.Delay(500); }
            }
        }
    }
    static string Staging => Path.Combine(Folder, "update");

    /// <summary>The release's zip downloaded into update\, its SHA-256 checked when the notes give one.</summary>
    public static async Task<string> Download(Release r, IProgress<double> progress, CancellationToken stop)
    {
        Directory.CreateDirectory(Staging);
        var zip = Path.Combine(Staging, r.ZipName);
        using var h = Client();
        using var resp = await h.GetAsync(r.ZipUrl, HttpCompletionOption.ResponseHeadersRead, stop);
        resp.EnsureSuccessStatusCode();
        long total = resp.Content.Headers.ContentLength ?? r.ZipSize;
        using (var src = await resp.Content.ReadAsStreamAsync(stop))
        using (var dst = File.Create(zip))
        {
            var buf = new byte[1 << 16];
            long got = 0;
            int n;
            while ((n = await src.ReadAsync(buf, stop)) > 0)
            {
                await dst.WriteAsync(buf.AsMemory(0, n), stop);
                got += n;
                if (total > 0) progress.Report((double)got / total);
            }
        }
        if (r.Sha256 is not null)
        {
            string hash;
            using (var f = File.OpenRead(zip)) hash = Convert.ToHexString(await SHA256.HashDataAsync(f, stop)).ToLowerInvariant();
            if (hash != r.Sha256)
            {
                File.Delete(zip);
                throw new InvalidDataException("The download does not match the release's SHA-256. Nothing was changed.");
            }
        }
        Log.Line($"update: downloaded {r.Tag} ({new FileInfo(zip).Length} bytes, sha-256 {(r.Sha256 is null ? "not given" : "checked")})");
        return zip;
    }

    /// <summary>Whether a path inside the release (its top folder taken off) is the player's and stays.</summary>
    static bool Kept(string rel)
    {
        var p = rel.Replace('/', '\\');
        var top = p.Split('\\')[0].ToLowerInvariant();
        if (top is "data" or "cache" or "logs" or "screenshots" or "update") return true;
        var name = Path.GetFileName(p).ToLowerInvariant();
        if (name is "launcher.json" or "sessions.json") return true;
        return name.EndsWith(".ini") && File.Exists(Path.Combine(Folder, p));
    }

    /// <summary>
    /// The zip unpacked over the launcher's folder. A file Windows holds (the running launcher, a DLL it
    /// loaded) is renamed to .old first, which Windows allows; the .old files go at the next start.
    /// </summary>
    public static int Install(string zip)
    {
        int written = 0;
        using var a = ZipFile.OpenRead(zip);
        // The release's files sit in one top folder (ReCity\).
        var tops = a.Entries.Select(e => e.FullName.Replace('\\', '/').Split('/')[0]).Distinct().ToList();
        string prefix = tops.Count == 1 && a.Entries.All(e => e.FullName.Replace('\\', '/').Contains('/')) ? tops[0] + "/" : "";
        foreach (var e in a.Entries)
        {
            var name = e.FullName.Replace('\\', '/');
            if (name.EndsWith('/')) continue;
            var rel = name.StartsWith(prefix, StringComparison.Ordinal) ? name[prefix.Length..] : name;
            if (rel.Length == 0 || rel.Contains("..") || Kept(rel)) continue;
            var dest = Path.Combine(Folder, rel.Replace('/', Path.DirectorySeparatorChar));
            Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
            try { e.ExtractToFile(dest, true); }
            catch (IOException)
            {
                var old = dest + ".old";
                if (File.Exists(old)) File.Delete(old);
                File.Move(dest, old);
                e.ExtractToFile(dest, true);
            }
            catch (UnauthorizedAccessException)
            {
                var old = dest + ".old";
                if (File.Exists(old)) File.Delete(old);
                File.Move(dest, old);
                e.ExtractToFile(dest, true);
            }
            written++;
        }
        Log.Line($"update: {written} files written from {Path.GetFileName(zip)}");
        try { File.Delete(zip); } catch { }
        return written;
    }

    /// <summary>The new launcher started, this one to close.</summary>
    public static void Restart()
    {
        var exe = Path.Combine(Folder, Exe);
        Process.Start(new ProcessStartInfo(exe) { UseShellExecute = true, WorkingDirectory = Folder });
    }

    /// <summary>What an update left behind: the .old files and the staging folder.</summary>
    public static void Clean()
    {
        try
        {
            foreach (var f in Directory.EnumerateFiles(Folder, "*.old", SearchOption.TopDirectoryOnly)
                         .Concat(Directory.Exists(Path.Combine(Folder, "larp")) ? Directory.EnumerateFiles(Path.Combine(Folder, "larp"), "*.old", SearchOption.AllDirectories) : Enumerable.Empty<string>()))
                try { File.Delete(f); } catch { }
            if (Directory.Exists(Staging)) Directory.Delete(Staging, true);
        }
        catch { }
    }
}
