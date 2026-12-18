using System;

namespace LarpLauncher;

/// <summary>Dates and durations as the launcher writes them (it is built without culture data).</summary>
public static class L
{
    /// <summary>"2 h 05", "47 min", "&lt; 1 min".</summary>
    public static string Duration(TimeSpan t)
    {
        if (t.TotalMinutes < 1) return "< 1 min";
        if (t.TotalHours < 1) return $"{(int)t.TotalMinutes} min";
        return $"{(int)t.TotalHours} h {t.Minutes:00}";
    }

    static readonly string[] Days = { "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" };
    static readonly string[] Months = { "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec" };

    public static string Day(DateTime d) => Days[(int)d.DayOfWeek];

    /// <summary>"Wed, Dec 17 · 17:42".</summary>
    public static string When(DateTime d) => $"{Day(d)}, {Months[d.Month - 1]} {d.Day} · {d:HH:mm}";

    /// <summary>"Dec 17, 2026".</summary>
    public static string Date(DateTime d) => $"{Months[d.Month - 1]} {d.Day}, {d.Year}";

    /// <summary>"today", "yesterday", "3 days ago", else the date.</summary>
    public static string Ago(DateTime d)
    {
        var days = (DateTime.Now.Date - d.Date).Days;
        return days switch
        {
            0 => "today",
            1 => "yesterday",
            < 7 => $"{days} days ago",
            _ => Date(d),
        };
    }
}
