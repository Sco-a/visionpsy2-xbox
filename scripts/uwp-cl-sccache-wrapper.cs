// SPDX-License-Identifier: MIT
//
// MSBuild CL wrapper for the UWP CI sccache lane.
//
// sccache 0.22 rejects every compile command that carries /FU (msvc.rs maps it
// to TooHardPath), and the UWP project system adds
// /FU"$(VCToolsInstallDir)lib\x86\store\references\platform.winmd" to every
// cl.exe invocation even with CompileAsWinRT=false. That made 100% of the
// compilations non-cacheable. The UWP projects are pure C++/WinRT (no /ZW, no
// #using), so the forced metadata reference has no effect on the objects; this
// wrapper drops /FU and its path before handing the command line to sccache.
//
// Invocation: XLLAMA_REAL_CL=<cl.exe> SCCACHE_PATH=<sccache[.exe]> cl-sccache.exe <cl args>
// The batch entry point (cl.bat) forwards %* so MSBuild's original quoting is
// preserved, and this wrapper re-quotes for CreateProcess.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class SccacheClWrapper
{
    private static string Quote(string arg)
    {
        if (arg.Length == 0)
        {
            return "\"\"";
        }
        if (arg.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) < 0)
        {
            return arg;
        }
        var sb = new StringBuilder("\"");
        int backslashes = 0;
        foreach (char c in arg)
        {
            if (c == '\\')
            {
                backslashes++;
            }
            else if (c == '"')
            {
                sb.Append('\\', backslashes * 2 + 1);
                sb.Append('"');
                backslashes = 0;
            }
            else
            {
                if (backslashes > 0)
                {
                    sb.Append('\\', backslashes);
                    backslashes = 0;
                }
                sb.Append(c);
            }
        }
        sb.Append('\\', backslashes * 2);
        sb.Append('"');
        return sb.ToString();
    }

    // sccache prepends CL and appends _CL_ environment options to the command
    // line; MSBuild/VS may put /FU there too. Strip it from those values before
    // sccache parses them (the wrapper never needs C++/CX metadata).
    private static string StripFuFromEnv(string raw)
    {
        if (raw == null ||
            raw.IndexOf("/FU", StringComparison.OrdinalIgnoreCase) < 0 &&
            raw.IndexOf("-FU", StringComparison.OrdinalIgnoreCase) < 0)
        {
            return raw;
        }
        var tokens = new List<string>();
        var cur = new StringBuilder();
        bool inQuotes = false;
        for (int i = 0; i < raw.Length; i++)
        {
            char c = raw[i];
            if (c == '"')
            {
                inQuotes = !inQuotes;
                continue;
            }
            if (!inQuotes && (c == ' ' || c == '\t' || c == '\r' || c == '\n'))
            {
                if (cur.Length > 0)
                {
                    tokens.Add(cur.ToString());
                    cur.Length = 0;
                }
                continue;
            }
            cur.Append(c);
        }
        if (cur.Length > 0)
        {
            tokens.Add(cur.ToString());
        }
        var kept = new List<string>();
        for (int i = 0; i < tokens.Count; i++)
        {
            string token = tokens[i];
            if (string.Equals(token, "/FU", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(token, "-FU", StringComparison.OrdinalIgnoreCase))
            {
                i++;
                continue;
            }
            if (token.Length > 3 &&
                (token.StartsWith("/FU", StringComparison.OrdinalIgnoreCase) ||
                 token.StartsWith("-FU", StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }
            kept.Add(token);
        }
        var sb = new StringBuilder();
        foreach (string token in kept)
        {
            if (sb.Length > 0)
            {
                sb.Append(' ');
            }
            sb.Append(Quote(token));
        }
        return sb.ToString();
    }

    // MSBuild passes the CL arguments in an @response file. sccache expands it
    // itself, so any /FU inside it must be removed before sccache parses it.
    // Keep the original quoting for every other token and drop only FU tokens.
    private static string StripFuFromResponse(string text, out bool removed)
    {
        removed = false;
        var output = new StringBuilder(text.Length);
        int i = 0;
        bool skipNext = false;
        while (i < text.Length)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c))
            {
                output.Append(c);
                ++i;
                continue;
            }
            int start = i;
            bool inQuotes = false;
            var content = new StringBuilder();
            while (i < text.Length)
            {
                char ch = text[i];
                if (ch == '"')
                {
                    inQuotes = !inQuotes;
                    ++i;
                    continue;
                }
                if (!inQuotes && char.IsWhiteSpace(ch))
                {
                    break;
                }
                content.Append(ch);
                ++i;
            }
            int end = i;
            string token = content.ToString();
            bool exact = string.Equals(token, "/FU", StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(token, "-FU", StringComparison.OrdinalIgnoreCase);
            bool attached = token.Length > 3 &&
                            (token.StartsWith("/FU", StringComparison.OrdinalIgnoreCase) ||
                             token.StartsWith("-FU", StringComparison.OrdinalIgnoreCase));
            if (skipNext)
            {
                skipNext = false;
                removed = true;
            }
            else if (exact)
            {
                skipNext = true;
                removed = true;
            }
            else if (attached)
            {
                removed = true;
            }
            else
            {
                output.Append(text, start, end - start);
            }
        }
        return output.ToString();
    }

    private static int Main(string[] args)
    {
        string sccache = Environment.GetEnvironmentVariable("SCCACHE_PATH");
        if (string.IsNullOrEmpty(sccache))
        {
            sccache = "sccache.exe";
        }
        if (!File.Exists(sccache) && File.Exists(sccache + ".exe"))
        {
            sccache += ".exe";
        }
        string realCl = Environment.GetEnvironmentVariable("XLLAMA_REAL_CL");
        if (string.IsNullOrEmpty(realCl))
        {
            Console.Error.WriteLine("uwp-cl-sccache-wrapper: XLLAMA_REAL_CL is not set");
            return 1;
        }

        var forwarded = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (string.Equals(arg, "/FU", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(arg, "-FU", StringComparison.OrdinalIgnoreCase))
            {
                i++;
                continue;
            }
            if (arg.Length > 3 &&
                (arg.StartsWith("/FU", StringComparison.OrdinalIgnoreCase) ||
                 arg.StartsWith("-FU", StringComparison.OrdinalIgnoreCase)))
            {
                continue;
            }
            forwarded.Add(arg);
        }

        var tempFiles = new List<string>();
        try
        {
            for (int i = 0; i < forwarded.Count; i++)
            {
                string arg = forwarded[i];
                if (arg.Length < 2 || arg[0] != '@')
                {
                    continue;
                }
                string rsp = arg.Substring(1);
                if (rsp.Length >= 2 && rsp[0] == '"' && rsp[rsp.Length - 1] == '"')
                {
                    rsp = rsp.Substring(1, rsp.Length - 2);
                }
                if (!File.Exists(rsp))
                {
                    continue;
                }
                bool removed = false;
                string stripped = StripFuFromResponse(File.ReadAllText(rsp), out removed);
                if (removed)
                {
                    string tmp = Path.Combine(Path.GetTempPath(),
                                              "xllama-rsp-" + Guid.NewGuid().ToString("N") + ".rsp");
                    File.WriteAllText(tmp, stripped, new UTF8Encoding(false));
                    tempFiles.Add(tmp);
                    forwarded[i] = "@" + tmp;
                }
            }
            var cmd = new StringBuilder(Quote(realCl));
            foreach (string arg in forwarded)
            {
                cmd.Append(' ').Append(Quote(arg));
            }
            string debugPath = Environment.GetEnvironmentVariable("XLLAMA_CL_WRAPPER_DEBUG");
            if (!string.IsNullOrEmpty(debugPath) && !File.Exists(debugPath))
            {
                var dbg = new StringBuilder();
                dbg.AppendLine("raw=" + Environment.CommandLine);
                dbg.AppendLine("CL=" + Environment.GetEnvironmentVariable("CL"));
                dbg.AppendLine("_CL_=" + Environment.GetEnvironmentVariable("_CL_"));
                dbg.AppendLine("args=" + args.Length + " " + string.Join(" || ", args));
                dbg.AppendLine("forwarded=" + forwarded.Count + " " + string.Join(" || ", forwarded.ToArray()));
                dbg.AppendLine("cmd=" + cmd.ToString());
                File.WriteAllText(debugPath, dbg.ToString());
            }
            var psi = new ProcessStartInfo
            {
                FileName = sccache,
                Arguments = cmd.ToString(),
                UseShellExecute = false,
                WorkingDirectory = Environment.CurrentDirectory,
            };
            string clEnv = psi.EnvironmentVariables["CL"];
            if (clEnv != null)
            {
                psi.EnvironmentVariables["CL"] = StripFuFromEnv(clEnv);
            }
            string clEnv2 = psi.EnvironmentVariables["_CL_"];
            if (clEnv2 != null)
            {
                psi.EnvironmentVariables["_CL_"] = StripFuFromEnv(clEnv2);
            }
            using (Process child = Process.Start(psi))
            {
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        finally
        {
            foreach (string tmp in tempFiles)
            {
                try
                {
                    File.Delete(tmp);
                }
                catch (IOException)
                {
                }
                catch (UnauthorizedAccessException)
                {
                }
            }
        }
    }
}
