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

        var cmd = new StringBuilder(Quote(realCl));
        foreach (string arg in forwarded)
        {
            cmd.Append(' ').Append(Quote(arg));
        }

        var psi = new ProcessStartInfo
        {
            FileName = sccache,
            Arguments = cmd.ToString(),
            UseShellExecute = false,
            WorkingDirectory = Environment.CurrentDirectory,
        };
        using (Process child = Process.Start(psi))
        {
            child.WaitForExit();
            return child.ExitCode;
        }
    }
}
