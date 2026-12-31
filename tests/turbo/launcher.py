"""测试用：Windows 上真的软件是 .exe，这里用系统自带的 .NET 编译器现场编一个，它转去运行替身。"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

CODE = r'''
using System; using System.Diagnostics; using System.IO; using System.Reflection; using System.Text;
class Launcher {
    static void Add(StringBuilder s, string a) {
        s.Append('"'); int k = 0;
        foreach (char c in a) {
            if (c == '\\') { k++; continue; }
            s.Append('\\', c == '"' ? 2 * k + 1 : k); k = 0; s.Append(c);
        }
        s.Append('\\', 2 * k); s.Append("\" ");
    }
    static int Main(string[] args) {
        string[] w = File.ReadAllLines(Path.ChangeExtension(Assembly.GetExecutingAssembly().Location, ".txt"), Encoding.UTF8);
        StringBuilder s = new StringBuilder();
        for (int i = 1; i < w.Length; i++) Add(s, w[i]);
        foreach (string a in args) Add(s, a);
        ProcessStartInfo q = new ProcessStartInfo(w[0], s.ToString()); q.UseShellExecute = false;
        using (Process p = Process.Start(q)) { p.WaitForExit(); return p.ExitCode; }
    }
}
'''


def build(exe, python, script, mode):
    """在 exe 这个位置放一个启动程序，运行它就是运行 python script mode 参数…"""
    t = Path(tempfile.mkdtemp())
    try:
        (t / "a.cs").write_text(CODE, encoding="utf-8-sig")
        r = subprocess.run([os.path.join(os.environ["WINDIR"], "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe"), "/nologo", "/target:exe", "/out:a.exe", "a.cs"], cwd=t, capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise SystemExit(r.stdout + r.stderr)
        shutil.copy(t / "a.exe", exe)
    finally:
        shutil.rmtree(t, ignore_errors=True)
    Path(exe).with_suffix(".txt").write_text("\n".join([str(python), str(script), mode]), encoding="utf-8")
