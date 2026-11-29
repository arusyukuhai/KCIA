using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
static class Launcher {
    [STAThread] static void Main() {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            var start = new ProcessStartInfo(Path.Combine(root,"runtime","python.exe"), "\""+Path.Combine(root,"app","kcia.py")+"\"");
            start.UseShellExecute=false; start.CreateNoWindow=true;
            start.WorkingDirectory=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            start.EnvironmentVariables.Remove("PYTHONHOME");start.EnvironmentVariables.Remove("PYTHONPATH");
            start.EnvironmentVariables["PYTHONNOUSERSITE"]="1";start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
            string channel=Path.Combine(root,"app","update-channel.json");
            if(File.Exists(channel)) start.EnvironmentVariables["KCIA_UPDATE_CONFIG"]=channel;
            using (var p=Process.Start(start)) { p.WaitForExit(); if(p.ExitCode!=0) MessageBox.Show("KCIA exited with code "+p.ExitCode,"KCIA"); }
        } catch(Exception e) { MessageBox.Show(e.Message,"KCIA startup error"); }
    }
}
