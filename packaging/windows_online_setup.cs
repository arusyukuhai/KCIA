// Windows online bootstrapper. Payload URLs, sizes and SHA-256 are compiled in.
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Security.Cryptography;
using System.Threading;
using System.Windows.Forms;

internal sealed class Payload {
    internal readonly string Name, Url, Hash;
    internal readonly long Size;
    internal Payload(string name, string url, long size, string hash) {
        Name=name; Url=url; Size=size; Hash=hash;
    }
}
internal sealed class SetupForm : Form {
    private readonly Label status = new Label();
    private readonly ProgressBar bar = new ProgressBar();
    private readonly Button cancel = new Button();
    private volatile bool cancelled, installing;
    private bool finished;
    private HttpWebRequest active;
    private readonly object gate = new object();
    private long total, completed;
    internal SetupForm() {
        Text="KCIA Online Setup"; ClientSize=new Size(460,142);
        FormBorderStyle=FormBorderStyle.FixedDialog; MaximizeBox=false; MinimizeBox=false;
        StartPosition=FormStartPosition.CenterScreen;
        status.SetBounds(18,15,424,42); status.Text="Preparing KCIA…";
        bar.SetBounds(18,60,424,20); bar.Maximum=1000;
        cancel.SetBounds(342,96,100,30); cancel.Text="Cancel";
        Controls.AddRange(new Control[]{status,bar,cancel});
        cancel.Click += delegate { RequestCancel(); };
        FormClosing += delegate(object sender, FormClosingEventArgs e) {
            if(!finished) { e.Cancel=true; RequestCancel(); }
        };
        Shown += delegate {
            Thread worker=new Thread(Work); worker.IsBackground=true; worker.Start();
        };
    }
    private void RequestCancel() {
        if(installing || finished) return;
        cancelled=true; cancel.Enabled=false; status.Text="Cancelling…";
        lock(gate) { if(active!=null) active.Abort(); }
    }
    private void CheckCancel() { if(cancelled) throw new OperationCanceledException(); }
    private void Report(string message, long current) {
        int progress=(int)Math.Max(0,Math.Min(1000,(completed+current)*1000L/Math.Max(1,total)));
        BeginInvoke((MethodInvoker)delegate {
            if(cancelled) return;
            status.Text=message;
            bar.Value=progress;
        });
    }
    private static Uri Trusted(Uri u) {
        string h=u.Host.ToLowerInvariant();
        if(u.Scheme!=Uri.UriSchemeHttps || !u.IsDefaultPort || u.UserInfo.Length!=0 ||
            !(h=="github.com" || h=="release-assets.githubusercontent.com" || h=="objects.githubusercontent.com" || h=="github-releases.githubusercontent.com"))
            throw new InvalidDataException("Unexpected download server: "+h);
        return u;
    }
    private HttpWebResponse Open(string url,long offset) {
        Uri uri=Trusted(new Uri(url));
        for(int redirect=0;redirect<8;redirect++) {
            CheckCancel();
            HttpWebRequest request=(HttpWebRequest)WebRequest.Create(uri);
            request.AllowAutoRedirect=false; request.Timeout=30000; request.ReadWriteTimeout=30000;
            request.UserAgent="KCIA-Online-Setup/1"; request.AutomaticDecompression=DecompressionMethods.None;
            if(offset>0) request.AddRange(offset);
            lock(gate) { CheckCancel(); active=request; }
            HttpWebResponse response=(HttpWebResponse)request.GetResponse();
            int code=(int)response.StatusCode;
            if(code==301 || code==302 || code==303 || code==307 || code==308) {
                string location=response.Headers["Location"]; response.Close();
                if(String.IsNullOrEmpty(location)) throw new InvalidDataException("Missing redirect URL");
                uri=Trusted(new Uri(uri,location)); continue;
            }
            return response;
        }
        throw new InvalidDataException("Too many redirects");
    }
    private void Download(Payload item,string file) {
        for(int attempt=0;attempt<4;attempt++) {
            CheckCancel();
            try {
                long offset=File.Exists(file)?new FileInfo(file).Length:0;
                if(offset>item.Size) { File.Delete(file); offset=0; }
                if(offset<item.Size) {
                    using(HttpWebResponse response=Open(item.Url,offset)) {
                        if(response.StatusCode==HttpStatusCode.OK) offset=0;
                        else if(response.StatusCode==HttpStatusCode.PartialContent && offset>0) {
                            string wanted="bytes "+offset+"-"+(item.Size-1)+"/"+item.Size;
                            if(response.Headers["Content-Range"]!=wanted) throw new InvalidDataException("Invalid partial download range");
                        } else throw new InvalidDataException("Unexpected download response");
                        if(response.ContentLength>=0 && response.ContentLength!=item.Size-offset) throw new InvalidDataException("Unexpected download size");
                        using(Stream input=response.GetResponseStream())
                        using(FileStream output=new FileStream(file,offset==0?FileMode.Create:FileMode.Append,FileAccess.Write,FileShare.None)) {
                            byte[] buffer=new byte[256*1024]; int count; long last=0;
                            while((count=input.Read(buffer,0,buffer.Length))>0) {
                                CheckCancel(); offset+=count;
                                if(offset>item.Size) throw new InvalidDataException("Payload exceeds expected size");
                                output.Write(buffer,0,count);
                                if(offset-last>=1024*1024) { Report("Downloading KCIA… "+((completed+offset)/1048576)+" / "+(total/1048576)+" MiB",offset); last=offset; }
                            }
                            output.Flush(true);
                        }
                    }
                }
                if(new FileInfo(file).Length!=item.Size) throw new IOException("Incomplete download");
                Report("Verifying "+item.Name+"…",item.Size);
                string actual;
                using(var sha=SHA256.Create()) using(var input=File.OpenRead(file)) actual=BitConverter.ToString(sha.ComputeHash(input)).Replace("-","").ToLowerInvariant();
                if(actual!=item.Hash) { File.Delete(file); throw new InvalidDataException("SHA-256 mismatch: "+item.Name); }
                CheckCancel(); return;
            } catch(Exception e) {
                CheckCancel();
                if(attempt==3 || !(e is IOException || e is WebException)) throw;
                Report("Connection interrupted. Retrying…",0); Thread.Sleep(1000*(attempt+1));
            } finally { lock(gate) { active=null; } }
        }
    }
    private void Work() {
        string dir=Path.Combine(Path.GetTempPath(),"KCIA-setup-"+Guid.NewGuid().ToString("N"));
        string message=null; bool success=false;
        try {
            ServicePointManager.SecurityProtocol=SecurityProtocolType.Tls12;
            foreach(Payload p in PayloadManifest.Files) total+=p.Size;
            Directory.CreateDirectory(dir);
            DriveInfo drive=new DriveInfo(Path.GetPathRoot(dir));
            if(drive.AvailableFreeSpace<total+128L*1024*1024) throw new IOException("Not enough space for the temporary download. Free disk space and retry.");
            foreach(Payload p in PayloadManifest.Files) {
                Download(p,Path.Combine(dir,p.Name)); completed+=p.Size;
            }
            // Serialize transition with UI cancellation: cancel remains effective until this point.
            Invoke((MethodInvoker)delegate { CheckCancel(); installing=true; cancel.Enabled=false; status.Text="Opening the verified KCIA installer…"; bar.Value=1000; });
            var info=new ProcessStartInfo(Path.Combine(dir,PayloadManifest.Installer));
            info.WorkingDirectory=dir; info.UseShellExecute=false;
            using(Process process=Process.Start(info)) { process.WaitForExit(); if(process.ExitCode!=0) throw new IOException("KCIA installer exited with code "+process.ExitCode); }
            success=true;
        } catch(OperationCanceledException) { message="Download cancelled."; }
        catch(Exception e) { message=cancelled?"Download cancelled.":"KCIA installation could not finish.\n\n"+e.Message; }
        finally {
            try { if(Directory.Exists(dir)) Directory.Delete(dir,true); } catch(IOException) {} catch(UnauthorizedAccessException) {}
            BeginInvoke((MethodInvoker)delegate {
                finished=true;
                if(!success && !cancelled) MessageBox.Show(this,message,"KCIA Setup",MessageBoxButtons.OK,MessageBoxIcon.Error);
                Environment.ExitCode=success?0:1; Close();
            });
        }
    }
}
internal static class Program {
    [STAThread] private static void Main(string[] args) {
        if(args.Length==1 && args[0]=="--self-test") {
            var names=new System.Collections.Generic.HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach(Payload p in PayloadManifest.Files) {
                if(Path.GetFileName(p.Name)!=p.Name || !names.Add(p.Name) || p.Size<=0 || p.Size>=2147483648L || !System.Text.RegularExpressions.Regex.IsMatch(p.Hash,"^[0-9a-f]{64}$") || !p.Url.StartsWith("https://github.com/arusyukuhai/KCIA/releases/download/",StringComparison.Ordinal)) { Environment.ExitCode=2; return; }
            }
            Environment.ExitCode=names.Contains(PayloadManifest.Installer) && names.Count>=2?0:2; return;
        }
        if(args.Length!=0) { Environment.ExitCode=2; return; }
        Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new SetupForm());
    }
}
