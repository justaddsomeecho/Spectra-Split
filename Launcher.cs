using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;
[assembly: System.Reflection.AssemblyTitle("Spectra-Split")]
[assembly: System.Reflection.AssemblyProduct("Spectra-Split")]
class Launcher {
 static void Main(){
  string dir=AppDomain.CurrentDomain.BaseDirectory;
  try {
   var start=new ProcessStartInfo(Path.Combine(dir,@"runtime\pythonw.exe"),"-I -B app.py");
   start.WorkingDirectory=dir;
   start.UseShellExecute=false;
   start.EnvironmentVariables["TCL_LIBRARY"]="runtime/tcl/tcl8.6";
   start.EnvironmentVariables["TK_LIBRARY"]="runtime/tcl/tk8.6";
   var p=Process.Start(start);
   p.WaitForExit();
   if(p.ExitCode!=0) MessageBox.Show("Spectra-Split stopped unexpectedly. Keep the runtime folder alongside Spectra-Split.exe.");
  } catch(Exception e){MessageBox.Show(e.Message);}
 }
}

