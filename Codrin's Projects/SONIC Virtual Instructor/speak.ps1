$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$assembly = [System.Speech.Synthesis.SpeechSynthesizer].Assembly.Location
Add-Type -ReferencedAssemblies $assembly -TypeDefinition @"
using System;
using System.IO;
using System.Text;
using System.Collections.Generic;
using System.Globalization;
using System.Speech.Synthesis;
public static class InstructorVoice {
  public static void Save(string textPath, string wavePath, string timingPath) {
    var text = File.ReadAllText(textPath);
    var rows = new List<string>();
    using (var voice = new SpeechSynthesizer()) {
      voice.Rate = 1;
      voice.SpeakProgress += delegate(object sender, SpeakProgressEventArgs e) {
        lock(rows) { rows.Add(e.AudioPosition.TotalSeconds.ToString("F4", CultureInfo.InvariantCulture)
                               + "\t" + e.Text.Replace("\t", " ").Replace("\n", " ")); }
      };
      voice.SetOutputToWaveFile(wavePath);
      voice.Speak(text);
    }
    File.WriteAllLines(timingPath, rows.ToArray(), new UTF8Encoding(false));
  }
}
"@
[InstructorVoice]::Save($env:INSTRUCTOR_TEXT, $env:INSTRUCTOR_AUDIO, $env:INSTRUCTOR_TIMES)

