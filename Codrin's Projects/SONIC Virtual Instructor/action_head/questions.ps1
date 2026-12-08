param([string]$OutputFolder = "runs/action-head/questions")
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$folder=[IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($OutputFolder))
$speaker=New-Object System.Speech.Synthesis.SpeechSynthesizer
$questions=[ordered]@{
  echo="Why does an empty gym sound different from a room full of people?"
  ice="Why does ice float on water? Answer in two sentences."
  sensor="What can a gyroscope measure when a robot turns?"
  quantum="Explain quantum mechanics using an example. Please give me four full sentences."
  circuit="What happens to the current if I double the resistance and keep the voltage constant?"
  command="Bow while explaining feedback control."
  definition="Explain what a bow is."
}
try {
 foreach ($item in $questions.GetEnumerator()) {
    $speaker.SetOutputToWaveFile([IO.Path]::Combine($folder.FullName,$item.Key+'-source.wav'))
    if ($item.Key -eq "definition") {
      $speaker.SelectVoice('Microsoft Zira Desktop')
      $speaker.Rate=-1
    }
    $speaker.Speak($item.Value)
    $speaker.SetOutputToNull()
 }
} finally { $speaker.Dispose() }

