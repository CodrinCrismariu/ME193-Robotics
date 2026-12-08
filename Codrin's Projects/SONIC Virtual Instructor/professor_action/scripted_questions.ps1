param([string]$Folder = "data/professor-action/questions", [string]$PromptsFile = "data/professor-action/digital-questions.json")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$directory = [IO.Directory]::CreateDirectory([IO.Path]::GetFullPath($Folder))
$prompts = Get-Content -LiteralPath $PromptsFile -Raw | ConvertFrom-Json
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    foreach ($entry in $prompts.PSObject.Properties) {
        $speaker.SetOutputToWaveFile([IO.Path]::Combine($directory.FullName, $entry.Name + "-source.wav"))
        $speaker.Speak([string]$entry.Value)
        $speaker.SetOutputToNull()
    }
} finally {
    $speaker.Dispose()
}

