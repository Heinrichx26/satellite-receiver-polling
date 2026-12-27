param(
    [string]$Drawio = "$env:LOCALAPPDATA\Programs\draw.io\draw.io.exe",
    [string]$Inkscape = "$env:ProgramFiles\Inkscape\bin\inkscape.com"
)
$ErrorActionPreference = 'Stop'
$Figures = Resolve-Path (Join-Path $PSScriptRoot '..\article\tmc\figures')
Push-Location -LiteralPath $Figures
try {
    foreach ($Name in 'batch', 'schedule') {
        $Export = Start-Process -WindowStyle Hidden -Wait -PassThru -FilePath $Drawio -ArgumentList @(
            '--export', '--theme', 'light', '--format', 'svg', '--border', '3', '--output', "$Name.svg", "$Name.drawio"
        )
        if ($Export.ExitCode -ne 0) { throw "SVG export failed for $Name" }
        & $Inkscape "$Name.svg" --export-type=pdf "--export-filename=$Name.pdf" --export-latex
        if ($LASTEXITCODE -ne 0) { throw "LaTeX export failed for $Name" }
        & $Inkscape "$Name.svg" --export-type=pdf "--export-filename=$($Name)_labeled.pdf"
        if ($LASTEXITCODE -ne 0) { throw "PDF export failed for $Name" }
    }
} finally {
    Pop-Location
}
