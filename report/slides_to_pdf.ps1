# Export a slide deck to PDF with PowerPoint:  .\report\slides_to_pdf.ps1 -Name plant_disease_slides
# (through a temporary folder, as in to_pdf.ps1).
param([Parameter(Mandatory)][string]$Name)
$tmp = Join-Path $env:TEMP "report_pdf"
$null = New-Item -ItemType Directory -Force $tmp
Copy-Item (Join-Path $PSScriptRoot "$Name.pptx") "$tmp\$Name.pptx" -Force
$running = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject PowerPoint.Application
try {
    $deck = $app.Presentations.Open("$tmp\$Name.pptx", -1, 0, 0)
    $deck.SaveAs("$tmp\$Name.pdf", 32)
    "$($deck.Slides.Count) slides"
    $deck.Close()
} finally { if (-not $running) { $app.Quit() } }
Copy-Item "$tmp\$Name.pdf" (Join-Path $PSScriptRoot "$Name.pdf") -Force
