# Export the slides to PDF with PowerPoint (through a temporary folder, as in to_pdf.ps1).
$tmp = Join-Path $env:TEMP "report_pdf"
$null = New-Item -ItemType Directory -Force $tmp
Copy-Item (Join-Path $PSScriptRoot "plant_disease_slides.pptx") "$tmp\slides.pptx" -Force
$running = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject PowerPoint.Application
try {
    $deck = $app.Presentations.Open("$tmp\slides.pptx", -1, 0, 0)
    $deck.SaveAs("$tmp\slides.pdf", 32)
    "$($deck.Slides.Count) slides"
    $deck.Close()
} finally { if (-not $running) { $app.Quit() } }
Copy-Item "$tmp\slides.pdf" (Join-Path $PSScriptRoot "plant_disease_slides.pdf") -Force
