# Export report .docx files to PDF with Word:  .\report\to_pdf.ps1 -Names 01_x,02_y
# The export runs in a temporary folder: Word hung when exporting inside the project folder.
param([Parameter(Mandatory)][string[]]$Names)
$tmp = Join-Path $env:TEMP "report_pdf"
$null = New-Item -ItemType Directory -Force $tmp
$word = New-Object -ComObject Word.Application
$word.DisplayAlerts = 0
try {
    foreach ($n in $Names) {
        Copy-Item (Join-Path $PSScriptRoot "$n.docx") "$tmp\$n.docx" -Force
        $doc = $word.Documents.Open("$tmp\$n.docx", $false, $true)
        $doc.ExportAsFixedFormat("$tmp\$n.pdf", 17)
        "$n : $($doc.ComputeStatistics(2)) pages"
        $doc.Close($false)
        Copy-Item "$tmp\$n.pdf" (Join-Path $PSScriptRoot "$n.pdf") -Force
    }
} finally { $word.Quit() }
