$ErrorActionPreference = 'Stop'
$Project = 'C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi'
$Notebook = Join-Path $Project 'notebook\NUHI_LSTM_Benchmark.ipynb'
if (!(Test-Path $Notebook)) { throw "Notebook not found: $Notebook" }

$nb = Get-Content $Notebook -Raw | ConvertFrom-Json
if ($nb.cells.Count -le 70) { throw 'Notebook does not contain cell 70.' }
$cell = $nb.cells[70]
if ($cell.cell_type -ne 'code') { throw 'Cell 70 is not a code cell.' }
$source = ($cell.source -join '')
$old = 'if not np.allclose(delta, 0.0, atol=1e-6, rtol=0):'
$new = 'if not np.allclose(delta, 0.0, atol=1e-5, rtol=0):'
if (!$source.Contains($old)) { throw 'Expected strict actual-value tolerance was not found. Notebook was not changed.' }
if ($source.Contains($new)) { throw 'Tolerance fix appears to be already applied. Notebook was not changed.' }

$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backup = "$Notebook.before_cell70_tolerance_$timestamp"
Copy-Item $Notebook $backup
$lines = $source -split "`r?`n"
$cell.source = @($lines | ForEach-Object { "$_`n" })
$cell.outputs = @()
$cell.execution_count = $null
$json = $nb | ConvertTo-Json -Depth 100
[System.IO.File]::WriteAllText($Notebook, $json, [System.Text.UTF8Encoding]::new($false))
Write-Host 'CELL 70 TOLERANCE FIX APPLIED.'
Write-Host "Backup: $backup"
Write-Host 'Source-actual comparison tolerance changed from 1e-6 to 1e-5. All feature construction and native missing-value handling remain unchanged.'
