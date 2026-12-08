<#
.SYNOPSIS
    Copy selected recordings from the NAS into the pipeline inbox.

.DESCRIPTION
    The originals are never moved or modified - this only copies. The pipeline
    archives its own copy after conversion, so nothing accumulates in the inbox.

    Where the originals live is personal, so it is not hard-coded. It is taken
    from, in this order: -Source, the MEETINGS_SOURCE environment variable, or
    the first line of _config\nas_source.txt (gitignored).

.EXAMPLE
    .\add-from-nas.ps1
    Opens a picker listing everything not yet processed.

.EXAMPLE
    .\add-from-nas.ps1 -From 2026-08-01 -To 2026-08-31
    Queues every recording from August 2026.

.EXAMPLE
    .\add-from-nas.ps1 -Newest 5
    Queues the five most recent recordings.
#>
[CmdletBinding()]
param(
    [string]$Source,
    [string]$Inbox,
    [datetime]$From,
    [datetime]$To,
    [int]$Newest,
    [switch]$WhatIfOnly
)

# The tree is two levels up from this script (bin\tools), wherever it is checked out.
$Root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not $Inbox) { $Inbox = Join-Path $Root '1_inbox' }

if (-not $Source) { $Source = $env:MEETINGS_SOURCE }
if (-not $Source) {
    $sourceFile = Join-Path $Root '_config\nas_source.txt'
    if (Test-Path $sourceFile) {
        $Source = Get-Content $sourceFile -Encoding UTF8 |
            Where-Object { $_.Trim() -and -not $_.Trim().StartsWith('#') } |
            Select-Object -First 1
        if ($Source) { $Source = $Source.Trim() }
    }
}
if (-not $Source) {
    throw 'No source folder. Pass -Source, set MEETINGS_SOURCE, or put the path on the first line of _config\nas_source.txt.'
}

if (-not (Test-Path $Source)) { throw "Source not reachable: $Source" }
if (-not (Test-Path $Inbox))  { New-Item -ItemType Directory -Path $Inbox -Force | Out-Null }

# Anything already converted, archived, or sitting in the inbox is skipped, so
# re-running this is safe.
$seen = @{}
foreach ($dir in @((Join-Path $Root '2_outbox'), (Join-Path $Root '_archive'), $Inbox)) {
    if (Test-Path $dir) {
        Get-ChildItem $dir -File | ForEach-Object {
            $seen[[IO.Path]::GetFileNameWithoutExtension($_.Name) -replace '-converted$', ''] = $true
        }
    }
}

$files = Get-ChildItem -Path (Join-Path $Source '*') -File -Include *.mkv,*.mp4,*.m4v,*.mov |
    Where-Object { -not $seen.ContainsKey($_.BaseName) }

if ($From) { $files = $files | Where-Object { $_.LastWriteTime -ge $From } }
if ($To)   { $files = $files | Where-Object { $_.LastWriteTime -le $To.AddDays(1) } }

$files = $files | Sort-Object LastWriteTime -Descending
if ($Newest) { $files = $files | Select-Object -First $Newest }

if (-not $files) { Write-Host 'Nothing new to queue.' -ForegroundColor Yellow; return }

# With no filter given, let the user pick interactively.
if (-not $From -and -not $To -and -not $Newest) {
    $view = $files | Select-Object Name,
        @{n = 'SizeMB'; e = { [math]::Round($_.Length / 1MB, 0) } }, LastWriteTime
    try {
        $picked = $view | Out-GridView -Title 'Select recordings to queue (Ctrl+click for several)' -PassThru
        if (-not $picked) { Write-Host 'Nothing selected.' -ForegroundColor Yellow; return }
        $names = $picked.Name
        $files = $files | Where-Object { $names -contains $_.Name }
    } catch {
        Write-Host "Out-GridView unavailable; use -From/-To/-Newest instead. Candidates:" -ForegroundColor Yellow
        $view | Format-Table -AutoSize
        return
    }
}

$totalGB = [math]::Round((($files | Measure-Object Length -Sum).Sum) / 1GB, 1)
Write-Host "Queueing $($files.Count) file(s), $totalGB GB -> $Inbox" -ForegroundColor Cyan

$drive = (Get-Item $Inbox).PSDrive
$free = $drive.Free / 1GB
if ($free -lt ($totalGB * 1.2)) { throw "Not enough space on $($drive.Name): ($([math]::Round($free,1)) GB free)" }

$i = 0
foreach ($f in $files) {
    $i++
    Write-Progress -Activity 'Copying' -Status $f.Name -PercentComplete (100 * $i / $files.Count)
    if ($WhatIfOnly) { Write-Host "  would copy $($f.Name)"; continue }
    Copy-Item $f.FullName -Destination (Join-Path $Inbox $f.Name)
    Write-Host "  $($f.Name)" -ForegroundColor DarkGray
}
Write-Progress -Activity 'Copying' -Completed

if (-not $WhatIfOnly) {
    Write-Host "`nDone. Process with:" -ForegroundColor Green
    $wslRoot = '/mnt/' + $Root.Substring(0, 1).ToLower() + ($Root.Substring(2) -replace '\\', '/')
    Write-Host "  wsl -d Ubuntu -- $wslRoot/bin/run.sh" -ForegroundColor White
}
