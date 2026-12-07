<#
.SYNOPSIS
Faz V9 final hatti (F5r AYAR -> 5-seed rapor egitimi -> F6 TEST / EK -> istege bagli coklu-seed F7).

.DESCRIPTION
Windows 11 / PowerShell 5.1 + yerel RTX 4060 GPU icin tek tikla calistirilabilir, kesintiye dayanikli
(_bitti/ isaretli, KR-043 tek GPU surecli) Faz V9 final calistiricisidir.

NOT: Google Drive (Spike_colab) kontrolunde f5r, seed 0-4 egitimi ve F6 TEST + EK'in Colab'da
onceden tamamlandigi tespit edilmistir. Bu betik:
  - `-Phase status`   : yerel diskte hangi onbellek, checkpoint ve tablolarin hazir oldugunu gosterir.
  - `-Phase all`      : f5r -> train (seed 0-4) -> f6_test -> f6_ext sirasiyla yerelde kosturur.
  - `-Phase f5r`      : yalniz F5r AYAR (Indy v8/v9aug, Loco v8; seed 100-102).
  - `-Phase train`    : yalniz 5-seed rapor egitimi (seed 0-4; 15 ayri GPU sureci).
  - `-Phase f6_test`  : yalniz F6 TEST (seed 0-4; 2 Indy + 2 Loco oturumu).
  - `-Phase f6_ext`   : yalniz F6 EK (seed 0-4; 6 Indy + 2 Loco oturumu).
  - `-Phase f7_multi` : Bolum 2b F7 kapali donguyu kalibreli beyin + q1e-6_damp_pcap ile coklu seed'de kosar.

.EXAMPLE
.\scripts\run_v9_final.ps1 -Phase status
.\scripts\run_v9_final.ps1 -Phase all -DryRun
.\scripts\run_v9_final.ps1 -Phase f6_test
.\scripts\run_v9_final.ps1 -Phase f7_multi -F7Seeds 100,101,102
#>

[CmdletBinding()]
param(
    [ValidateSet("status", "f5r", "train", "f6_test", "f6_ext", "f7_multi", "all")]
    [string]$Phase = "all",

    [string]$BaseDir = "runs\colab_v9",
    [int[]]$F7Seeds = @(100, 101, 102),
    [int]$CpuThreads = 2,
    [switch]$DryRun,
    [switch]$SkipDownload,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Sanal ortam bulunamadi: $PythonExe. Once 'uv sync' ile ortam kurulmali."
}

$BaseFull   = Join-Path $RepoRoot $BaseDir
$RunsV8     = Join-Path $BaseFull "runs_v8"
$RunsV9     = Join-Path $BaseFull "runs_v9"
$OnlineDir  = Join-Path $BaseFull "runs_v9_online"
$BittiDir   = Join-Path $OnlineDir "_bitti"
$GatesDir   = Join-Path $BaseFull "gates"
$RefsDir    = Join-Path $BaseFull "v9_refs"
$TabloDir   = Join-Path $BaseFull "v9_tablolar"
$CacheDir   = Join-Path $RepoRoot "data\primate\cache"
$DataDir    = Join-Path $RepoRoot "data\primate"

foreach ($d in @($BaseFull, $RunsV8, $RunsV9, $OnlineDir, $BittiDir, $GatesDir, $RefsDir, $TabloDir)) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# Omurga plani (KR-058): Indy v8 + v9aug, Loco yalniz v8
$Plan = @(
    @{ Primate = "indy"; Backbone = "v8"    },
    @{ Primate = "indy"; Backbone = "v9aug" },
    @{ Primate = "loco"; Backbone = "v8"    }
)

$TuneSeeds   = @(100, 101, 102)
$ReportSeeds = @(0, 1, 2, 3, 4)

$RequiredCache = @{
    "test" = @("indy_20160622_01", "indy_20160630_01", "indy_20170131_02", "loco_20170214_02", "loco_20170215_02", "loco_20170301_05")
    "ext"  = @("indy_20160627_01", "indy_20160916_01", "indy_20161006_02", "indy_20161027_03", "indy_20161207_02", "indy_20170124_01", "loco_20170228_02", "loco_20170302_02")
    "tune" = @("indy_20160624_03", "indy_20160927_04", "indy_20161011_03", "indy_20161014_04", "indy_20161206_02", "indy_20170127_03", "loco_20170216_02", "loco_20170217_02", "loco_20170227_04")
    "pre"  = @("indy_20160407_02", "indy_20160411_01", "indy_20160411_02", "indy_20160418_01", "indy_20160419_01", "indy_20160420_01", "indy_20160426_01", "loco_20170210_03", "loco_20170213_02")
}

function Get-MissingCache([string]$Group) {
    $missing = @()
    foreach ($sess in $RequiredCache[$Group]) {
        $pt = Join-Path $CacheDir "${sess}_b4_s4_r0.8.pt"
        if (-not (Test-Path $pt)) {
            $missing += $sess
        }
    }
    return $missing
}

function Get-CkptDirs([string]$Primate, [string]$Backbone) {
    $root = if ($Backbone -eq "v8") { $RunsV8 } else { $RunsV9 }
    $dirs = @()
    $flat = Join-Path $root ("{0}_{1}" -f $(if ($Backbone -eq "v8") { "v8" } else { "v9" }), $Primate)
    if (Test-Path $flat) { $dirs += $flat }
    $pat = if ($Backbone -eq "v8") { "*_v2_pretrain_v8_${Primate}_*" } else { "*_v2_pretrain_v9_${Primate}_*" }
    $found = Get-ChildItem -Path $root -Directory -Filter $pat -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    foreach ($f in $found) { $dirs += $f.FullName }
    return $dirs
}

function Has-SeedCkpt([string]$Primate, [string]$Backbone, [int]$Seed) {
    $name = "multiday_${Primate}_seed${Seed}.pt"
    foreach ($d in (Get-CkptDirs $Primate $Backbone)) {
        if (Test-Path (Join-Path $d $name)) { return $true }
    }
    return $false
}

function Show-Status {
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " Faz V9 Yerel Durum Ozeti ($BaseDir)" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    Write-Host "`n[1] Veri Onbellekleri ($CacheDir):" -ForegroundColor Yellow
    foreach ($grp in @("pre", "tune", "test", "ext")) {
        $total = $RequiredCache[$grp].Count
        $miss = Get-MissingCache $grp
        $have = $total - $miss.Count
        $mark = if ($miss.Count -eq 0) { "TAMAM" } else { "EKSIK: $($miss -join ', ')" }
        Write-Host ("  - {0,-5}: {1}/{2}  ({3})" -f $grp, $have, $total, $mark)
    }

    Write-Host "`n[2] Omurga Checkpoint'leri (multiday):" -ForegroundColor Yellow
    foreach ($item in $Plan) {
        $p = $item.Primate; $bb = $item.Backbone
        $tHave = ($TuneSeeds   | Where-Object { Has-SeedCkpt $p $bb $_ }).Count
        $rHave = ($ReportSeeds | Where-Object { Has-SeedCkpt $p $bb $_ }).Count
        Write-Host ("  - {0,-4} / {1,-5}: AYAR (100-102) = {2}/3 | RAPOR (0-4) = {3}/5" -f $p, $bb, $tHave, $rHave)
    }

    Write-Host "`n[3] Hazir Tablolar ve On Kayit:" -ForegroundColor Yellow
    $tables = @(
        @{ Label = "F5r AYAR tablosu";      Path = (Join-Path $TabloDir "f5r_indy-loco\table_v9.md") },
        @{ Label = "F6 TEST tablosu";       Path = (Join-Path $TabloDir "f6_indy-loco_test\table_v9.md") },
        @{ Label = "F6 EK tablosu";         Path = (Join-Path $TabloDir "f6_indy-loco_ext\table_v9.md") },
        @{ Label = "Bolum 2 F7 Indy";       Path = (Join-Path $TabloDir "teshis_bolum2\v8\sim_table_indy.md") },
        @{ Label = "Bolum 2 F7 Loco";       Path = (Join-Path $TabloDir "teshis_bolum2\v8\sim_table_loco.md") },
        @{ Label = "Drive on kayit YAML";   Path = (Join-Path $GatesDir "v2_v9_prereg_drive.yaml") },
        @{ Label = "Yerel on kayit YAML";   Path = (Join-Path $GatesDir "v2_v9_prereg.yaml") }
    )
    foreach ($t in $tables) {
        $st = if (Test-Path $t.Path) { "MEVCUT" } else { "yok" }
        Write-Host ("  - {0,-22}: {1}  ({2})" -f $t.Label, $st, $t.Path)
    }
    Write-Host ""
}

function Invoke-Step {
    param(
        [string]$Key,
        [string[]]$PyArgs,
        [string]$MarkerDir = $BittiDir,
        [hashtable]$ExtraEnv = @{}
    )
    $marker = Join-Path $MarkerDir $Key
    if ((Test-Path $marker) -and (-not $Force)) {
        Write-Host "[atla] $Key (isaret mevcut: $marker)" -ForegroundColor DarkGray
        return (Get-Content $marker -Raw -ErrorAction SilentlyContinue).Trim()
    }

    $cmdPreview = "`"$PythonExe`" " + ($PyArgs -join " ")
    if ($DryRun) {
        Write-Host "[DRY-RUN] $Key" -ForegroundColor Cyan
        Write-Host "          $cmdPreview" -ForegroundColor Gray
        return $null
    }

    $logPath = Join-Path $OnlineDir "$Key.log"
    Write-Host "`n[basla] $Key  (log: $logPath)" -ForegroundColor Green
    $t0 = Get-Date

    $savedEnv = @{}
    foreach ($k in $ExtraEnv.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
        [Environment]::SetEnvironmentVariable($k, [string]$ExtraEnv[$k], "Process")
    }
    try {
        & $PythonExe @PyArgs 2>&1 | Tee-Object -FilePath $logPath
        $rc = $LASTEXITCODE
    } finally {
        foreach ($k in $ExtraEnv.Keys) {
            [Environment]::SetEnvironmentVariable($k, $savedEnv[$k], "Process")
        }
    }

    $elapsedMin = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($rc -ne 0) {
        throw "Adim basarisiz oldu: $Key (exit=$rc, sure=${elapsedMin} dk). Log: $logPath"
    }

    $runDir = ""
    $match = Select-String -Path $logPath -Pattern "koşu klasörü:\s*(.+)$" -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($match) {
        $runDir = $match.Matches[0].Groups[1].Value.Trim()
    }
    Set-Content -Path $marker -Value $runDir -Encoding UTF8
    Write-Host "[bitti] $Key (${elapsedMin} dk) -> $runDir" -ForegroundColor Green
    return $runDir
}

function Ensure-Cache([string]$Group, [string]$DownloadOnlyFlag) {
    $miss = Get-MissingCache $Group
    if ($miss.Count -eq 0) { return }
    Write-Host "[veri] '$Group' grubunda $($miss.Count) oturum onbellegi eksik: $($miss -join ', ')" -ForegroundColor Yellow
    if ($SkipDownload) {
        throw "Eksik onbellekler var ve -SkipDownload verildi. Drive 'cache/' klasorunden $CacheDir icine kopyalayin veya -SkipDownload kaldirin."
    }
    $argsDl = @("scripts/download_primate.py", "--config", "configs/v2_v9.yaml", "--only", $DownloadOnlyFlag)
    if ($DryRun) {
        Write-Host "[DRY-RUN] Veri indirme: `"$PythonExe`" $($argsDl -join ' ')" -ForegroundColor Cyan
        return
    }
    & $PythonExe @argsDl
    if ($LASTEXITCODE -ne 0) {
        throw "Zenodo veri indirme basarisiz oldu (--only $DownloadOnlyFlag)."
    }
}

function Get-LocalOverrides {
    return @(
        "--set",
        "experiment.log_dir=$($OnlineDir -replace '\\','/')",
        "v9.gates_dir=$($GatesDir -replace '\\','/')",
        "v9.refs_dir=$($RefsDir -replace '\\','/')",
        "data.dir=$($DataDir -replace '\\','/')",
        "data.cache_dir=$($CacheDir -replace '\\','/')"
    )
}

function Run-F5r {
    Write-Host "`n=== ASAMA: F5r AYAR (seed 100-102, duzeltilmis main pass) ===" -ForegroundColor Magenta
    Ensure-Cache "pre" "pre"
    Ensure-Cache "tune" "tune"

    $runDirs = @()
    foreach ($item in $Plan) {
        $p = $item.Primate; $bb = $item.Backbone
        $ckDirs = Get-CkptDirs $p $bb
        if ($ckDirs.Count -eq 0 -and -not $DryRun) {
            throw "Checkpoint klasoru bulunamadi: $p / $bb"
        }
        $args = @(
            "experiments/v2_v9.py",
            "--config", "configs/v2_v9.yaml",
            "--phase", "f5",
            "--protocol", "tune",
            "--passes", "main",
            "--primates", $p,
            "--seeds"
        ) + ($TuneSeeds | ForEach-Object { "$_" }) + @(
            "--backbone-tag", $bb,
            "--runs"
        ) + $ckDirs + (Get-LocalOverrides)

        $rd = Invoke-Step -Key "f5r_${p}_${bb}" -PyArgs $args
        if ($rd) { $runDirs += $rd }
    }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Tablo uretimi: scripts/make_tables_v9.py -> $TabloDir\f5r_local" -ForegroundColor Cyan
    } elseif ($runDirs.Count -gt 0) {
        $outTab = Join-Path $TabloDir "f5r_local"
        & $PythonExe "scripts/make_tables_v9.py" --runs @runDirs --config "configs/v2_v9.yaml" --out $outTab --title "Faz V9 F5r (yerel) indy-loco"
        if ($LASTEXITCODE -ne 0) { throw "make_tables_v9.py (f5r) basarisiz." }
    }
}

function Run-Train {
    Write-Host "`n=== ASAMA: 5-Seed Rapor Egitimi (seed 0-4, multiday, KR-043 tek GPU) ===" -ForegroundColor Magenta
    Ensure-Cache "pre" "pre"
    Ensure-Cache "test" "test"

    foreach ($item in $Plan) {
        $p = $item.Primate; $bb = $item.Backbone
        $isV8    = ($bb -eq "v8")
        $cfgFile = if ($isV8) { "configs/v2_pretrain_v8.yaml" } else { "configs/v2_pretrain_v9.yaml" }
        $expName = if ($isV8) { "v2_pretrain_v8" } else { "v2_pretrain_v9" }
        $logRoot = if ($isV8) { $RunsV8 } else { $RunsV9 }
        $mDir    = Join-Path $logRoot "_bitti"
        if (-not (Test-Path $mDir)) { New-Item -ItemType Directory -Path $mDir -Force | Out-Null }

        foreach ($s in $ReportSeeds) {
            if ((Has-SeedCkpt $p $bb $s) -and (-not $Force)) {
                Write-Host "[atla] egitim $bb $p seed $s (checkpoint zaten mevcut)" -ForegroundColor DarkGray
                continue
            }
            $key = if ($isV8) { "${expName}_${p}_s${s}_multiday" } else { "${expName}_${p}_s${s}" }
            $resumeDirs = Get-CkptDirs $p $bb
            $setList = @(
                "experiment.log_dir=$($logRoot -replace '\\','/')",
                "data.dir=$($DataDir -replace '\\','/')",
                "data.cache_dir=$($CacheDir -replace '\\','/')"
            )
            if ($isV8) { $setList += "multiday.finetune=full" }

            $args = @(
                "experiments/v2_pretrain.py",
                "--config", $cfgFile,
                "--primates", $p,
                "--seeds", "$s",
                "--stages", "multiday"
            )
            if ($resumeDirs.Count -gt 0) {
                $args += @("--resume") + $resumeDirs
            }
            $args += @("--set") + $setList

            $null = Invoke-Step -Key $key -PyArgs $args -MarkerDir $mDir
        }
    }
}

function Resolve-PreregConfig {
    $localPre = Join-Path $GatesDir "v2_v9_prereg.yaml"
    $drivePre = Join-Path $GatesDir "v2_v9_prereg_drive.yaml"
    $dstPre   = Join-Path $RepoRoot "configs\v2_v9_prereg.yaml"

    $src = $null
    if ((Test-Path $localPre) -and (Test-Path $drivePre)) {
        # Hangisi daha yeniyse (ornegin yerel f5r az once urettiyse localPre, degilse Drive'daki kesin F5r prereg)
        $src = if ((Get-Item $localPre).LastWriteTime -gt (Get-Item $drivePre).LastWriteTime) { $localPre } else { $drivePre }
    } elseif (Test-Path $drivePre) {
        $src = $drivePre
    } elseif (Test-Path $localPre) {
        $src = $localPre
    }
    if (-not $src) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Uyari: v2_v9_prereg.yaml henuz yok; f5r sonrasi uretilecek." -ForegroundColor Yellow
            return "configs/v2_v9_prereg.yaml"
        }
        throw "On kayit dosyasi bulunamadi ($localPre veya $drivePre). Once -Phase f5r kosun."
    }

    $header = (Get-Content $src -TotalCount 1 -Encoding UTF8)
    Write-Host "[on-kayit] Kaynak: $src" -ForegroundColor Cyan
    Write-Host "           $header" -ForegroundColor Gray
    if (-not $DryRun) {
        Copy-Item -Path $src -Destination $dstPre -Force
    }
    return "configs/v2_v9_prereg.yaml"
}

function Run-F6([string]$Proto) {
    $label = if ($Proto -eq "test") { "F6 TEST (4 Day-k oturumu, seed 0-4)" } else { "F6 EK (8 Day-k oturumu, seed 0-4)" }
    Write-Host "`n=== ASAMA: $label ===" -ForegroundColor Magenta

    if ($Proto -eq "test") {
        Ensure-Cache "test" "test"
    } else {
        Ensure-Cache "test" "test"
        Ensure-Cache "ext"  "ext"
    }

    $preCfg = Resolve-PreregConfig
    $runDirs = @()

    foreach ($item in $Plan) {
        $p = $item.Primate; $bb = $item.Backbone
        $missingSeeds = @($ReportSeeds | Where-Object { -not (Has-SeedCkpt $p $bb $_) })
        if ($missingSeeds.Count -gt 0 -and -not $DryRun) {
            throw "F6 ($Proto) icin $p/$bb rapor checkpoint'leri eksik: seed $($missingSeeds -join ', '). Once -Phase train kosun veya Drive'dan indirin."
        }
        $ckDirs = Get-CkptDirs $p $bb
        $args = @(
            "experiments/v2_v9.py",
            "--config", $preCfg,
            "--phase", "f6",
            "--protocol", $Proto,
            "--primates", $p,
            "--seeds"
        ) + ($ReportSeeds | ForEach-Object { "$_" }) + @(
            "--backbone-tag", $bb,
            "--runs"
        ) + $ckDirs + (Get-LocalOverrides)

        $rd = Invoke-Step -Key "f6_${p}_${bb}_${Proto}" -PyArgs $args
        if ($rd) { $runDirs += $rd }
    }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Tablo uretimi: scripts/make_tables_v9.py -> $TabloDir\f6_local_${Proto}" -ForegroundColor Cyan
    } elseif ($runDirs.Count -gt 0) {
        $outTab = Join-Path $TabloDir "f6_local_${Proto}"
        & $PythonExe "scripts/make_tables_v9.py" --runs @runDirs --config $preCfg --out $outTab --title "Faz V9 F6 (yerel) indy-loco $Proto"
        if ($LASTEXITCODE -ne 0) { throw "make_tables_v9.py (f6 $Proto) basarisiz." }
    }
}

function Run-F7Multi {
    Write-Host "`n=== ASAMA: Bolum 2b Coklu-Seed F7 (kalibreli beyin + q1e-6_damp_pcap) ===" -ForegroundColor Magenta
    $calDir = Join-Path $TabloDir "teshis_bolum2\v8"
    $kfIndy = Join-Path $calDir "kf_best_indy.json"  # q1e-6_damp_pcap (kovaryans sismesini kesen ayar)

    foreach ($p in @("indy", "loco")) {
        $brainJson = Join-Path $calDir "sim_best_brain_${p}.json"
        if ((-not (Test-Path $brainJson)) -and (-not $DryRun)) {
            throw "Kalibreli beyin dosyasi yok: $brainJson"
        }
        $ckDirs = Get-CkptDirs $p "v8"
        $seedTag = ($F7Seeds -join "-")
        $args = @(
            "experiments/v2_v9_sim.py",
            "--config", "configs/v2_v9.yaml",
            "--primates", $p,
            "--seeds"
        ) + ($F7Seeds | ForEach-Object { "$_" }) + @(
            "--backbone-tag", "v8",
            "--runs"
        ) + $ckDirs + @(
            "--brain-calib", $brainJson,
            "--kf-calib", $kfIndy
        ) + (Get-LocalOverrides)

        $envCpu = @{
            "OMP_NUM_THREADS" = "$CpuThreads"
            "MKL_NUM_THREADS" = "$CpuThreads"
        }
        $null = Invoke-Step -Key "f7_multi_${p}_v8_s${seedTag}" -PyArgs $args -ExtraEnv $envCpu
    }
}

# --- Ana Akis ---
Show-Status

switch ($Phase) {
    "status"   { }
    "f5r"      { Run-F5r }
    "train"    { Run-Train }
    "f6_test"  { Run-F6 "test" }
    "f6_ext"   { Run-F6 "ext" }
    "f7_multi" { Run-F7Multi }
    "all" {
        Run-F5r
        Run-Train
        Run-F6 "test"
        Run-F6 "ext"
    }
}

Write-Host "`nTamamlandi (Phase=$Phase, DryRun=$DryRun)." -ForegroundColor Cyan
