# Install the `atune` command-line tool on Windows from a GitHub release.
#
#   irm https://github.com/AndrejOrsula/atune/releases/latest/download/install.ps1 | iex
#
# The script downloads the prebuilt archive, checks its SHA-256 digest, copies
# `atune.exe` into the install directory and adds that directory to the user
# PATH. It runs in Windows PowerShell 5.1 and PowerShell 7.
#
# Environment:
#   ATUNE_VERSION      release to install, such as 0.2.0 (default: the latest)
#   ATUNE_INSTALL_DIR  directory for atune.exe (default: ~\.local\bin)

& {
    $ErrorActionPreference = 'Stop'
    # The progress bar slows Invoke-WebRequest down considerably in PowerShell 5.1.
    $ProgressPreference = 'SilentlyContinue'
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $releases = 'https://github.com/AndrejOrsula/atune/releases'
    if ($env:PROCESSOR_ARCHITECTURE -eq 'x86' -and -not $env:PROCESSOR_ARCHITEW6432) {
        throw 'atune-install: atune needs 64-bit Windows'
    }
    # Windows on Arm runs the x86_64 build through emulation.
    $name = 'atune-x86_64-pc-windows-msvc'
    if ($env:ATUNE_VERSION) {
        $base = "$releases/download/v$($env:ATUNE_VERSION.TrimStart('v'))"
    } else {
        $base = "$releases/latest/download"
    }
    if ($env:ATUNE_INSTALL_DIR) {
        $dir = $env:ATUNE_INSTALL_DIR
    } else {
        $dir = Join-Path $HOME '.local\bin'
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "atune-install: downloading $base/$name.zip"
        foreach ($file in "$name.zip", "$name.zip.sha256") {
            try {
                Invoke-WebRequest "$base/$file" -OutFile (Join-Path $tmp $file) -UseBasicParsing
            } catch {
                throw "atune-install: download failed; check ATUNE_VERSION and $releases"
            }
        }
        $digest = Get-Content (Join-Path $tmp "$name.zip.sha256") -Raw
        $expected = ($digest.Trim() -split '\s+')[0].ToLowerInvariant()
        $actual = (Get-FileHash (Join-Path $tmp "$name.zip") -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($expected -ne $actual) {
            throw "atune-install: checksum mismatch for $name.zip"
        }

        Expand-Archive (Join-Path $tmp "$name.zip") -DestinationPath $tmp
        $exe = Join-Path (Join-Path $tmp $name) 'atune.exe'
        if (-not (Test-Path $exe -PathType Leaf)) {
            throw "atune-install: the archive does not contain $name\atune.exe"
        }
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        $target = Join-Path $dir 'atune.exe'
        Copy-Item $exe $target -Force
        Write-Host "atune-install: installed $(& $target --version) to $target"

        $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
        $entries = @("$userPath" -split ';' | Where-Object { $_ })
        if ($entries -notcontains $dir) {
            [Environment]::SetEnvironmentVariable('Path', (@($dir) + $entries) -join ';', 'User')
            $env:Path = "$dir;$env:Path"
            Write-Host "atune-install: added $dir to your user PATH; new terminals will find atune"
        }
    } finally {
        Remove-Item -Recurse -Force $tmp
    }
}
