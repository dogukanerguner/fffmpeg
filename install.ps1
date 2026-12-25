# FFFmpeg installer for Windows (PowerShell 5.1 or newer).
#
#   irm https://raw.githubusercontent.com/dogukanerguner/fffmpeg/main/install.ps1 | iex
#
# Downloads the prebuilt fffmpeg.exe and fffprobe.exe of a GitHub release, verifies their
# SHA-256 checksum and copies them into a directory of the current user. It needs no
# administrator rights and changes nothing outside the install directory (PATH included:
# it prints the command to add the directory instead).
#
# Environment:
#   FFFMPEG_VERSION      release to install, e.g. v0.1.0 or 0.1.0 (default: the latest release)
#   FFFMPEG_INSTALL_DIR  where the binaries go (default: %LOCALAPPDATA%\Programs\fffmpeg\bin)
#   FFFMPEG_BASE_URL     release base URL (default: https://github.com/dogukanerguner/fffmpeg/releases);
#                        for mirrors and tests. Layout: <base>/latest redirects to <base>/tag/<tag>,
#                        files live at <base>/download/<tag>/<file>.

& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # the progress bar makes Invoke-WebRequest very slow on 5.1
    $repo = 'dogukanerguner/fffmpeg'

    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch { }

    $base = $env:FFFMPEG_BASE_URL
    if (-not $base) { $base = "https://github.com/$repo/releases" }
    $base = $base.TrimEnd('/')

    $dir = $env:FFFMPEG_INSTALL_DIR
    if (-not $dir) { $dir = Join-Path $env:LOCALAPPDATA 'Programs\fffmpeg\bin' }

    # PROCESSOR_ARCHITEW6432 is set when a 32-bit PowerShell runs on a 64-bit system.
    $arch = $env:PROCESSOR_ARCHITEW6432
    if (-not $arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
    switch ($arch) {
        'AMD64' { }
        'ARM64' { Write-Host 'Note: there is no native ARM64 build yet; installing the x64 build, which Windows runs under emulation.' }
        default { throw "No prebuilt binary for CPU architecture '$arch'. Build from source: cargo install --git https://github.com/$repo fffmpeg" }
    }
    $target = 'x86_64-pc-windows-msvc'

    $tag = $env:FFFMPEG_VERSION
    if (-not $tag) {
        $resp = Invoke-WebRequest -Uri "$base/latest" -UseBasicParsing
        # Windows PowerShell 5.1 and PowerShell 7 expose the final URL differently.
        $final = $null
        if ($resp.BaseResponse.PSObject.Properties['ResponseUri']) { $final = $resp.BaseResponse.ResponseUri }
        if (-not $final -and $resp.BaseResponse.PSObject.Properties['RequestMessage']) { $final = $resp.BaseResponse.RequestMessage.RequestUri }
        $final = [string]$final
        if ($final -notmatch '/tag/([^/?#]+)$') {
            throw "No published release found at $base (set FFFMPEG_VERSION to install a specific one)."
        }
        $tag = $Matches[1]
    }
    if (-not $tag.StartsWith('v')) { $tag = "v$tag" }
    if ($tag -notmatch '^[A-Za-z0-9._+-]+$') { throw "Unexpected release name '$tag'." }
    $version = $tag.Substring(1)
    $name = "fffmpeg-$version-$target"
    $asset = "$name.zip"

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("fffmpeg-install-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "Downloading $asset ($tag)"
        $zip = Join-Path $tmp $asset
        $sums = Join-Path $tmp 'SHA256SUMS'
        Invoke-WebRequest -Uri "$base/download/$tag/$asset" -OutFile $zip -UseBasicParsing
        Invoke-WebRequest -Uri "$base/download/$tag/SHA256SUMS" -OutFile $sums -UseBasicParsing

        $want = $null
        foreach ($line in Get-Content -LiteralPath $sums) {
            $parts = $line.Trim() -split '\s+', 2
            if ($parts.Count -eq 2 -and $parts[1].TrimStart('*') -eq $asset) { $want = $parts[0].ToLowerInvariant(); break }
        }
        if (-not $want) { throw "SHA256SUMS has no entry for $asset." }
        $got = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $want) { throw "Checksum mismatch for $asset (expected $want, got $got); nothing was installed." }
        Write-Host "Checksum verified (sha256 $got)"

        $extract = Join-Path $tmp 'x'
        Expand-Archive -LiteralPath $zip -DestinationPath $extract
        $bins = 'fffmpeg.exe', 'fffprobe.exe'
        foreach ($bin in $bins) {
            if (-not (Test-Path -LiteralPath (Join-Path $extract "$name\$bin"))) { throw "The archive does not contain $name\$bin." }
        }

        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        foreach ($bin in $bins) {
            Copy-Item -LiteralPath (Join-Path $extract "$name\$bin") -Destination (Join-Path $dir $bin) -Force
        }
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }

    & (Join-Path $dir 'fffmpeg.exe') -version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Installed to $dir, but fffmpeg.exe does not start on this system; please report it at https://github.com/$repo/issues"
    }
    Write-Host "Installed fffmpeg.exe and fffprobe.exe $version to $dir"

    $onPath = $false
    foreach ($p in ($env:Path -split ';')) {
        if ($p -and ($p.TrimEnd('\') -ieq $dir.TrimEnd('\'))) { $onPath = $true }
    }
    if (-not $onPath) {
        Write-Host ''
        Write-Host "$dir is not on your PATH. To add it for your user account, run:"
        Write-Host "  [Environment]::SetEnvironmentVariable('Path', [Environment]::GetEnvironmentVariable('Path', 'User') + ';$dir', 'User')"
        Write-Host 'and open a new terminal.'
    }
}
