$ErrorActionPreference = 'Stop'

# 所有项目路径均以脚本所在目录为基准；编译工具从 PATH 查找。
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$CMake = (Get-Command cmake -ErrorAction Stop).Source
$Ninja = (Get-Command ninja -ErrorAction Stop).Source
$Compiler = (Get-Command g++ -ErrorAction Stop).Source
$Objdump = (Get-Command objdump -ErrorAction Stop).Source
$ToolBin = Split-Path -Parent $Compiler

Push-Location $Root
try {
    $Build = 'build-mingw'
    $Stage = 'staging'
    & $CMake -S . -B $Build -G Ninja `
        "-DCMAKE_MAKE_PROGRAM=$Ninja" `
        "-DCMAKE_CXX_COMPILER=$Compiler" `
        '-DCMAKE_BUILD_TYPE=Release' `
        '-DBUILD_TESTING=ON'
    if ($LASTEXITCODE) { throw "CMake configure failed: $LASTEXITCODE" }

    & $CMake --build $Build --parallel
    if ($LASTEXITCODE) { throw "CMake build failed: $LASTEXITCODE" }

    & $CMake --install $Build --prefix $Stage
    if ($LASTEXITCODE) { throw "CMake install failed: $LASTEXITCODE" }

    # 递归读取 PE 导入表，只把工具链目录中实际依赖的运行库复制到 staging。
    # 使用普通数组，兼容 Windows PowerShell 5.1 的集合展开行为。
    $Pending = @(
        Get-ChildItem -LiteralPath $Stage -File |
            Where-Object { $_.Extension -in '.dll', '.exe' } |
            ForEach-Object { Join-Path $Stage $_.Name }
    )
    $Seen = @{}
    while ($Pending.Count -gt 0) {
        $Binary = $Pending[0]
        $Pending = @($Pending | Select-Object -Skip 1)
        $Imports = & $Objdump -p $Binary
        if ($LASTEXITCODE) { throw "objdump failed: $Binary" }
        $Imports | Select-String '^\s*DLL Name:\s*(.+)$' | ForEach-Object {
            $Name = $_.Matches[0].Groups[1].Value.Trim()
            if (!$Seen.ContainsKey($Name)) {
                $Seen[$Name] = $true
                $Source = Join-Path $ToolBin $Name
                if (Test-Path -LiteralPath $Source) {
                    $Target = Join-Path $Stage $Name
                    Copy-Item -LiteralPath $Source -Destination $Target -Force
                    $Pending += $Target
                }
            }
        }
    }
    Write-Host 'Build complete: staging'
} finally {
    Pop-Location
}
