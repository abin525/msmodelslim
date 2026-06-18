$ErrorActionPreference = 'Stop'
$root = 'd:\project\msmodelslim'
$count = 0
$utf8 = [System.Text.UTF8Encoding]::new($false)

function Update-File($file, $transform) {
    $content = [System.IO.File]::ReadAllText($file, $utf8)
    $new = & $transform $content
    if ($new -ne $content) {
        [System.IO.File]::WriteAllText($file, $new, $utf8)
        $script:count++
        Write-Host ("Updated: " + $file)
    }
}

# 1) Rename zh folder
$zhFolder = "$root\docs\zh\development_guide"
if (Test-Path $zhFolder) {
    Rename-Item -Path $zhFolder -NewName 'development_guide'
    Write-Host "Renamed: $zhFolder -> development_guide"
}

# 2) docs/zh/**  - replace ALL development_guide -> development_guide
Get-ChildItem -Path "$root\docs\zh" -Recurse -Include *.md -File | ForEach-Object {
    Update-File $_.FullName { param($c) $c -replace 'development_guide', 'development_guide' }
}

# 3) docs/en/**  - only replace zh/development_guide (others point to en/ which is unchanged)
Get-ChildItem -Path "$root\docs\en" -Recurse -Include *.md -File | ForEach-Object {
    Update-File $_.FullName { param($c) $c -replace 'zh/development_guide', 'zh/development_guide' }
}

# 4) example/**  - only replace docs/zh/development_guide
Get-ChildItem -Path "$root\example" -Recurse -Include *.md -File | ForEach-Object {
    Update-File $_.FullName { param($c) $c -replace 'docs/zh/development_guide', 'docs/zh/development_guide' }
}

# 5) Root files
$rootFiles = @("$root\mkdocs.yml", "$root\README.md", "$root\README_EN.md")
foreach ($f in $rootFiles) {
    if (Test-Path $f) {
        Update-File $f { param($c) $c -replace 'zh/development_guide', 'zh/development_guide' }
    }
}

Write-Host "----DONE---- Files updated: $count"
