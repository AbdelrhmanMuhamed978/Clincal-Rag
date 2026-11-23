# Back up the clinical RAG MongoDB database and uploaded PDFs.
# Usage:  .\scripts\backup.ps1
#         .\scripts\backup.ps1 -OutDir D:\backups -KeepDays 30
param(
    [string]$OutDir = (Join-Path $PSScriptRoot "..\data\backups"),
    [string]$MongoContainer = "clinical-rag-mongo-1",
    [string]$ApiContainer = "clinical-rag-api-1",
    [string]$Db = "clinical_rag",
    [string]$Username = "root",
    [string]$Password = "",
    [int]$KeepDays = 14
)

$ErrorActionPreference = "Stop"

if (-not $Password) {
    $envFile = Join-Path $PSScriptRoot "..\.env"
    if (Test-Path $envFile) {
        $match = Select-String -Path $envFile -Pattern '^MONGO_ROOT_PASSWORD=(.*)$' | Select-Object -First 1
        if ($match) { $Password = $match.Matches[0].Groups[1].Value.Trim() }
    }
}
if (-not $Password) { $Password = "change-me" }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$target = Join-Path $OutDir "clinical-rag-$stamp"
New-Item -ItemType Directory -Path $target -Force | Out-Null
$targetFull = (Resolve-Path $target).Path
$archiveName = "mongo-$stamp.gz"
$containerArchive = "/tmp/$archiveName"

Write-Host "Backing up MongoDB database '$Db'..."
docker exec $MongoContainer mongodump `
    --username $Username `
    --password $Password `
    --authenticationDatabase admin `
    --db $Db `
    --gzip `
    --archive=$containerArchive
if ($LASTEXITCODE -ne 0) { throw "mongodump failed with exit code $LASTEXITCODE" }
docker cp "${MongoContainer}:$containerArchive" (Join-Path $target $archiveName)
if ($LASTEXITCODE -ne 0) { throw "docker cp of the Mongo archive failed" }
docker exec $MongoContainer rm -f $containerArchive | Out-Null

Write-Host "Backing up uploaded PDFs..."
$uploadsTarget = Join-Path $target "uploads"
docker cp "${ApiContainer}:/data/uploads" $uploadsTarget
if ($LASTEXITCODE -ne 0) { Write-Warning "Uploads were not copied (container path may be empty)." }

$files = Get-ChildItem -Path $target -Recurse -File | ForEach-Object {
    [pscustomobject]@{
        path = $_.FullName.Substring($targetFull.Length + 1)
        bytes = $_.Length
        sha256 = (Get-FileHash -Algorithm SHA256 -Path $_.FullName).Hash.ToLower()
    }
}
$manifest = [pscustomobject]@{
    createdAt = (Get-Date).ToUniversalTime().ToString("o")
    database = $Db
    mongoContainer = $MongoContainer
    apiContainer = $ApiContainer
    files = $files
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $target "manifest.json") -Encoding UTF8

Write-Host "Backup complete: $target"
Write-Host "Restore with:"
Write-Host "  docker exec -i $MongoContainer mongorestore --username $Username --password <password> --authenticationDatabase admin --gzip --archive=/tmp/$archiveName --drop"
Write-Host "  docker cp <backup>\$archiveName ${MongoContainer}:/tmp/$archiveName"

if ($KeepDays -gt 0 -and (Test-Path $OutDir)) {
    $cutoff = (Get-Date).AddDays(-$KeepDays)
    Get-ChildItem -Path $OutDir -Directory |
        Where-Object { $_.LastWriteTime -lt $cutoff } |
        ForEach-Object {
            Write-Host "Removing expired backup $($_.FullName)"
            Remove-Item -Path $_.FullName -Recurse -Force
        }
}
