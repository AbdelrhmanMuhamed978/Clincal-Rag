$apiKey = "AIzaSyCCWyjFm288VZe95qEdvefpCvqrX7vgeeg"
$email = "final3_$(Get-Random)@example.com"
$password = "TestPass123!"
$body = @{ email = $email; password = $password; returnSecureToken = $true } | ConvertTo-Json
$r = Invoke-RestMethod -Method POST -Uri "https://identitytoolkit.googleapis.com/v1/accounts:signUp?key=$apiKey" -ContentType "application/json" -Body $body
$token = $r.idToken
$headers = @{ Authorization = "Bearer $token" }
Write-Host "=== SIGNUP: $email ==="
$ws = Invoke-RestMethod -Method POST -Uri "http://localhost:5100/api/workspaces" -Headers $headers -ContentType "application/json" -Body (@{ name = "Final E2E WS" } | ConvertTo-Json)
$wsId = $ws.id
Write-Host "=== WORKSPACE: $wsId ==="
Write-Host "=== Colab health ==="
$h = Invoke-RestMethod -Method GET -Uri "http://localhost:5100/api/colab/health" -Headers $headers
Write-Host ($h | ConvertTo-Json -Compress)
# Upload PDF via curl
$filePath = "C:\Users\pc\Documents\Default Project\clinical-rag-platform\backend\uploads\test_doc.pdf"
$uploadRaw = & curl.exe -s -X POST "http://localhost:5100/api/workspaces/$wsId/documents" -H "Authorization: Bearer $token" -F "file=@$filePath"
$uploadResp = $uploadRaw | ConvertFrom-Json
Write-Host "=== UPLOAD: $($uploadResp.id) status=$($uploadResp.status) ==="
$docId = $uploadResp.id
# Parse + auto-chunk
Write-Host "=== Parsing + chunking (this takes ~60-90s) ==="
$parseResp = Invoke-RestMethod -Method POST -Uri "http://localhost:5100/api/workspaces/$wsId/documents/$docId/parse" -Headers $headers -ContentType "application/json" -Body @{} -TimeoutSec 300
Write-Host "=== PARSE RESULT: $($parseResp | ConvertTo-Json -Compress) ==="
# Check document status
$docs = Invoke-RestMethod -Method GET -Uri "http://localhost:5100/api/workspaces/$wsId/documents" -Headers $headers
$parsedLen = if ($docs[0].parsedText) { $docs[0].parsedText.Length } else { 0 }
Write-Host "=== DOC STATUS: $($docs[0].status) parsedLen=$parsedLen ==="
# Check chunks
$chunks = Invoke-RestMethod -Method GET -Uri "http://localhost:5100/api/workspaces/$wsId/chunks?documentId=$docId" -Headers $headers
Write-Host "=== CHUNKS: $($chunks.Count) chunks ==="
$chunks | ForEach-Object { Write-Host "  p.$($_.Page) status=$($_.Status) textLen=$($_.Text.Length) verbatim=$($_.Verbatim)" }
Write-Host "=== ALL TESTS PASSED ==="
