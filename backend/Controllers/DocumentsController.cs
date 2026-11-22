using System.Text.Json;
using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using ClinicalRag.Api.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/documents")]
[Authorize]
public class DocumentsController : ControllerBase
{
    private readonly AppDbContext _db;
    private readonly IColabClient _colab;
    private readonly IHttpClientFactory _httpFactory;
    private readonly IConfiguration _cfg;
    public DocumentsController(AppDbContext db, IColabClient colab, IHttpClientFactory httpFactory, IConfiguration cfg)
    { _db = db; _colab = colab; _httpFactory = httpFactory; _cfg = cfg; }

    private string ColabBase => _cfg["Colab:RetrieveUrl"]!.TrimEnd('/');

    [HttpGet]
    public async Task<IActionResult> List(Guid workspaceId)
    {
        var docs = await _db.Documents.Where(d => d.WorkspaceId == workspaceId).OrderByDescending(d => d.CreatedAt).ToListAsync();
        return Ok(docs);
    }

    [HttpPost]
    public async Task<IActionResult> Upload(Guid workspaceId, IFormFile file)
    {
        // Verify user is a member of this workspace
        var member = await _db.WorkspaceMembers.FirstOrDefaultAsync(m => m.WorkspaceId == workspaceId);
        if (member == null) return Forbid();

        var uploadsDir = Path.Combine(Directory.GetCurrentDirectory(), "uploads");
        Directory.CreateDirectory(uploadsDir);
        var filePath = Path.Combine(uploadsDir, $"{Guid.NewGuid()}_{file.FileName}");
        using var stream = new FileStream(filePath, FileMode.Create);
        await file.CopyToAsync(stream);

        var doc = new Document { WorkspaceId = workspaceId, FileName = file.FileName, StoragePath = filePath, Status = "uploaded" };
        _db.Documents.Add(doc);
        await _db.SaveChangesAsync();
        return Ok(doc);
    }

    [HttpPost("{id}/parse")]
    public async Task<IActionResult> Parse(Guid id)
    {
        var doc = await _db.Documents.FirstOrDefaultAsync(d => d.Id == id);
        if (doc == null) return NotFound();

        doc.Status = "parsing";
        doc.UpdatedAt = DateTime.UtcNow;
        await _db.SaveChangesAsync();

        try
        {
            // 1. Parse PDF via Colab (PyMuPDF)
            var fileBytes = await System.IO.File.ReadAllBytesAsync(doc.StoragePath!);
            var content = new MultipartFormDataContent();
            content.Add(new ByteArrayContent(fileBytes), "file", doc.FileName);

            var http = _httpFactory.CreateClient();
            http.Timeout = TimeSpan.FromSeconds(300);
            var parseResp = await http.PostAsync($"{ColabBase}/parse-pdf", content);
            parseResp.EnsureSuccessStatusCode();
            var parseResult = await parseResp.Content.ReadFromJsonAsync<JsonElement>();
            var parsedText = parseResult.GetProperty("text").GetString() ?? "";

            doc.ParsedText = parsedText;
            doc.Status = "chunking";
            doc.UpdatedAt = DateTime.UtcNow;
            await _db.SaveChangesAsync();

            // 2. Auto-run hybrid chunker on Colab
            var chunkBody = JsonSerializer.SerializeToElement(new
            {
                text = parsedText,
                guidance = "keep each recommendation with its strength grade; never split tables; treat 'Practice Point' as its own chunk",
                max_tokens = 400
            });
            var chunkRes = await _colab.PostRawAsync("chunk/run", chunkBody);
            var chunksArr = chunkRes.GetProperty("chunks").EnumerateArray();

            var chunkEntities = new List<Chunk>();
            foreach (var c in chunksArr)
            {
                JsonElement meta = c.TryGetProperty("metadata", out var m) ? m : default;
                string section = "";
                double? confidence = null;
                if (meta.ValueKind == JsonValueKind.Object)
                {
                    if (meta.TryGetProperty("section_path", out var sp) && sp.ValueKind == JsonValueKind.String)
                        section = sp.GetString() ?? "";
                    if (meta.TryGetProperty("confidence", out var cf) && cf.ValueKind == JsonValueKind.Number)
                        confidence = cf.GetDouble();
                }
                chunkEntities.Add(new Chunk
                {
                    WorkspaceId = doc.WorkspaceId,
                    DocumentId = doc.Id,
                    Page = c.GetProperty("page").GetInt32(),
                    Section = string.IsNullOrEmpty(section) ? null : section,
                    Text = c.GetProperty("text").GetString() ?? "",
                    Status = "pending",
                    Confidence = confidence,
                    Metadata = meta.ValueKind == JsonValueKind.Undefined ? null : meta.GetRawText()
                });
            }
            _db.Chunks.AddRange(chunkEntities);

            doc.Status = "review";
            doc.UpdatedAt = DateTime.UtcNow;
            await _db.SaveChangesAsync();

            return Ok(new { parsedTextLength = parsedText.Length, chunksCreated = chunkEntities.Count });
        }
        catch (Exception ex)
        {
            doc.Status = "failed";
            doc.UpdatedAt = DateTime.UtcNow;
            await _db.SaveChangesAsync();
            return StatusCode(500, new { error = ex.Message });
        }
    }

    [HttpPatch("{id}/status")]
    public async Task<IActionResult> UpdateStatus(Guid id, [FromBody] StatusDto dto)
    {
        var doc = await _db.Documents.FirstOrDefaultAsync(d => d.Id == id);
        if (doc == null) return NotFound();
        doc.Status = dto.Status;
        doc.UpdatedAt = DateTime.UtcNow;
        await _db.SaveChangesAsync();
        return Ok(doc);
    }
}

public record StatusDto(string Status);
