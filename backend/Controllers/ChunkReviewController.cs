using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/chunks")]
[Authorize]
public class ChunkReviewController : ControllerBase
{
    private readonly AppDbContext _db;
    public ChunkReviewController(AppDbContext db) { _db = db; }

    [HttpGet]
    public async Task<IActionResult> List(Guid workspaceId, [FromQuery] Guid? documentId, [FromQuery] string? status)
    {
        var q = _db.Chunks.Where(c => c.WorkspaceId == workspaceId);
        if (documentId.HasValue) q = q.Where(c => c.DocumentId == documentId.Value);
        if (!string.IsNullOrWhiteSpace(status)) q = q.Where(c => c.Status == status);
        return Ok(await q.OrderBy(c => c.CreatedAt).ToListAsync());
    }

    [HttpPatch("{id}")]
    public async Task<IActionResult> Review(Guid workspaceId, Guid id, [FromBody] ReviewDto dto)
    {
        var c = await _db.Chunks.FirstOrDefaultAsync(x => x.Id == id && x.WorkspaceId == workspaceId);
        if (c == null) return NotFound();
        if (dto.Status != null) c.Status = dto.Status;
        if (dto.Text != null) c.Text = dto.Text;
        if (dto.Section != null) c.Section = dto.Section;
        c.ReviewedAt = DateTime.UtcNow;
        await _db.SaveChangesAsync();
        return Ok(c);
    }

    [HttpPost("bulk-accept")]
    public async Task<IActionResult> BulkAccept(Guid workspaceId, [FromBody] BulkAcceptDto dto)
    {
        var q = _db.Chunks.Where(c => c.WorkspaceId == workspaceId && c.Status == "pending");
        if (dto.MinConfidence.HasValue) q = q.Where(c => (c.Confidence ?? 0) >= dto.MinConfidence.Value);
        var list = await q.ToListAsync();
        foreach (var c in list) { c.Status = "accepted"; c.ReviewedAt = DateTime.UtcNow; }
        await _db.SaveChangesAsync();
        return Ok(new { accepted = list.Count });
    }

    [HttpPost("bulk")]
    public async Task<IActionResult> BulkCreate(Guid workspaceId, [FromBody] List<Chunk> chunks)
    {
        foreach (var c in chunks) { c.WorkspaceId = workspaceId; c.Id = Guid.NewGuid(); if (string.IsNullOrWhiteSpace(c.Status)) c.Status = "pending"; }
        _db.Chunks.AddRange(chunks);
        await _db.SaveChangesAsync();
        return Ok(new { created = chunks.Count });
    }

    [HttpPost("merge")]
    public async Task<IActionResult> Merge(Guid workspaceId, [FromBody] MergeDto dto)
    {
        var chunks = await _db.Chunks.Where(c => dto.Ids.Contains(c.Id) && c.WorkspaceId == workspaceId).OrderBy(c => c.CreatedAt).ToListAsync();
        if (chunks.Count < 2) return BadRequest("need at least 2 chunks");
        var merged = new Chunk
        {
            WorkspaceId = workspaceId,
            DocumentId = chunks[0].DocumentId,
            Page = chunks[0].Page,
            Section = chunks[0].Section,
            Text = string.Join("\n\n", chunks.Select(c => c.Text)),
            Status = "accepted",
            Confidence = chunks.Average(c => c.Confidence ?? 0)
        };
        _db.Chunks.Add(merged);
        foreach (var c in chunks) c.Status = "rejected";
        await _db.SaveChangesAsync();
        return Ok(merged);
    }
}

public record ReviewDto(string? Status, string? Text, string? Section);
public record BulkAcceptDto(double? MinConfidence);
public record MergeDto(List<Guid> Ids);
