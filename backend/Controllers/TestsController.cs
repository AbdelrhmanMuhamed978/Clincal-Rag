using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/tests")]
[Authorize]
public class TestsController : ControllerBase
{
    private readonly AppDbContext _db;
    public TestsController(AppDbContext db) { _db = db; }

    [HttpGet]
    public async Task<IActionResult> List(Guid workspaceId) =>
        Ok(await _db.TestCases.Where(t => t.WorkspaceId == workspaceId).ToListAsync());

    [HttpPost]
    public async Task<IActionResult> Create(Guid workspaceId, [FromBody] TestCase t)
    {
        t.WorkspaceId = workspaceId; t.Id = Guid.NewGuid();
        _db.TestCases.Add(t); await _db.SaveChangesAsync(); return Ok(t);
    }

    [HttpPatch("{id}")]
    public async Task<IActionResult> Update(Guid workspaceId, Guid id, [FromBody] TestCase dto)
    {
        var t = await _db.TestCases.FirstOrDefaultAsync(x => x.Id == id && x.WorkspaceId == workspaceId);
        if (t == null) return NotFound();
        if (dto.Name != null) t.Name = dto.Name;
        if (dto.InputText != null) t.InputText = dto.InputText;
        if (dto.ExpectedJson != null) t.ExpectedJson = dto.ExpectedJson;
        await _db.SaveChangesAsync(); return Ok(t);
    }

    [HttpPost("run")]
    public async Task<IActionResult> Run(Guid workspaceId, [FromBody] RunTestsDto dto)
    {
        // Prototype: echo back; real run would call Colab + pipeline and compare.
        var cases = await _db.TestCases.Where(t => t.WorkspaceId == workspaceId).ToListAsync();
        var results = cases.Select(c => new { c.Id, c.Name, status = "not_run", note = "Wire to pipeline for real evaluation." }).ToList();
        return Ok(new { ran = results.Count, results });
    }
}

public record RunTestsDto(List<Guid>? CaseIds);
