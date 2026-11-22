using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/rules")]
[Authorize]
public class RulesController : ControllerBase
{
    private readonly AppDbContext _db;
    public RulesController(AppDbContext db) { _db = db; }

    [HttpGet]
    public async Task<IActionResult> List(Guid workspaceId) =>
        Ok(await _db.Rules.Where(r => r.WorkspaceId == workspaceId).ToListAsync());

    [HttpPost]
    public async Task<IActionResult> Create(Guid workspaceId, [FromBody] Rule r)
    {
        r.WorkspaceId = workspaceId; r.Id = Guid.NewGuid();
        _db.Rules.Add(r); await _db.SaveChangesAsync(); return Ok(r);
    }

    [HttpPatch("{id}")]
    public async Task<IActionResult> Update(Guid workspaceId, Guid id, [FromBody] Rule dto)
    {
        var r = await _db.Rules.FirstOrDefaultAsync(x => x.Id == id && x.WorkspaceId == workspaceId);
        if (r == null) return NotFound();
        r.Title = dto.Title ?? r.Title;
        r.DrugClasses = dto.DrugClasses ?? r.DrugClasses;
        r.AppliesWhen = dto.AppliesWhen ?? r.AppliesWhen;
        r.Level = dto.Level ?? r.Level;
        r.Message = dto.Message ?? r.Message;
        r.Caveat = dto.Caveat ?? r.Caveat;
        r.Sources = dto.Sources ?? r.Sources;
        r.LinkTerms = dto.LinkTerms ?? r.LinkTerms;
        r.CaseLevel = dto.CaseLevel;
        r.UpdatedAt = DateTime.UtcNow;
        await _db.SaveChangesAsync(); return Ok(r);
    }

    [HttpDelete("{id}")]
    public async Task<IActionResult> Delete(Guid workspaceId, Guid id)
    {
        var r = await _db.Rules.FirstOrDefaultAsync(x => x.Id == id && x.WorkspaceId == workspaceId);
        if (r == null) return NotFound();
        _db.Rules.Remove(r); await _db.SaveChangesAsync(); return NoContent();
    }
}
