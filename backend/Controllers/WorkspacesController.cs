using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using System.Security.Claims;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces")]
[Authorize]
public class WorkspacesController : ControllerBase
{
    private readonly AppDbContext _db;
    public WorkspacesController(AppDbContext db) { _db = db; }

    private Guid CurrentUserId() =>
        Guid.TryParse(User.FindFirstValue(ClaimTypes.NameIdentifier), out var g) ? g : Guid.Empty;

    private async Task<User> EnsureUserAsync()
    {
        var uid = User.FindFirstValue(ClaimTypes.NameIdentifier) ?? User.FindFirstValue("user_id") ?? "dev-user";
        var email = User.FindFirstValue(ClaimTypes.Email) ?? User.FindFirstValue("email") ?? "dev@local";
        var u = await _db.Users.FirstOrDefaultAsync(x => x.FirebaseUid == uid);
        if (u == null) { u = new User { FirebaseUid = uid, Email = email }; _db.Users.Add(u); await _db.SaveChangesAsync(); }
        return u;
    }

    [HttpGet]
    public async Task<IActionResult> List()
    {
        var u = await EnsureUserAsync();
        var ids = await _db.WorkspaceMembers.Where(m => m.UserId == u.Id).Select(m => m.WorkspaceId).ToListAsync();
        var ws = await _db.Workspaces.Where(w => ids.Contains(w.Id)).ToListAsync();
        return Ok(ws);
    }

    [HttpPost]
    public async Task<IActionResult> Create([FromBody] CreateWorkspaceDto dto)
    {
        var u = await EnsureUserAsync();
        var w = new Workspace { Name = dto.Name, OwnerId = u.Id };
        _db.Workspaces.Add(w);
        _db.WorkspaceMembers.Add(new WorkspaceMember { WorkspaceId = w.Id, UserId = u.Id, Role = "owner" });
        await _db.SaveChangesAsync();
        return Ok(w);
    }

    [HttpGet("{id}/members")]
    public async Task<IActionResult> Members(Guid id)
    {
        var ms = await _db.WorkspaceMembers.Include(m => m.User).Where(m => m.WorkspaceId == id).ToListAsync();
        return Ok(ms.Select(m => new { m.UserId, m.User!.Email, m.Role }));
    }
}

public record CreateWorkspaceDto(string Name);
