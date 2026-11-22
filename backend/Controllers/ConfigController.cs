using ClinicalRag.Api.Data;
using ClinicalRag.Api.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/config")]
[Authorize]
public class ConfigController : ControllerBase
{
    private readonly IConfigService _cfg;
    public ConfigController(IConfigService cfg) { _cfg = cfg; }

    [HttpGet("published")]
    public async Task<IActionResult> Published(Guid workspaceId) => Ok(await _cfg.GetPublishedAsync(workspaceId));

    [HttpPost("draft")]
    public async Task<IActionResult> Draft(Guid workspaceId, [FromBody] DraftDto dto)
    {
        // TODO: validate caller role is editor/owner
        var c = await _cfg.CreateDraftAsync(workspaceId, dto.ConfigJson, null);
        return Ok(c);
    }

    [HttpPost("{id}/publish")]
    public async Task<IActionResult> Publish(Guid workspaceId, Guid id) => Ok(await _cfg.PublishAsync(workspaceId, id));
}

public record DraftDto(string ConfigJson);
