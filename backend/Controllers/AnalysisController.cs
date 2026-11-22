using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using ClinicalRag.Api.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/workspaces/{workspaceId}/analyze")]
[Authorize]
public class AnalysisController : ControllerBase
{
    private readonly AppDbContext _db;
    private readonly IColabClient _colab;
    private readonly IConfigService _cfg;
    public AnalysisController(AppDbContext db, IColabClient colab, IConfigService cfg)
    { _db = db; _colab = colab; _cfg = cfg; }

    [HttpPost]
    public async Task<IActionResult> Analyze(Guid workspaceId, [FromBody] AnalyzeDto dto)
    {
        // Hash input (never store case text)
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(dto.Message))).ToLowerInvariant();
        var config = await _cfg.GetPublishedAsync(workspaceId);

        // Proxy to Colab generate for a single rewrite/plan step is left to the Python pipeline.
        // Here we just record the run and return the config version + colab health.
        var health = await _colab.HealthAsync();
        var run = new AnalysisRun { WorkspaceId = workspaceId, InputHash = hash, ConfigVersion = config.Version };
        _db.AnalysisRuns.Add(run);
        await _db.SaveChangesAsync();

        return Ok(new
        {
            inputHash = hash,
            configVersion = config.Version,
            colabHealthy = health,
            note = "Full pipeline runs in Python (pipeline.py) against the Colab server; this endpoint records the run and serves config."
        });
    }
}

public record AnalyzeDto(string Message);
