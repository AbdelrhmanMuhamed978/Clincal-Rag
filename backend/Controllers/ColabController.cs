using System.Text.Json;
using ClinicalRag.Api.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace ClinicalRag.Api.Controllers;

[ApiController]
[Route("api/colab")]
[Authorize]
public class ColabController : ControllerBase
{
    private readonly IColabClient _colab;
    public ColabController(IColabClient colab) { _colab = colab; }

    [HttpGet("health")]
    public async Task<IActionResult> Health() => Ok(new { healthy = await _colab.HealthAsync() });

    [HttpPost("chunk/profile")]
    public async Task<IActionResult> Profile([FromBody] JsonElement body) =>
        Ok(await _colab.PostRawAsync("chunk/profile", body));

    [HttpPost("chunk/preview")]
    public async Task<IActionResult> Preview([FromBody] JsonElement body) =>
        Ok(await _colab.PostRawAsync("chunk/preview", body));

    [HttpPost("chunk/run")]
    public async Task<IActionResult> Run([FromBody] JsonElement body) =>
        Ok(await _colab.PostRawAsync("chunk/run", body));
}
