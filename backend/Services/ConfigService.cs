using ClinicalRag.Api.Data;
using ClinicalRag.Api.Models;
using Microsoft.EntityFrameworkCore;
using System.Text.Json;

namespace ClinicalRag.Api.Services;

public interface IConfigService
{
    Task<ConfigVersion> GetPublishedAsync(Guid workspaceId);
    Task<ConfigVersion> CreateDraftAsync(Guid workspaceId, string configJson, Guid? userId);
    Task<ConfigVersion?> PublishAsync(Guid workspaceId, Guid configId);
}

public class ConfigService : IConfigService
{
    private readonly AppDbContext _db;
    public ConfigService(AppDbContext db) { _db = db; }

    public async Task<ConfigVersion> GetPublishedAsync(Guid workspaceId)
    {
        var c = await _db.ConfigVersions
            .Where(x => x.WorkspaceId == workspaceId && x.Status == "published")
            .OrderByDescending(x => x.Version).FirstOrDefaultAsync();
        if (c == null)
        {
            // bootstrap a default published config
            c = new ConfigVersion { WorkspaceId = workspaceId, Version = 1, Status = "published", ConfigJson = DefaultConfig(), PublishedAt = DateTime.UtcNow };
            _db.ConfigVersions.Add(c);
            await _db.SaveChangesAsync();
        }
        return c;
    }

    public async Task<ConfigVersion> CreateDraftAsync(Guid workspaceId, string configJson, Guid? userId)
    {
        var next = (await _db.ConfigVersions.Where(x => x.WorkspaceId == workspaceId).MaxAsync(x => (int?)x.Version) ?? 0) + 1;
        var c = new ConfigVersion { WorkspaceId = workspaceId, Version = next, Status = "draft", ConfigJson = configJson, CreatedBy = userId };
        _db.ConfigVersions.Add(c);
        await _db.SaveChangesAsync();
        return c;
    }

    public async Task<ConfigVersion?> PublishAsync(Guid workspaceId, Guid configId)
    {
        var c = await _db.ConfigVersions.FirstOrDefaultAsync(x => x.Id == configId && x.WorkspaceId == workspaceId);
        if (c == null) return null;
        // archive previous published
        var prev = await _db.ConfigVersions.Where(x => x.WorkspaceId == workspaceId && x.Status == "published").ToListAsync();
        foreach (var p in prev) p.Status = "archived";
        c.Status = "published";
        c.PublishedAt = DateTime.UtcNow;
        await _db.SaveChangesAsync();
        return c;
    }

    public static string DefaultConfig() => JsonSerializer.Serialize(new
    {
        prompts = new
        {
            plan = "You are helping a clinician search clinical practice guidelines. Read the case and list the distinct clinical problems...",
            answer = "You are a clinical guideline assistant. Use ONLY the numbered sources below...",
            rewrite = "Rewrite the clinician's message as a search query..."
        },
        retrieval = new { minRerank = 0.30, topK = 8, candidates = 30, queriesPerProblem = 2, maxChunks = 8 },
        chunking = new { maxTokens = 400, hybrid = true },
        safety = new { verifierLocked = true, minQuoteMatch = 0.88 }
    });
}
