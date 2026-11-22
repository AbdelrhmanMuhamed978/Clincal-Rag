using System.Net.Http.Json;
using System.Text.Json;

namespace ClinicalRag.Api.Services;

public interface IColabClient
{
    Task<JsonElement> RetrieveAsync(string query, string mongodbUri);
    Task<JsonElement> GenerateAsync(string prompt, int maxNewTokens = 400);
    Task<bool> HealthAsync();
    Task<JsonElement> PostRawAsync(string path, JsonElement body);
}

public class ColabClient : IColabClient
{
    private readonly IConfiguration _cfg;
    private readonly HttpClient _http;

    public ColabClient(IConfiguration cfg, IHttpClientFactory factory)
    {
        _cfg = cfg;
        _http = factory.CreateClient();
        _http.Timeout = TimeSpan.FromSeconds(cfg.GetValue<int>("Colab:TimeoutSeconds", 300));
    }

    public async Task<JsonElement> RetrieveAsync(string query, string mongodbUri)
    {
        var url = _cfg["Colab:RetrieveUrl"]!.TrimEnd('/') + "/retrieve";
        var resp = await _http.PostAsJsonAsync(url, new { prompt = query, mongodb_uri = mongodbUri });
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadFromJsonAsync<JsonElement>());
    }

    public async Task<JsonElement> GenerateAsync(string prompt, int maxNewTokens = 400)
    {
        var url = _cfg["Colab:GenerateUrl"]!;
        var resp = await _http.PostAsJsonAsync(url, new { prompt, max_new_tokens = maxNewTokens, temperature = 0.0, repetition_penalty = 1.0 });
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadFromJsonAsync<JsonElement>());
    }

    public async Task<bool> HealthAsync()
    {
        try
        {
            var url = _cfg["Colab:RetrieveUrl"]!.TrimEnd('/') + "/health";
            var r = await _http.GetAsync(url);
            return r.IsSuccessStatusCode;
        }
        catch { return false; }
    }

    public async Task<JsonElement> PostRawAsync(string path, JsonElement body)
    {
        var url = _cfg["Colab:RetrieveUrl"]!.TrimEnd('/') + "/" + path.TrimStart('/');
        var resp = await _http.PostAsJsonAsync(url, body);
        resp.EnsureSuccessStatusCode();
        return (await resp.Content.ReadFromJsonAsync<JsonElement>());
    }
}
