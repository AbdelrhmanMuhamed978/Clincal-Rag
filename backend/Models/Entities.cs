using System.ComponentModel.DataAnnotations;

namespace ClinicalRag.Api.Models;

public class User
{
    public Guid Id { get; set; } = Guid.NewGuid();
    [Required, MaxLength(128)] public string FirebaseUid { get; set; } = "";
    [Required, MaxLength(256)] public string Email { get; set; } = "";
    [MaxLength(128)] public string? DisplayName { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class Workspace
{
    public Guid Id { get; set; } = Guid.NewGuid();
    [Required, MaxLength(128)] public string Name { get; set; } = "";
    public Guid OwnerId { get; set; }
    public User? Owner { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class WorkspaceMember
{
    public Guid WorkspaceId { get; set; }
    public Workspace? Workspace { get; set; }
    public Guid UserId { get; set; }
    public User? User { get; set; }
    [Required, MaxLength(16)] public string Role { get; set; } = "viewer";
    public DateTime JoinedAt { get; set; } = DateTime.UtcNow;
}

public class Document
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid WorkspaceId { get; set; }
    public Workspace? Workspace { get; set; }
    [Required, MaxLength(256)] public string FileName { get; set; } = "";
    [MaxLength(512)] public string? StoragePath { get; set; }
    public string? ParsedText { get; set; }  // extracted text with page markers (nvarchar(max))
    [Required, MaxLength(32)] public string Status { get; set; } = "uploaded";
    public int? PageCount { get; set; }
    public Guid? UploadedBy { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime UpdatedAt { get; set; } = DateTime.UtcNow;
}

public class Chunk
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid WorkspaceId { get; set; }
    public Guid DocumentId { get; set; }
    public Document? Document { get; set; }
    public int Page { get; set; }
    [MaxLength(256)] public string? Section { get; set; }
    [Required] public string Text { get; set; } = "";
    [Required, MaxLength(16)] public string Status { get; set; } = "pending";
    public double? Confidence { get; set; }
    public string? Metadata { get; set; }  // JSON
    public string? Embedding { get; set; }  // JSON array
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public Guid? ReviewedBy { get; set; }
    public DateTime? ReviewedAt { get; set; }
}

public class ConfigVersion
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid WorkspaceId { get; set; }
    public int Version { get; set; }
    [Required, MaxLength(16)] public string Status { get; set; } = "draft";
    [Required] public string ConfigJson { get; set; } = "{}";
    public Guid? CreatedBy { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime? PublishedAt { get; set; }
}

public class Rule
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid WorkspaceId { get; set; }
    [Required, MaxLength(64)] public string RuleId { get; set; } = "";
    [Required, MaxLength(256)] public string Title { get; set; } = "";
    public string? DrugClasses { get; set; }
    public string? AppliesWhen { get; set; }
    [MaxLength(64)] public string? Level { get; set; }
    public string? Message { get; set; }
    public string? Caveat { get; set; }
    public string? Sources { get; set; }
    [MaxLength(512)] public string? LinkTerms { get; set; }
    public bool CaseLevel { get; set; }
    public Guid? ReviewedBy { get; set; }
    public DateTime? ReviewedAt { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime UpdatedAt { get; set; } = DateTime.UtcNow;
}

public class TestCase
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid WorkspaceId { get; set; }
    [Required, MaxLength(128)] public string Name { get; set; } = "";
    [Required] public string InputText { get; set; } = "";
    public string? ExpectedJson { get; set; }
    public string? LastRunJson { get; set; }
    public DateTime? LastRunAt { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class ChunkerGuidance
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid DocumentId { get; set; }
    [Required] public string Guidance { get; set; } = "";
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class AnalysisRun
{
    public Guid Id { get; set; } = Guid.NewGuid();
    public Guid? WorkspaceId { get; set; }
    public Guid? UserId { get; set; }
    [Required, MaxLength(64)] public string InputHash { get; set; } = "";
    public int? ConfigVersion { get; set; }
    public string? ResultJson { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}
