-- Clinical RAG platform - Microsoft SQL Server schema
IF DB_ID('ClinicalRag') IS NULL
BEGIN
    CREATE DATABASE ClinicalRag;
END
GO
USE ClinicalRag;
GO

IF OBJECT_ID('dbo.Users','U') IS NULL
CREATE TABLE dbo.Users (
    Id            UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    FirebaseUid   NVARCHAR(128)    NOT NULL UNIQUE,
    Email         NVARCHAR(256)    NOT NULL,
    DisplayName   NVARCHAR(128)    NULL,
    CreatedAt     DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.Workspaces','U') IS NULL
CREATE TABLE dbo.Workspaces (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    Name        NVARCHAR(128)    NOT NULL,
    OwnerId     UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Users(Id),
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.WorkspaceMembers','U') IS NULL
CREATE TABLE dbo.WorkspaceMembers (
    WorkspaceId UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    UserId      UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Users(Id) ON DELETE CASCADE,
    Role        NVARCHAR(16)     NOT NULL CHECK (Role IN ('owner','editor','viewer')),
    JoinedAt    DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    PRIMARY KEY (WorkspaceId, UserId)
);
GO

IF OBJECT_ID('dbo.Documents','U') IS NULL
CREATE TABLE dbo.Documents (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    FileName    NVARCHAR(256)    NOT NULL,
    StoragePath NVARCHAR(512)    NULL,
    Status      NVARCHAR(32)     NOT NULL DEFAULT 'uploaded',
    PageCount   INT              NULL,
    UploadedBy  UNIQUEIDENTIFIER NULL REFERENCES dbo.Users(Id),
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    UpdatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.Chunks','U') IS NULL
CREATE TABLE dbo.Chunks (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    DocumentId  UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Documents(Id) ON DELETE CASCADE,
    Page        INT              NOT NULL,
    Section     NVARCHAR(256)    NULL,
    Text        NVARCHAR(MAX)    NOT NULL,
    Status      NVARCHAR(16)     NOT NULL DEFAULT 'pending',
    Confidence  FLOAT            NULL,
    Metadata    NVARCHAR(MAX)    NULL,
    Embedding   NVARCHAR(MAX)    NULL,
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    ReviewedBy  UNIQUEIDENTIFIER NULL REFERENCES dbo.Users(Id),
    ReviewedAt  DATETIME2        NULL
);
GO
CREATE INDEX IX_Chunks_Workspace ON dbo.Chunks(WorkspaceId);
CREATE INDEX IX_Chunks_Document ON dbo.Chunks(DocumentId);
GO

IF OBJECT_ID('dbo.ConfigVersions','U') IS NULL
CREATE TABLE dbo.ConfigVersions (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    Version     INT              NOT NULL,
    Status      NVARCHAR(16)     NOT NULL DEFAULT 'draft',
    ConfigJson  NVARCHAR(MAX)    NOT NULL,
    CreatedBy   UNIQUEIDENTIFIER NULL REFERENCES dbo.Users(Id),
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    PublishedAt DATETIME2        NULL,
    UNIQUE (WorkspaceId, Version)
);
GO

IF OBJECT_ID('dbo.Rules','U') IS NULL
CREATE TABLE dbo.Rules (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    RuleId      NVARCHAR(64)     NOT NULL,
    Title       NVARCHAR(256)    NOT NULL,
    DrugClasses NVARCHAR(MAX)    NULL,
    AppliesWhen NVARCHAR(MAX)    NULL,
    Level       NVARCHAR(64)     NULL,
    Message     NVARCHAR(MAX)    NULL,
    Caveat      NVARCHAR(MAX)    NULL,
    Sources     NVARCHAR(MAX)    NULL,
    LinkTerms   NVARCHAR(512)    NULL,
    CaseLevel   BIT              NOT NULL DEFAULT 0,
    ReviewedBy  UNIQUEIDENTIFIER NULL REFERENCES dbo.Users(Id),
    ReviewedAt  DATETIME2        NULL,
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    UpdatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.TestCases','U') IS NULL
CREATE TABLE dbo.TestCases (
    Id             UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId    UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Workspaces(Id) ON DELETE CASCADE,
    Name           NVARCHAR(128)    NOT NULL,
    InputText      NVARCHAR(MAX)    NOT NULL,
    ExpectedJson   NVARCHAR(MAX)    NULL,
    LastRunJson    NVARCHAR(MAX)    NULL,
    LastRunAt      DATETIME2        NULL,
    CreatedAt      DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.ChunkerGuidance','U') IS NULL
CREATE TABLE dbo.ChunkerGuidance (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    DocumentId  UNIQUEIDENTIFIER NOT NULL REFERENCES dbo.Documents(Id) ON DELETE CASCADE,
    Guidance    NVARCHAR(MAX)    NOT NULL,
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

IF OBJECT_ID('dbo.AnalysisRuns','U') IS NULL
CREATE TABLE dbo.AnalysisRuns (
    Id          UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    WorkspaceId UNIQUEIDENTIFIER NULL REFERENCES dbo.Workspaces(Id),
    UserId      UNIQUEIDENTIFIER NULL REFERENCES dbo.Users(Id),
    InputHash   NVARCHAR(64)     NOT NULL,
    ConfigVersion INT            NULL,
    ResultJson  NVARCHAR(MAX)    NULL,
    CreatedAt   DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME()
);
GO
PRINT 'Schema created.';
GO
