package main

import (
	"context"
	"database/sql"
	"fmt"
	"time"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/artifact/gcsartifact"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/database"
	"google.golang.org/adk/v2/session/vertexai"
)

// StoreConfig selects durable session and artifact backends for production or tests.
type StoreConfig struct {
	SessionBackend  string // "memory" (default), "sqlite", or "vertexai"
	SQLiteDSN       string
	MaxOpenConns    int
	MaxIdleConns    int
	ConnMaxLifetime time.Duration
	VertexProject   string
	VertexLocation  string
	ReasoningEngine string
	ArtifactBucket  string // empty uses artifact.InMemoryService()
}

// Stores holds the initialized session and artifact services plus any SQL pool
// that should participate in readiness checks and graceful shutdown.
type Stores struct {
	SessionService  session.Service
	ArtifactService artifact.Service
	DB              *sql.DB
}

// Close releases underlying database connections if open.
func (s *Stores) Close() error {
	if s != nil && s.DB != nil {
		return s.DB.Close()
	}
	return nil
}

// NewStores initializes the configured session and artifact backends.
func NewStores(ctx context.Context, cfg StoreConfig) (*Stores, error) {
	stores := &Stores{}

	switch cfg.SessionBackend {
	case "", "memory":
		stores.SessionService = session.InMemoryService()
	case "sqlite":
		dsn := cfg.SQLiteDSN
		if dsn == "" {
			dsn = "file::memory:?cache=shared"
		}
		gormDB, err := gorm.Open(sqlite.Open(dsn), &gorm.Config{
			PrepareStmt: true,
			Logger:      logger.Default.LogMode(logger.Silent),
		})
		if err != nil {
			return nil, fmt.Errorf("open sqlite session db: %w", err)
		}
		sqlDB, err := gormDB.DB()
		if err != nil {
			return nil, fmt.Errorf("extract sql.DB: %w", err)
		}
		if cfg.MaxOpenConns > 0 {
			sqlDB.SetMaxOpenConns(cfg.MaxOpenConns)
		}
		if cfg.MaxIdleConns > 0 {
			sqlDB.SetMaxIdleConns(cfg.MaxIdleConns)
		}
		if cfg.ConnMaxLifetime > 0 {
			sqlDB.SetConnMaxLifetime(cfg.ConnMaxLifetime)
		}
		sessSvc, err := database.NewSessionServiceFromDB(gormDB)
		if err != nil {
			_ = sqlDB.Close()
			return nil, fmt.Errorf("database.NewSessionServiceFromDB: %w", err)
		}
		// AutoMigrate ensures ADK's schema columns exist on every startup.
		if err := database.AutoMigrate(sessSvc); err != nil {
			_ = sqlDB.Close()
			return nil, fmt.Errorf("database.AutoMigrate: %w", err)
		}
		stores.SessionService = sessSvc
		stores.DB = sqlDB
	case "vertexai":
		sessSvc, err := vertexai.NewSessionService(ctx, vertexai.VertexAIServiceConfig{
			ProjectID:       cfg.VertexProject,
			Location:        cfg.VertexLocation,
			ReasoningEngine: cfg.ReasoningEngine,
		})
		if err != nil {
			return nil, fmt.Errorf("vertexai.NewSessionService: %w", err)
		}
		stores.SessionService = sessSvc
	default:
		return nil, fmt.Errorf("unsupported SESSION_BACKEND %q (want memory, sqlite, or vertexai)", cfg.SessionBackend)
	}

	if cfg.ArtifactBucket != "" {
		artSvc, err := gcsartifact.NewService(ctx, cfg.ArtifactBucket)
		if err != nil {
			_ = stores.Close()
			return nil, fmt.Errorf("gcsartifact.NewService: %w", err)
		}
		stores.ArtifactService = artSvc
	} else {
		stores.ArtifactService = artifact.InMemoryService()
	}

	return stores, nil
}
