-- Creates the recommendation_cache table used in Stage 6 to store one
-- active validated AI recommendation envelope per water quality sample
-- alongside its SHA-256 input fingerprint and component version metadata.

CREATE TABLE IF NOT EXISTS recommendation_cache (
    sample_id INT NOT NULL,
    input_fingerprint CHAR(64) NOT NULL,
    original_ml_category VARCHAR(20) NOT NULL,
    effective_recommendation_mode VARCHAR(100) NOT NULL,
    model_version VARCHAR(100) NOT NULL,
    standards_version VARCHAR(100) NOT NULL,
    treatment_knowledge_version VARCHAR(100) NOT NULL,
    utilization_knowledge_version VARCHAR(100) NOT NULL,
    retriever_logic_version VARCHAR(100) NOT NULL,
    shap_config_version VARCHAR(100) NOT NULL,
    schema_version VARCHAR(100) NOT NULL,
    prompt_version VARCHAR(100) NOT NULL,
    gemini_model VARCHAR(100) NOT NULL,
    recommendation_json JSON NOT NULL,
    generated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (sample_id),
    CONSTRAINT fk_recommendation_cache_sample
        FOREIGN KEY (sample_id) REFERENCES water_quality_samples(Sample_ID)
        ON DELETE RESTRICT
        ON UPDATE RESTRICT,
    CONSTRAINT chk_recommendation_cache_ml_category
        CHECK (original_ml_category IN ('Safe', 'Moderate', 'Critical'))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
