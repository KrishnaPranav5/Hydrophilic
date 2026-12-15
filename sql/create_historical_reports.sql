-- Creates the historical_reports table used in Stage 8 to cache generated
-- Matplotlib PNG paths and SHA-256 data hashes per unique graph identity.

CREATE TABLE IF NOT EXISTS historical_reports (
    report_id INT AUTO_INCREMENT PRIMARY KEY,
    district_id INT NOT NULL,
    Water_Body_Name VARCHAR(150) NOT NULL,
    Source VARCHAR(50) NOT NULL,
    graph_type VARCHAR(50) NOT NULL,
    parameter_name VARCHAR(50) NOT NULL DEFAULT '',
    image_path VARCHAR(500) NOT NULL,
    data_hash CHAR(64) NOT NULL,
    generated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_historical_reports_district
        FOREIGN KEY (district_id) REFERENCES districts(district_id),
    UNIQUE KEY uq_historical_report (
        district_id,
        Water_Body_Name,
        Source,
        graph_type,
        parameter_name
    )
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
