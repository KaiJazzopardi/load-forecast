CREATE TABLE predictions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    week DATE NOT NULL,
    forecast_cutoff TIMESTAMP NOT NULL,
    training_cutoff TIMESTAMP NOT NULL,
    model_version TEXT NOT NULL,
    hours JSONB NOT NULL CHECK (jsonb_array_length(hours) = 168)
);

CREATE DATABASE mlflow;
