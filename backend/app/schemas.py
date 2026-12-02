from typing import Any, Optional
from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str
    model_available: bool
    checkpoint_available: bool
    devices: list[str]
    app_version: str

class ModelInfo(BaseModel):
    architecture: str
    backbone: str
    input_channels: int
    output_classes: int
    class_names: list[str]
    checkpoint: str
    input_resolution: str
    adapter: str

class ValidationResponse(BaseModel):
    valid: bool
    filename: str
    size_bytes: int
    dimensions: Optional[list[int]] = None
    n_bands: Optional[int] = None
    dtype: Optional[str] = None
    header_summary: Optional[dict[str, Any]] = None
    invalid_pixel_count: Optional[int] = None
    valid_pixel_count: Optional[int] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

class AnalysisCreateResponse(BaseModel):
    analysis_id: str
    status: str
