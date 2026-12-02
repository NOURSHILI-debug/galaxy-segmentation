export interface HealthResponse {
  status: string; model_available: boolean; checkpoint_available: boolean; devices: string[]; app_version: string;
}
export interface D10ClassMetric { dice: number; iou: number; precision: number; recall: number }
export interface ModelInfo {
  architecture: string; backbone: string; input_channels: number; output_classes: number; class_names: string[];
  checkpoint: string; input_resolution: string; adapter: string; checkpoint_epoch?: number; best_val_macro_dice?: number;
  d10_official_test?: {
    source: string; note: string; n_samples: number; macro_dice: number; macro_iou: number; pixel_accuracy: number;
    per_class: Record<string, D10ClassMetric>;
  };
}
export interface ValidationResponse {
  valid: boolean; filename: string; size_bytes: number; dimensions?: number[]; n_bands?: number; dtype?: string;
  header_summary?: Record<string, any>; invalid_pixel_count?: number; valid_pixel_count?: number; min_value?: number; max_value?: number;
  errors: string[]; warnings: string[];
}
export interface ClassStatRow { class_id: number; class_name: string; pixel_count: number; percentage_valid_pixels: number; present: boolean }
export interface AnalysisResult {
  analysis_id: string; status: string; original_filename: string; sample_id: string;
  input_dimensions: number[]; n_bands: number; checkpoint_path: string; checkpoint_epoch?: number;
  checkpoint_best_val_macro_dice?: number; model_architecture: string; encoder_checkpoint: string;
  input_strategy: string; num_classes: number; class_names: string[]; ignore_index: number; device: string;
  inference_runtime_seconds: number; total_pixels: number; valid_pixels: number; invalid_pixel_count: number;
  class_pixel_counts_valid_only: Record<string, number>; class_pixel_proportions_valid_only: Record<string, number|null>;
  class_proportions_note: string; outputs: Record<string, string>; class_statistics: { valid_pixels: number; invalid_pixels: number; rows: ClassStatRow[] };
  preprocessing?: any; warnings?: string[];
}
