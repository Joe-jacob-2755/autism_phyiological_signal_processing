export type SourceType = "simulated" | "device" | "replay" | "import";

export interface CreateRequest {
  source: "simulated" | "device";
  annotated: boolean;
  n_users: number;
  duration_s: number;
  seed: number;
}

export interface ImportRunRequest {
  run_id: string;
}

export interface ImportPathRequest {
  path: string;
}

export interface LiveStartRequest {
  source: "device" | "replay";
  duration_s: number;
  annotated: boolean;
  run_id?: string | null;
}

export interface AcquisitionResponse {
  run_id: string;
  n_packets: number;
  message: string;
}

// ---------- M2 Signal Generation ----------

export type NoiseProfile = "clean" | "typical" | "noisy";

// A FieldSpec is either the literal string "random", a fixed value
// (string for categoricals, number for age), or a {category: count} quota.
export type FieldSpec = "random" | string | number | Record<string, number>;

export interface DemographicsConfig {
  age: FieldSpec;
  gender: FieldSpec;
  ethnicity: FieldSpec;
  autism_severity: FieldSpec;
  verbal_status: FieldSpec;
  comorbidity: FieldSpec;
}

export type EventsPerUserSpec = number | "random";

export interface GenerateRequest {
  annotated: boolean;
  n_users: number;
  duration_s: number;
  seed: number;
  noise_profile: NoiseProfile;
  events_per_user: EventsPerUserSpec;
  demographics: DemographicsConfig;
}

export interface UserSummary {
  user_id: string;
  age: number;
  gender: string;
  ethnicity: string;
  autism_severity: string;
  verbal_status: string;
  comorbidity: boolean;
  n_events: number;
}

export interface GenerationResponse {
  run_id: string;
  output_dir: string;
  n_packets: number;
  users: UserSummary[];
  message: string;
}

export interface ProfilesResponse {
  age: { min: number; max: number };
  gender: string[];
  ethnicity: string[];
  autism_severity: string[];
  verbal_status: string[];
  comorbidity: string[];
}
