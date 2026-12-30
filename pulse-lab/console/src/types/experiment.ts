export interface ExperimentSummary {
  id: number;
  name: string;
  qubit: string;
  result: string;
  fidelity?: number | null;
  created_at: string;
  tags: string[];
}
