export type Cell = string | number | null;
export type Row = Record<string, Cell>;
export type Task = 'classification' | 'regression';

export interface ColumnInfo {
  name: string;
  kind: 'numeric' | 'categorical';
  missing: number;
  missingPct: number;
  unique: number;
  // numeric only
  mean?: number; median?: number; std?: number; min?: number; max?: number;
  q1?: number; q3?: number; skew?: number; outliers?: number;
  // categorical only
  topValues?: { value: string; count: number }[];
}

export interface TrainSettings {
  target: string;
  task: Task;
  testPct: number; // 10-50
  seed: number;
  folds: number; // 0 = off, else 2-10
  scale: boolean;
  featureSelection: boolean;
  topK: number;
  models: string[];
  trees: number;
  maxDepth: number;
  neighbors: number;
  iterations: number;
  learningRate: number;
  alpha: number; // ridge / logistic L2
}

export interface FeatureSpec {
  name: string;
  kind: 'numeric' | 'categorical';
  median: number;
  mode: string;
  mean: number;
  std: number;
  categories: string[]; // capped, plus '__other__' if truncated
}

export interface Preprocessor {
  features: FeatureSpec[];
  outputNames: string[];
  outputSource: string[]; // original column per output column
  selected: number[]; // indices into output columns kept after feature selection
  selectedNames: string[];
  featureScores: { name: string; score: number }[];
  scale: boolean;
}

export type TreeNode =
  | { leaf: true; value: number; dist?: number[] }
  | { leaf: false; feature: number; threshold: number; left: TreeNode; right: TreeNode };

export type ModelArtifact =
  | { kind: 'logistic'; classes: string[]; weights: number[][]; bias: number[] }
  | { kind: 'ridge'; weights: number[]; bias: number }
  | { kind: 'knn'; task: Task; k: number; classes: string[]; trainX: number[][]; trainY: number[] }
  | { kind: 'tree'; task: Task; classes: string[]; root: TreeNode }
  | { kind: 'forest'; task: Task; classes: string[]; trees: TreeNode[] }
  | { kind: 'gnb'; classes: string[]; priors: number[]; means: number[][]; vars: number[][] };

export interface ModelResult {
  id: string;
  name: string;
  artifact: ModelArtifact;
  trainMs: number;
  metrics: Record<string, number>;
  cvScore: number | null;
  cvStd: number | null;
  confusion?: number[][];
  classes?: string[];
  roc?: { fpr: number; tpr: number }[];
  testActual: (string | number)[];
  testPredicted: (string | number)[];
  testProbs?: number[][]; // classification, aligned with classes
  importance: { feature: string; drop: number }[];
  coefficients?: { feature: string; value: number }[];
}

export interface TrainOutput {
  task: Task;
  target: string;
  preprocessor: Preprocessor;
  results: ModelResult[];
  bestModelId: string;
  nTrain: number;
  nTest: number;
  nUsed: number;
  nDroppedTarget: number;
  warnings: string[];
  classBalance?: { label: string; count: number }[];
}
