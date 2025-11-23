export interface ImageSample {
  id: string;
  dataUrl: string; // Base64 or Object URL
  features?: number[]; // Extracted MobileNet features
}

export interface TrainingClass {
  id: string;
  name: string;
  samples: ImageSample[];
}

export enum ModelType {
  LOGISTIC_REGRESSION = 'Logistic Regression',
  RANDOM_FOREST = 'Random Forest',
  CNN = 'CNN (Transfer Learning)',
  GEMINI = 'Gemini 2.5 Flash',
}

export interface ModelMetrics {
  accuracy: number;
  confusionMatrix: number[][];
  loss?: number[];
  isTraining: boolean;
  isTrained: boolean;
}

export interface PredictionResult {
  label: string;
  confidence: number;
  scores?: Record<string, number>;
}

export type Predictions = Record<ModelType, PredictionResult | null>;

// Augment window for CDN libraries
declare global {
  interface Window {
    tf: any;
    mobilenet: any;
  }
}