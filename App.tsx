import React, { useState, useEffect } from 'react';
import ClassManager from './ui/ClassManager';
import TrainingPanel from './ui/TrainingPanel';
import InferencePanel from './ui/InferencePanel';
import { TrainingClass, ModelType, ModelMetrics } from './types';
import { loadMobileNet } from './services/featureExtractor';
import { Layers } from 'lucide-react';

export default function App() {
  const [classes, setClasses] = useState<TrainingClass[]>([
    { id: '1', name: 'Class 1', samples: [] },
    { id: '2', name: 'Class 2', samples: [] },
  ]);

  const [models, setModels] = useState<Record<ModelType, ModelMetrics | null>>({
    [ModelType.LOGISTIC_REGRESSION]: null,
    [ModelType.CNN]: null,
    [ModelType.RANDOM_FOREST]: null,
    [ModelType.GEMINI]: null,
  });

  const [isProcessing, setIsProcessing] = useState(false);
  const [isMobileNetReady, setIsMobileNetReady] = useState(false);

  useEffect(() => {
    loadMobileNet().then(() => setIsMobileNetReady(true));
  }, []);

  const trainedCount = (Object.values(models) as (ModelMetrics | null)[]).filter(m => m?.isTrained).length;
  // We consider ready for inference if at least one local model is trained
  const isReadyForInference = trainedCount > 0; 

  return (
    <div className="min-h-screen bg-gray-900 p-4 md:p-8 max-w-7xl mx-auto">
      <header className="mb-8 flex flex-col md:flex-row justify-between items-start md:items-center gap-4 border-b border-gray-800 pb-6">
        <div>
          <h1 className="text-3xl font-bold bg-gradient-to-r from-emerald-400 to-blue-500 bg-clip-text text-transparent flex items-center gap-3">
            <Layers className="text-blue-500" />
            Teachable ML Studio
          </h1>
          <p className="text-gray-400 mt-1">
            Train Logistic Regression, Random Forest, and CNN models in your browser.
          </p>
        </div>
        <div className="flex items-center gap-4">
            <div className={`px-3 py-1 rounded-full text-xs font-bold border ${isMobileNetReady ? 'border-green-500 text-green-400 bg-green-900/20' : 'border-yellow-500 text-yellow-500'}`}>
                {isMobileNetReady ? 'Core Engine Ready' : 'Loading Engine...'}
            </div>
        </div>
      </header>

      <main className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Data & Training */}
        <div className="lg:col-span-7 space-y-8">
          <ClassManager 
            classes={classes} 
            setClasses={setClasses} 
            onUpdate={() => {
                 // Reset models when data changes significantly if strictness is required
                 // For this demo, we let users re-train manually
            }}
          />
          
          <TrainingPanel 
            classes={classes} 
            models={models} 
            setModels={setModels} 
            setProcessing={setIsProcessing}
          />
        </div>

        {/* Right Column: Inference */}
        <div className="lg:col-span-5">
           <div className="sticky top-6">
              <InferencePanel 
                classes={classes} 
                isReady={isReadyForInference} 
              />
              
              <div className="mt-6 bg-gray-800/50 p-4 rounded-xl text-sm text-gray-400 border border-gray-700">
                <h3 className="font-bold text-gray-300 mb-2">Architecture Note</h3>
                <ul className="list-disc pl-4 space-y-1">
                    <li><strong>Feature Extraction:</strong> MobileNetV2 (Pre-trained on ImageNet).</li>
                    <li><strong>Log Reg:</strong> Softmax Layer on features.</li>
                    <li><strong>CNN:</strong> MLP Head (128-64-Class) on features.</li>
                    <li><strong>Random Forest:</strong> Custom Ensemble of 15 Decision Trees (Depth 6) using random splits on embeddings.</li>
                    <li><strong>Gemini:</strong> Zero-shot classification via API.</li>
                </ul>
              </div>
           </div>
        </div>
      </main>
      
      {isProcessing && (
        <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50 backdrop-blur-sm">
            <div className="text-center">
                <div className="w-16 h-16 border-4 border-blue-500 border-t-transparent rounded-full animate-spin mx-auto mb-4"></div>
                <h2 className="text-2xl font-bold text-white">Training Models...</h2>
                <p className="text-gray-400">This happens entirely on your device.</p>
            </div>
        </div>
      )}
    </div>
  );
}