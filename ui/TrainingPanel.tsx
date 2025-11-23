import React, { useState } from 'react';
import { TrainingClass, ModelType, ModelMetrics } from '../types';
import { processSamples } from '../services/featureExtractor';
import { trainLogisticRegression } from '../trainers/logisticRegression';
import { trainCNN } from '../trainers/cnn';
import { trainRandomForest } from '../trainers/randomForest';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import { Activity, Brain, Box, Zap } from 'lucide-react';

interface Props {
  classes: TrainingClass[];
  models: Record<ModelType, ModelMetrics | null>;
  setModels: React.Dispatch<React.SetStateAction<Record<ModelType, ModelMetrics | null>>>;
  setProcessing: (val: boolean) => void;
}

const TrainingPanel: React.FC<Props> = ({ classes, models, setModels, setProcessing }) => {
  const [logs, setLogs] = useState<string[]>([]);
  
  const log = (msg: string) => setLogs(prev => [msg, ...prev].slice(0, 5));

  const trainAll = async () => {
    if (classes.some(c => c.samples.length < 2)) {
        alert("Need at least 2 samples per class!");
        return;
    }

    setProcessing(true);
    log("Processing images & extracting features...");
    
    // Process all images to get features first
    const processedClasses = [...classes];
    for (const c of processedClasses) {
        c.samples = await processSamples(c.samples);
    }
    
    log("Features extracted. Starting Logistic Regression...");
    
    // 1. Train Logistic Regression
    setModels(prev => ({ ...prev, [ModelType.LOGISTIC_REGRESSION]: { accuracy: 0, confusionMatrix: [], isTraining: true, isTrained: false } }));
    const lrMetrics = await trainLogisticRegression(processedClasses, ({ loss, accuracy }) => {
        // Optional: Update live chart
    });
    setModels(prev => ({ ...prev, [ModelType.LOGISTIC_REGRESSION]: lrMetrics }));
    log(`LR Done. Acc: ${(lrMetrics.accuracy * 100).toFixed(1)}%`);

    // 2. Train CNN
    log("Starting CNN (Transfer Learning)...");
    setModels(prev => ({ ...prev, [ModelType.CNN]: { accuracy: 0, confusionMatrix: [], isTraining: true, isTrained: false } }));
    const cnnMetrics = await trainCNN(processedClasses, ({ loss, accuracy }) => {
       // Optional: Update live
    });
    setModels(prev => ({ ...prev, [ModelType.CNN]: cnnMetrics }));
    log(`CNN Done. Acc: ${(cnnMetrics.accuracy * 100).toFixed(1)}%`);

    // 3. Train Random Forest
    log("Starting Random Forest...");
    setModels(prev => ({ ...prev, [ModelType.RANDOM_FOREST]: { accuracy: 0, confusionMatrix: [], isTraining: true, isTrained: false } }));
    const rfMetrics = await trainRandomForest(processedClasses, (p) => {
        // Progress
    });
    setModels(prev => ({ ...prev, [ModelType.RANDOM_FOREST]: rfMetrics }));
    log(`RF Done. Acc: ${(rfMetrics.accuracy * 100).toFixed(1)}%`);

    setProcessing(false);
  };

  const getAccuracyData = () => [
    { name: 'Log. Reg', value: (models[ModelType.LOGISTIC_REGRESSION]?.accuracy || 0) * 100, color: '#10b981' },
    { name: 'CNN', value: (models[ModelType.CNN]?.accuracy || 0) * 100, color: '#3b82f6' },
    { name: 'Random Forest', value: (models[ModelType.RANDOM_FOREST]?.accuracy || 0) * 100, color: '#f59e0b' },
  ];

  return (
    <div className="bg-gray-800 p-6 rounded-xl border border-gray-700 shadow-xl">
      <div className="flex justify-between items-center mb-6">
        <h2 className="text-xl font-bold text-blue-400 flex items-center gap-2">
            <Brain size={24} /> Model Training
        </h2>
        <button 
            onClick={trainAll}
            className="bg-blue-600 hover:bg-blue-500 text-white font-bold py-2 px-6 rounded-lg shadow-lg shadow-blue-900/50 transition-all flex items-center gap-2"
        >
            <Zap size={18} /> Train All Models
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Status Cards */}
        {[
            { type: ModelType.LOGISTIC_REGRESSION, icon: Activity, color: 'text-emerald-400', label: 'Logistic Reg.' },
            { type: ModelType.CNN, icon: Brain, color: 'text-blue-400', label: 'CNN (MobileNet)' },
            { type: ModelType.RANDOM_FOREST, icon: Box, color: 'text-amber-400', label: 'Random Forest' }
        ].map((m) => {
            const metrics = models[m.type as ModelType];
            return (
                <div key={m.type} className="bg-gray-900/50 p-4 rounded-lg border border-gray-700">
                    <div className={`flex items-center gap-2 mb-2 font-semibold ${m.color}`}>
                        <m.icon size={18} /> {m.label}
                    </div>
                    {metrics?.isTraining ? (
                        <div className="text-sm text-gray-400 animate-pulse">Training...</div>
                    ) : metrics?.isTrained ? (
                        <div>
                            <div className="text-2xl font-bold text-white">{(metrics.accuracy * 100).toFixed(1)}%</div>
                            <div className="text-xs text-gray-500">Accuracy</div>
                        </div>
                    ) : (
                        <div className="text-sm text-gray-600">Not trained</div>
                    )}
                </div>
            );
        })}
      </div>

      <div className="mt-6 flex flex-col md:flex-row gap-6 h-64">
        <div className="flex-1 bg-gray-900/50 rounded-lg p-4 border border-gray-700">
             <h3 className="text-sm font-semibold text-gray-400 mb-4">Model Accuracy Comparison</h3>
             <ResponsiveContainer width="100%" height="80%">
                <BarChart data={getAccuracyData()}>
                    <XAxis dataKey="name" tick={{fill: '#9ca3af', fontSize: 12}} />
                    <YAxis tick={{fill: '#9ca3af', fontSize: 12}} domain={[0, 100]} />
                    <Tooltip contentStyle={{backgroundColor: '#1f2937', border: 'none', color: '#fff'}} />
                    <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                        {getAccuracyData().map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.color} />
                        ))}
                    </Bar>
                </BarChart>
             </ResponsiveContainer>
        </div>
        
        <div className="flex-1 bg-gray-900/50 rounded-lg p-4 border border-gray-700 font-mono text-xs overflow-hidden flex flex-col">
            <h3 className="text-sm font-semibold text-gray-400 mb-2">Training Logs</h3>
            <div className="flex-1 overflow-y-auto space-y-1">
                {logs.map((l, i) => (
                    <div key={i} className="text-gray-300 border-l-2 border-blue-500 pl-2">{l}</div>
                ))}
            </div>
        </div>
      </div>
    </div>
  );
};

export default TrainingPanel;