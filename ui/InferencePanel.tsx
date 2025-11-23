import React, { useRef, useState, useEffect } from 'react';
import { TrainingClass, ModelType, PredictionResult } from '../types';
import { extractFeatures } from '../services/featureExtractor';
import { predictLogistic } from '../trainers/logisticRegression';
import { predictCNN } from '../trainers/cnn';
import { predictRF } from '../trainers/randomForest';
import { classifyWithGemini } from '../services/geminiService';
import { Play, Pause, Camera, Sparkles, Upload, Image as ImageIcon, X } from 'lucide-react';

interface Props {
  classes: TrainingClass[];
  isReady: boolean;
}

const InferencePanel: React.FC<Props> = ({ classes, isReady }) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [mode, setMode] = useState<'webcam' | 'upload'>('webcam');
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [isRunning, setIsRunning] = useState(false);
  const [predictions, setPredictions] = useState<Record<ModelType, PredictionResult | null>>({
    [ModelType.LOGISTIC_REGRESSION]: null,
    [ModelType.CNN]: null,
    [ModelType.RANDOM_FOREST]: null,
    [ModelType.GEMINI]: null,
  });
  const [geminiLoading, setGeminiLoading] = useState(false);

  const performPrediction = async (source: HTMLVideoElement | HTMLImageElement) => {
    if (!isReady) return;

    try {
        // Extract features using MobileNet
        const features = await extractFeatures(source);
        
        // 1. Logistic Regression Prediction
        const lrPred = await predictLogistic([features]);
        const lrRes = lrPred.length > 0 ? { 
            label: classes[lrPred[0].index]?.name || 'Unknown', 
            confidence: lrPred[0].confidence 
        } : null;

        // 2. CNN Prediction
        const cnnPred = await predictCNN([features]);
        const cnnRes = cnnPred.length > 0 ? {
            label: classes[cnnPred[0].index]?.name || 'Unknown',
            confidence: cnnPred[0].confidence
        } : null;

        // 3. Random Forest Prediction
        const rfPred = await predictRF([features]);
        const rfRes = rfPred.length > 0 ? {
            label: classes[rfPred[0].index]?.name || 'Unknown',
            confidence: rfPred[0].confidence
        } : null;

        setPredictions(prev => ({
            ...prev,
            [ModelType.LOGISTIC_REGRESSION]: lrRes,
            [ModelType.CNN]: cnnRes,
            [ModelType.RANDOM_FOREST]: rfRes,
        }));
    } catch (e) {
        console.error("Prediction error", e);
    }
  };

  // Webcam Prediction Loop
  useEffect(() => {
    let interval: number;

    if (mode === 'webcam' && isRunning) {
      interval = window.setInterval(() => {
          if (videoRef.current && videoRef.current.readyState === 4) {
               performPrediction(videoRef.current);
          }
      }, 500); // Run prediction every 500ms
    }

    return () => clearInterval(interval);
  }, [isRunning, isReady, classes, mode]);

  // Clear predictions when switching images or modes
  useEffect(() => {
    if (mode === 'upload') {
        setPredictions({
            [ModelType.LOGISTIC_REGRESSION]: null,
            [ModelType.CNN]: null,
            [ModelType.RANDOM_FOREST]: null,
            [ModelType.GEMINI]: null,
        });
    }
  }, [uploadedImage, mode]);

  // Stop webcam when switching to upload mode
  useEffect(() => {
      if (mode === 'upload' && isRunning) {
          toggleCamera();
      }
  }, [mode]);

  const toggleCamera = async () => {
    if (!isRunning) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 224, height: 224 } });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        setIsRunning(true);
      } catch (e) {
        console.error(e);
        alert("Could not access camera");
      }
    } else {
      if (videoRef.current && videoRef.current.srcObject) {
        (videoRef.current.srcObject as MediaStream).getTracks().forEach(t => t.stop());
      }
      setIsRunning(false);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
      if (e.target.files && e.target.files[0]) {
          processFile(e.target.files[0]);
      }
  };

  const processFile = (file: File) => {
      if (!file.type.startsWith('image/')) return;

      const reader = new FileReader();
      reader.onload = (ev) => {
          if (ev.target?.result) {
              setUploadedImage(ev.target.result as string);
          }
      };
      reader.readAsDataURL(file);
  };

  const handleDragOver = (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          processFile(e.dataTransfer.files[0]);
      }
  };

  const onImageLoad = () => {
      if (imgRef.current) {
          performPrediction(imgRef.current);
      }
  };

  const askGemini = async () => {
      let source: HTMLVideoElement | HTMLImageElement | null = null;
      
      if (mode === 'webcam') {
          if (!videoRef.current) return;
          source = videoRef.current;
      } else {
          if (!imgRef.current) return;
          source = imgRef.current;
      }
      
      setGeminiLoading(true);
      
      // Draw image to canvas to get clean base64 for Gemini
      const canvas = document.createElement('canvas');
      canvas.width = 224;
      canvas.height = 224;
      const ctx = canvas.getContext('2d');
      if (source && ctx) {
         ctx.drawImage(source, 0, 0, 224, 224);
      }

      const dataUrl = canvas.toDataURL('image/jpeg');
      
      const result = await classifyWithGemini(dataUrl, classes);
      setPredictions(prev => ({ ...prev, [ModelType.GEMINI]: result }));
      setGeminiLoading(false);
  };

  return (
    <div className="bg-gray-800 p-6 rounded-xl border border-gray-700 shadow-xl mt-6">
      <div className="flex justify-between items-center mb-4">
        <h2 className="text-xl font-bold text-purple-400 flex items-center gap-2">
            <Sparkles size={24} /> Inference
        </h2>
        <div className="flex bg-gray-900 rounded-lg p-1 border border-gray-700">
            <button 
                onClick={() => setMode('webcam')}
                className={`px-4 py-1.5 rounded-md text-sm font-medium transition-all flex items-center gap-2 ${mode === 'webcam' ? 'bg-gray-700 text-white shadow' : 'text-gray-400 hover:text-white'}`}
            >
                <Camera size={16} /> Webcam
            </button>
            <button 
                onClick={() => setMode('upload')}
                className={`px-4 py-1.5 rounded-md text-sm font-medium transition-all flex items-center gap-2 ${mode === 'upload' ? 'bg-gray-700 text-white shadow' : 'text-gray-400 hover:text-white'}`}
            >
                <Upload size={16} /> Upload
            </button>
        </div>
      </div>

      <div className="flex flex-col lg:flex-row gap-6">
        {/* Input Section */}
        <div className="w-full lg:w-1/3 flex flex-col gap-4">
            
            {mode === 'webcam' ? (
                <div className="relative aspect-square bg-black rounded-xl overflow-hidden shadow-inner border border-gray-600">
                    <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover transform scale-x-[-1]" />
                    {!isRunning && (
                        <div className="absolute inset-0 flex items-center justify-center text-gray-500">
                            Camera Off
                        </div>
                    )}
                </div>
            ) : (
                <div 
                    className={`relative aspect-square rounded-xl overflow-hidden shadow-inner border-2 transition-all group cursor-pointer ${isDragging ? 'border-blue-500 bg-blue-500/10' : 'border-gray-600 bg-black'}`}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    onDrop={handleDrop}
                    onClick={() => !uploadedImage && fileInputRef.current?.click()}
                >
                    {uploadedImage ? (
                        <>
                            <img 
                                ref={imgRef} 
                                src={uploadedImage} 
                                alt="Upload" 
                                className="w-full h-full object-contain bg-gray-900" 
                                onLoad={onImageLoad}
                            />
                            <button 
                                onClick={(e) => { e.stopPropagation(); setUploadedImage(null); }}
                                className="absolute top-2 right-2 bg-black/50 hover:bg-black/80 text-white p-1 rounded-full transition-colors z-10"
                                title="Remove Image"
                            >
                                <X size={20} />
                            </button>
                        </>
                    ) : (
                        <div 
                            className="absolute inset-0 flex flex-col items-center justify-center text-gray-500 hover:text-gray-300 transition-colors"
                        >
                            <Upload size={48} className={`mb-2 transition-all duration-300 ${isDragging ? 'text-blue-400 scale-110' : 'opacity-50'}`} />
                            <span className="text-sm font-medium">
                                {isDragging ? 'Drop Image Here' : 'Click or Drag to Upload'}
                            </span>
                        </div>
                    )}
                    <input 
                        type="file" 
                        ref={fileInputRef} 
                        className="hidden" 
                        accept="image/*" 
                        onChange={handleFileUpload} 
                    />
                </div>
            )}

            <div className="flex gap-2">
                {mode === 'webcam' ? (
                    <button 
                        onClick={toggleCamera} 
                        className={`flex-1 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-colors ${isRunning ? 'bg-red-500 hover:bg-red-600' : 'bg-emerald-600 hover:bg-emerald-700'}`}
                    >
                        {isRunning ? <><Pause size={18} /> Stop</> : <><Play size={18} /> Start Live</>}
                    </button>
                ) : (
                     <button 
                        onClick={() => fileInputRef.current?.click()} 
                        className="flex-1 bg-gray-700 hover:bg-gray-600 py-3 rounded-lg font-bold flex items-center justify-center gap-2 transition-colors"
                    >
                        <Upload size={18} /> Select Image
                    </button>
                )}
                
                <button 
                    onClick={askGemini}
                    disabled={(mode === 'webcam' && !isRunning) || (mode === 'upload' && !uploadedImage) || geminiLoading}
                    className="flex-1 bg-gradient-to-r from-blue-500 to-purple-500 hover:from-blue-600 hover:to-purple-600 text-white font-bold py-3 rounded-lg flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed transition-all"
                >
                    <Sparkles size={18} /> {geminiLoading ? 'Thinking...' : 'Ask Gemini'}
                </button>
            </div>
        </div>

        {/* Predictions Display */}
        <div className="flex-1 grid grid-cols-1 md:grid-cols-2 gap-4">
            {Object.values(ModelType).map((type) => {
                const pred = predictions[type as ModelType];
                const isGemini = type === ModelType.GEMINI;
                
                return (
                    <div key={type} className={`p-4 rounded-xl border ${isGemini ? 'border-purple-500/50 bg-purple-900/10' : 'border-gray-600 bg-gray-900/50'}`}>
                        <div className="flex justify-between items-center mb-2">
                            <span className={`font-semibold ${isGemini ? 'text-purple-300' : 'text-gray-300'}`}>{type}</span>
                            {isGemini && <Sparkles size={14} className="text-purple-400" />}
                        </div>
                        
                        {pred ? (
                            <div className="mt-2">
                                <div className="text-3xl font-bold text-white mb-1">{pred.label}</div>
                                <div className="w-full bg-gray-700 h-2 rounded-full overflow-hidden">
                                    <div 
                                        className={`h-full ${isGemini ? 'bg-purple-500' : 'bg-emerald-500'} transition-all duration-300`} 
                                        style={{ width: `${pred.confidence * 100}%` }} 
                                    />
                                </div>
                                <div className="text-right text-xs text-gray-400 mt-1">
                                    {(pred.confidence * 100).toFixed(1)}% Confidence
                                </div>
                            </div>
                        ) : (
                            <div className="h-20 flex items-center justify-center text-gray-500 text-sm">
                                {(isReady || isGemini) ? 'Waiting for input...' : 'Model not trained'}
                            </div>
                        )}
                    </div>
                );
            })}
        </div>
      </div>
    </div>
  );
};

export default InferencePanel;