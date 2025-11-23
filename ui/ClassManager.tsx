import React, { useRef, useState } from 'react';
import { TrainingClass } from '../types';
import { Camera, Upload, Trash2, Plus, AlertCircle } from 'lucide-react';

interface Props {
  classes: TrainingClass[];
  setClasses: React.Dispatch<React.SetStateAction<TrainingClass[]>>;
  onUpdate: () => void;
}

const ClassManager: React.FC<Props> = ({ classes, setClasses, onUpdate }) => {
  const [isCapturing, setIsCapturing] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [activeClassId, setActiveClassId] = useState<string | null>(null);

  const addClass = () => {
    const newClass: TrainingClass = {
      id: Date.now().toString(),
      name: `Class ${classes.length + 1}`,
      samples: [],
    };
    setClasses([...classes, newClass]);
  };

  const removeClass = (id: string) => {
    setClasses(classes.filter(c => c.id !== id));
  };

  const updateClassName = (id: string, name: string) => {
    setClasses(classes.map(c => c.id === id ? { ...c, name } : c));
  };

  const startCamera = async (classId: string) => {
    setIsCapturing(classId);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 224, height: 224 } });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (e) {
      console.error("Camera access denied", e);
      alert("Could not access camera.");
      setIsCapturing(null);
    }
  };

  const captureImage = (classId: string) => {
    if (videoRef.current) {
      const canvas = document.createElement('canvas');
      canvas.width = 224;
      canvas.height = 224;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        // Center crop to square
        const vid = videoRef.current;
        const minDim = Math.min(vid.videoWidth, vid.videoHeight);
        const startX = (vid.videoWidth - minDim) / 2;
        const startY = (vid.videoHeight - minDim) / 2;
        
        ctx.drawImage(vid, startX, startY, minDim, minDim, 0, 0, 224, 224);
        const dataUrl = canvas.toDataURL('image/jpeg');
        
        addSample(classId, dataUrl);
      }
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(t => t.stop());
    }
    setIsCapturing(null);
  };

  const handleFileUpload = (classId: string, e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      const reader = new FileReader();
      reader.onload = (ev) => {
        if (ev.target?.result) {
          addSample(classId, ev.target.result as string);
        }
      };
      reader.readAsDataURL(file);
    }
  };

  const addSample = (classId: string, dataUrl: string) => {
    setClasses(prev => prev.map(c => {
      if (c.id === classId) {
        return {
          ...c,
          samples: [...c.samples, { id: Date.now().toString(), dataUrl }]
        };
      }
      return c;
    }));
    onUpdate(); // Trigger re-train check or status update
  };

  const removeSample = (classId: string, sampleId: string) => {
    setClasses(prev => prev.map(c => {
      if (c.id === classId) {
        return { ...c, samples: c.samples.filter(s => s.id !== sampleId) };
      }
      return c;
    }));
  };

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center mb-4">
        <h2 className="text-xl font-bold text-emerald-400">Data Collection</h2>
        <button onClick={addClass} className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 px-4 py-2 rounded-lg text-sm font-semibold transition-colors">
          <Plus size={16} /> Add Class
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {classes.map((cls) => (
          <div key={cls.id} className="bg-gray-800 rounded-xl p-4 border border-gray-700 shadow-lg relative">
            <div className="flex justify-between items-center mb-3">
              <input
                type="text"
                value={cls.name}
                onChange={(e) => updateClassName(cls.id, e.target.value)}
                className="bg-transparent border-b border-gray-600 focus:border-emerald-500 outline-none text-lg font-medium w-full mr-2"
              />
              <button onClick={() => removeClass(cls.id)} className="text-gray-500 hover:text-red-400">
                <Trash2 size={18} />
              </button>
            </div>

            <div className="flex gap-2 mb-4">
              {isCapturing === cls.id ? (
                <div className="flex flex-col gap-2 w-full">
                  <div className="relative rounded-lg overflow-hidden aspect-square bg-black">
                     <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover transform scale-x-[-1]" />
                  </div>
                  <div className="flex gap-2">
                    <button onClick={() => captureImage(cls.id)} className="flex-1 bg-white text-black py-2 rounded font-bold hover:bg-gray-200">Capture</button>
                    <button onClick={stopCamera} className="bg-red-500 px-4 rounded text-white font-bold">Done</button>
                  </div>
                </div>
              ) : (
                <>
                  <button onClick={() => startCamera(cls.id)} className="flex-1 flex items-center justify-center gap-2 bg-gray-700 hover:bg-gray-600 py-3 rounded-lg transition-colors">
                    <Camera size={18} /> Webcam
                  </button>
                  <button onClick={() => { setActiveClassId(cls.id); fileInputRef.current?.click(); }} className="flex-1 flex items-center justify-center gap-2 bg-gray-700 hover:bg-gray-600 py-3 rounded-lg transition-colors">
                    <Upload size={18} /> Upload
                  </button>
                </>
              )}
            </div>

            <div className="grid grid-cols-5 gap-2 max-h-40 overflow-y-auto p-1 bg-gray-900/50 rounded-lg">
                {cls.samples.length === 0 && (
                    <div className="col-span-5 text-center py-4 text-gray-500 text-sm flex flex-col items-center">
                        <AlertCircle size={24} className="mb-1 opacity-50"/>
                        No samples yet
                    </div>
                )}
              {cls.samples.map(sample => (
                <div key={sample.id} className="relative group aspect-square">
                  <img src={sample.dataUrl} alt="sample" className="w-full h-full object-cover rounded border border-gray-700" />
                  <button 
                    onClick={() => removeSample(cls.id, sample.id)}
                    className="absolute inset-0 bg-red-500/80 text-white opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity rounded"
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
              ))}
            </div>
            <div className="mt-2 text-xs text-gray-400 text-right">{cls.samples.length} images</div>
          </div>
        ))}
      </div>
      
      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={(e) => activeClassId && handleFileUpload(activeClassId, e)} 
        className="hidden" 
        accept="image/*"
      />
    </div>
  );
};

export default ClassManager;