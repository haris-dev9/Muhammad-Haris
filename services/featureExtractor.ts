import { ImageSample } from '../types';

let mobilenetModel: any = null;

export const loadMobileNet = async (): Promise<void> => {
  if (!mobilenetModel && window.mobilenet) {
    console.log('Loading MobileNet...');
    mobilenetModel = await window.mobilenet.load({
      version: 2,
      alpha: 1.0,
    });
    console.log('MobileNet loaded.');
  }
};

export const extractFeatures = async (imageElement: HTMLImageElement | HTMLVideoElement): Promise<number[]> => {
  if (!mobilenetModel) {
    await loadMobileNet();
  }
  
  return window.tf.tidy(() => {
    // Get intermediate logits from MobileNet (before the final classification layer)
    const activation = mobilenetModel.infer(imageElement, 'conv_preds'); 
    // Flatten the output to a 1D vector (1024 or similar depending on alpha)
    const flattened = activation.flatten();
    return Array.from(flattened.dataSync());
  });
};

export const processSamples = async (samples: ImageSample[]): Promise<ImageSample[]> => {
  const processed = [...samples];
  
  // Create a hidden image element to load data
  const img = document.createElement('img');
  img.width = 224;
  img.height = 224;

  for (const sample of processed) {
    if (!sample.features) {
      await new Promise((resolve) => {
        img.onload = resolve;
        img.src = sample.dataUrl;
      });
      sample.features = await extractFeatures(img);
    }
  }
  return processed;
};