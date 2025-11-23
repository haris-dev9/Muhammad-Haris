import { TrainingClass, ModelMetrics } from '../types';

let model: any = null;

export const trainCNN = async (
  classes: TrainingClass[],
  onEpochEnd: (metrics: { loss: number, accuracy: number }) => void
): Promise<ModelMetrics> => {
  const tf = window.tf;
  
  const inputs: number[][] = [];
  const labels: number[] = [];
  
  classes.forEach((c, index) => {
    c.samples.forEach(s => {
      if (s.features) {
        inputs.push(s.features);
        labels.push(index);
      }
    });
  });

  if (inputs.length === 0) throw new Error("No data");

  const xs = tf.tensor2d(inputs);
  const ys = tf.oneHot(tf.tensor1d(labels, 'int32'), classes.length);

  // Define Model: MLP (Transfer Learning Head)
  // Technically this acts as the "Top" of a CNN where the base is MobileNet
  model = tf.sequential();
  model.add(tf.layers.dense({
    units: 128,
    inputShape: [inputs[0].length],
    activation: 'relu'
  }));
  model.add(tf.layers.dropout({ rate: 0.5 }));
  model.add(tf.layers.dense({
    units: 64,
    activation: 'relu'
  }));
  model.add(tf.layers.dense({
    units: classes.length,
    activation: 'softmax'
  }));

  model.compile({
    optimizer: tf.train.adam(0.0005),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  const history = await model.fit(xs, ys, {
    epochs: 30, // More epochs for deeper net
    batchSize: 16,
    shuffle: true,
    validationSplit: 0.2,
    callbacks: {
      onEpochEnd: (epoch: number, logs: any) => {
        onEpochEnd({ loss: logs.loss, accuracy: logs.acc });
      }
    }
  });

  xs.dispose();
  ys.dispose();

  const evalResult = await predictCNN(inputs);
  const matrix = Array(classes.length).fill(0).map(() => Array(classes.length).fill(0));
  
  evalResult.forEach((pred, i) => {
    const actual = labels[i];
    const predicted = pred.index;
    matrix[actual][predicted]++;
  });

  return {
    accuracy: history.history.acc[history.history.acc.length - 1],
    confusionMatrix: matrix,
    loss: history.history.loss,
    isTraining: false,
    isTrained: true,
  };
};

export const predictCNN = async (features: number[][]): Promise<{ index: number, confidence: number }[]> => {
  if (!model) return [];
  const tf = window.tf;
  const xs = tf.tensor2d(features);
  const preds = model.predict(xs);
  const array = await preds.array();
  xs.dispose();
  preds.dispose();

  return array.map((p: number[]) => {
    const max = Math.max(...p);
    return { index: p.indexOf(max), confidence: max };
  });
};